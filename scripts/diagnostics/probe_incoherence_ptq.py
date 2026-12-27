#!/usr/bin/env python3
"""Incoherence & Wide-Grid PTQ Benchmark (v6) — directly targets the 2 anatomy bottlenecks:
  1) BRECQ+QDrop (baseline: alpha in [0.65, 1.0], frozen w_scale)
  2) + WideClip [0.15, 1.0] & 2-Phase LSQ-W -> AdaRound  (0 inference cost -> fixes CrestMax=10..21)
  3) + ReLU-Exact CLE / SmoothQuant                       (0 inference cost -> fixes intra-block Act outliers)
  4) + Kronecker-Hadamard Incoherence Rotation            (fixes residual-boundary 15x outliers & CrestMax=21)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIAG_DIR = Path(__file__).resolve().parent
REPO_ROOT = DIAG_DIR.parents[1]
for p in (str(REPO_ROOT), str(DIAG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from probe_quantization import (  # noqa: E402
    ActivationObserver,
    _center_crop,
    evaluate_dataset_ptq,
    extract_density_map,
    fold_conv_bn_in_place,
)
from probe_mpq_vs_brecq import QuantModelWrapper, round_ste  # noqa: E402
from probe_mpq_path import (  # noqa: E402
    QDropAdaRoundConv2d,
    disable_inplace_activations,
    discover_reconstruction_blocks,
    select_stratified_indices,
)


def _hadamard(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def make_kronecker_hadamard(dim: int, device: torch.device) -> torch.Tensor:
    """Factor dim = m * 2^k (odd m); build exact orthogonal Q = Q_m (x) H_{2^k} with Q^T Q == I."""
    k = 1
    m = dim
    while m % 2 == 0:
        m //= 2
        k *= 2
    h_pow2 = _hadamard(k)
    if m == 1:
        q = h_pow2
    else:
        ones = torch.ones((m, 1), dtype=torch.float32)
        q_m = torch.eye(m, dtype=torch.float32) - (2.0 / float(m)) * (ones @ ones.T)
        q = torch.kron(q_m, h_pow2)
    return q.to(device=device, dtype=torch.float32)


@torch.no_grad()
def apply_relu_smoothquant_cle(
    fp32_folded: nn.Module,
    calib_batches: List[torch.Tensor],
    device: torch.device,
    smooth_alpha: float = 0.5,
) -> int:
    """Exact FP32 ReLU-commuting SmoothQuant/CLE across skip-free (ConvA -> ReLU -> ConvB) pairs."""
    act_ch_max: Dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod in fp32_folded.named_modules():
        if isinstance(mod, nn.Conv2d):
            def _mk(n: str):
                def _h(_m, inp):
                    cmax = inp[0].detach().float().abs().amax(dim=(0, 2, 3)).cpu()
                    act_ch_max[n] = cmax if n not in act_ch_max else torch.maximum(act_ch_max[n], cmax)
                return _h
            hooks.append(mod.register_forward_pre_hook(_mk(name)))
    for xb in calib_batches:
        _ = fp32_folded(xb.to(device))
    for h in hooks:
        h.remove()

    def _migrate_pair(conv_a: nn.Conv2d, conv_b: nn.Conv2d, b_name: str) -> bool:
        if b_name not in act_ch_max or conv_a.out_channels != conv_b.in_channels:
            return False
        a_max = act_ch_max[b_name].to(conv_a.weight.device).clamp(min=1e-4)
        wb = conv_b.weight.data.float()
        if conv_b.groups == conv_b.in_channels:
            w_max = wb.abs().amax(dim=(1, 2, 3)).clamp(min=1e-4)
        elif conv_b.groups == 1:
            w_max = wb.abs().amax(dim=(0, 2, 3)).clamp(min=1e-4)
        else:
            return False

        s = (a_max.pow(smooth_alpha) / w_max.pow(1.0 - smooth_alpha)).clamp(min=0.1, max=10.0)
        s = s / s.log().mean().exp()

        conv_a.weight.data.div_(s.view(-1, 1, 1, 1).to(conv_a.weight.dtype))
        if conv_a.bias is not None:
            conv_a.bias.data.div_(s.to(conv_a.bias.dtype))
        if conv_b.groups == conv_b.in_channels:
            conv_b.weight.data.mul_(s.view(-1, 1, 1, 1).to(conv_b.weight.dtype))
        else:
            conv_b.weight.data.mul_(s.view(1, -1, 1, 1).to(conv_b.weight.dtype))
        return True

    migrated = 0
    for name, mod in fp32_folded.named_modules():
        cls = type(mod).__name__
        if cls == "BasicBlock" and hasattr(mod, "conv1") and hasattr(mod, "conv2"):
            act1 = getattr(mod, "act1", getattr(mod, "relu", None))
            if isinstance(mod.conv1, nn.Conv2d) and isinstance(mod.conv2, nn.Conv2d) and (
                isinstance(act1, (nn.ReLU, nn.Identity)) or act1 is None
            ):
                if _migrate_pair(mod.conv1, mod.conv2, f"{name}.conv2"):
                    migrated += 1

        if cls == "UniversalInvertedResidual":
            pw_exp = getattr(mod, "pw_exp", None)
            dw_mid = getattr(mod, "dw_mid", None)
            pw_proj = getattr(mod, "pw_proj", None)

            def _is_relu_or_id(sub):
                if sub is None:
                    return False
                for child in sub.children():
                    if not isinstance(child, (nn.Conv2d, nn.ReLU, nn.Identity)):
                        return False
                return True

            c_exp = getattr(pw_exp, "conv", None) if pw_exp is not None else None
            c_mid = getattr(dw_mid, "conv", None) if dw_mid is not None else None
            c_prj = getattr(pw_proj, "conv", None) if pw_proj is not None else None

            if isinstance(c_exp, nn.Conv2d) and isinstance(c_mid, nn.Conv2d) and _is_relu_or_id(pw_exp):
                if _migrate_pair(c_exp, c_mid, f"{name}.dw_mid.conv"):
                    migrated += 1
            if isinstance(c_mid, nn.Conv2d) and isinstance(c_prj, nn.Conv2d) and _is_relu_or_id(dw_mid):
                if _migrate_pair(c_mid, c_prj, f"{name}.pw_proj.conv"):
                    migrated += 1
            elif isinstance(c_exp, nn.Conv2d) and isinstance(c_prj, nn.Conv2d) and c_mid is None and _is_relu_or_id(pw_exp):
                if _migrate_pair(c_exp, c_prj, f"{name}.pw_proj.conv"):
                    migrated += 1

    return migrated


@torch.no_grad()
def compute_wide_mse_weight_scale(w: torch.Tensor, bits: int, alpha_min: float = 0.15) -> torch.Tensor:
    if bits >= 32:
        return torch.ones((w.shape[0], 1, 1, 1), device=w.device, dtype=w.dtype)
    qmax = float((1 << (bits - 1)) - 1)
    qmin = float(-(1 << (bits - 1)))
    wf = w.detach().float()
    max_abs = wf.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)

    best_scale = max_abs / qmax
    best_err = torch.full((w.shape[0], 1, 1, 1), float("inf"), device=w.device)
    for alpha in np.linspace(alpha_min, 1.0, 40):
        sc = (max_abs * float(alpha)) / qmax
        wq = torch.clamp(torch.round(wf / sc), qmin, qmax) * sc
        err = (wf - wq).pow(2).sum(dim=(1, 2, 3), keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, sc, best_scale)
    return best_scale.to(dtype=w.dtype)


class IncoherenceQuantConv2d(QDropAdaRoundConv2d):
    """QDropAdaRoundConv2d + Wide-Clip [0.15, 1.0] + 2-Phase (LSQ-W -> AdaRound) + optional Hadamard."""

    def __init__(
        self,
        conv: nn.Conv2d,
        w_bits: int,
        a_bits: int,
        act_scale: float,
        act_zp: float,
        alpha_min: float = 0.15,
        rot_q: Optional[torch.Tensor] = None,
    ):
        conv_use = copy.deepcopy(conv)
        if rot_q is not None:
            w_rot = torch.einsum("oihw,ij->ojhw", conv_use.weight.data.float(), rot_q.to(conv_use.weight.device))
            conv_use.weight.data.copy_(w_rot.to(conv_use.weight.dtype))

        super().__init__(conv_use, w_bits=w_bits, a_bits=a_bits, act_scale=act_scale, act_zp=act_zp)
        self.register_buffer("rot_q", rot_q.float() if rot_q is not None else None)
        self.lsq_w_mode: bool = False

        if w_bits < 32:
            wide_sc = compute_wide_mse_weight_scale(self.weight_fp32, w_bits, alpha_min=alpha_min)
            self.w_scale.copy_(wide_sc)
            self.log_w_scale = nn.Parameter(self.w_scale.clamp(min=1e-7).log().clone())
            self._reinit_adaround_alpha()
        else:
            self.log_w_scale = None

    @torch.no_grad()
    def _reinit_adaround_alpha(self) -> None:
        if self.w_bits >= 32:
            return
        w_floor = torch.floor(self.weight_fp32 / self.w_scale)
        rest = ((self.weight_fp32 / self.w_scale) - w_floor).clamp(1e-4, 1.0 - 1e-4)
        init_alpha = -torch.log((self.ZETA - self.GAMMA) / (rest - self.GAMMA) - 1.0)
        self.alpha.data.copy_(init_alpha)

    @torch.no_grad()
    def commit_lsq_scale_and_reinit_alpha(self) -> None:
        if self.w_bits >= 32 or self.log_w_scale is None:
            return
        self.w_scale.copy_(self.log_w_scale.exp().clamp(min=1e-7, max=1e3))
        self.lsq_w_mode = False
        self._reinit_adaround_alpha()

    def get_quantized_weight(self) -> torch.Tensor:
        if self.w_bits >= 32:
            return self.weight_fp32
        if self.lsq_w_mode and self.log_w_scale is not None:
            sc = self.log_w_scale.exp().clamp(min=1e-7, max=1e3)
            w_int = torch.clamp(round_ste(self.weight_fp32 / sc), self.qmin, self.qmax)
            return w_int * sc
        return super().get_quantized_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rot_q is not None:
            x = torch.einsum("bihw,ij->bjhw", x, self.rot_q)
        return super().forward(x)


@torch.no_grad()
def build_incoherence_quant_model(
    fp32_folded: nn.Module,
    calib_batches: List[torch.Tensor],
    w_bits: int,
    a_bits: int,
    out_bits: int,
    keep_first_last_8bit: bool,
    alpha_min: float,
    use_hadamard: bool,
    device: torch.device,
) -> Tuple[QuantModelWrapper, List[str]]:
    fp32_copy = copy.deepcopy(fp32_folded).to(device).eval()
    disable_inplace_activations(fp32_copy)

    ordered_convs: List[str] = []
    pre_hooks = []
    for name, mod in fp32_copy.named_modules():
        if isinstance(mod, nn.Conv2d):
            def _mk(n: str):
                def _h(_m, _inp):
                    if n not in ordered_convs:
                        ordered_convs.append(n)
                return _h
            pre_hooks.append(mod.register_forward_pre_hook(_mk(name)))
    _ = fp32_copy(calib_batches[0][:1].to(device))
    for h in pre_hooks:
        h.remove()

    first_name, last_name = ordered_convs[0], ordered_convs[-1]
    rot_cache: Dict[int, torch.Tensor] = {}
    conv_rot: Dict[str, Optional[torch.Tensor]] = {}
    conv_bits: Dict[str, Tuple[int, int]] = {}
    conv_obs: Dict[str, ActivationObserver] = {}
    hooks = []

    for name, mod in fp32_copy.named_modules():
        if isinstance(mod, nn.Conv2d) and name in ordered_convs:
            wb, ab = (max(w_bits, 8), max(a_bits, 8)) if (keep_first_last_8bit and name in (first_name, last_name)) else (w_bits, a_bits)
            conv_bits[name] = (wb, ab)

            rot_q = None
            if use_hadamard and mod.groups == 1 and mod.in_channels >= 16 and name not in (first_name, last_name):
                cin = mod.in_channels
                if cin not in rot_cache:
                    rot_cache[cin] = make_kronecker_hadamard(cin, device)
                rot_q = rot_cache[cin]
            conv_rot[name] = rot_q

            obs = ActivationObserver(bits=ab, method="mse").to(device)
            conv_obs[name] = obs

            def _mk_obs(o: ActivationObserver, rq: Optional[torch.Tensor]):
                def _h(_m, inp):
                    x_in = inp[0]
                    if rq is not None:
                        x_in = torch.einsum("bihw,ij->bjhw", x_in.float(), rq)
                    o.observe(x_in)
                return _h

            hooks.append(mod.register_forward_pre_hook(_mk_obs(obs, rot_q)))

    out_obs = ActivationObserver(bits=out_bits, method="mse").to(device) if out_bits < 32 else None
    for xb in calib_batches:
        dmap = extract_density_map(fp32_copy(xb.to(device)))
        if out_obs is not None:
            out_obs.observe(dmap)
    for h in hooks:
        h.remove()
    for o in conv_obs.values():
        o.finalize()
    if out_obs is not None:
        out_obs.finalize()

    def _replace(parent: nn.Module, prefix: str = ""):
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Conv2d) and full in conv_obs:
                wb, ab = conv_bits[full]
                o = conv_obs[full]
                setattr(
                    parent,
                    name,
                    IncoherenceQuantConv2d(
                        child, w_bits=wb, a_bits=ab,
                        act_scale=float(o.scale.item()), act_zp=float(o.zero_point.item()),
                        alpha_min=alpha_min, rot_q=conv_rot[full],
                    ),
                )
            else:
                _replace(child, full)

    _replace(fp32_copy)
    out_sc = float(out_obs.scale.item()) if out_obs is not None else 1.0
    out_zp = float(out_obs.zero_point.item()) if out_obs is not None else 0.0
    wrapper = QuantModelWrapper(fp32_copy, out_bits=out_bits, out_scale=out_sc, out_zp=out_zp).to(device).eval()
    return wrapper, ordered_convs


def run_2phase_block_reconstruction(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    block_names: List[str],
    calib_batches: List[torch.Tensor],
    device: torch.device,
    use_lsq_w_phase: bool = True,
    qdrop_prob: float = 0.5,
    iters_per_block: int = 400,
    lr_wscale: float = 3e-3,
    lr_alpha: float = 2e-2,
    lr_act: float = 3e-3,
    reg_weight: float = 1e-2,
) -> QuantModelWrapper:
    fp32_folded.eval()
    disable_inplace_activations(fp32_folded)
    disable_inplace_activations(q_wrapper)
    for p in fp32_folded.parameters():
        p.requires_grad_(False)

    fp_mods = dict(fp32_folded.named_modules())
    q_mods = dict(q_wrapper.model.named_modules())
    q_wrapper.set_soft_round(False)

    for b_name in block_names:
        q_blk = q_mods[b_name]
        fp_blk = fp_mods[b_name]
        blk_qconvs = [m for m in q_blk.modules() if isinstance(m, IncoherenceQuantConv2d)]
        if not blk_qconvs:
            continue

        cached_in_q, cached_in_fp, cached_out_fp = [], [], []
        h_qin = q_blk.register_forward_pre_hook(
            lambda _m, inp: cached_in_q.append(inp[0].detach().clone().to(dtype=torch.float16, device="cpu"))
        )
        with torch.no_grad():
            for xb in calib_batches:
                _ = q_wrapper(xb.to(device))
        h_qin.remove()

        hf_in = fp_blk.register_forward_pre_hook(
            lambda _m, inp: cached_in_fp.append(inp[0].detach().clone().to(dtype=torch.float16, device="cpu"))
        )
        hf_out = fp_blk.register_forward_hook(
            lambda _m, _inp, out: cached_out_fp.append(out.detach().clone().to(dtype=torch.float16, device="cpu"))
        )
        with torch.no_grad():
            for xb in calib_batches:
                _ = fp32_folded(xb.to(device))
        hf_in.remove()
        hf_out.remove()

        n_batches = len(cached_in_q)
        any_lowbit_act = any(c.act_quant.enabled and c.a_bits <= 4 for c in blk_qconvs)
        eff_qdrop = qdrop_prob if any_lowbit_act else 0.0

        p1_iters = int(0.30 * iters_per_block) if use_lsq_w_phase else 0
        p2_iters = iters_per_block - p1_iters

        if p1_iters > 0:
            p1_params = []
            for c in blk_qconvs:
                c.lsq_w_mode = True
                c.soft_round = True
                c.qdrop_prob = eff_qdrop
                if c.log_w_scale is not None:
                    p1_params.append({"params": [c.log_w_scale], "lr": lr_wscale})
                if c.act_quant.enabled:
                    p1_params.append({"params": [c.act_quant.log_scale, c.act_quant.zero_point], "lr": lr_act})

            if p1_params:
                opt1 = torch.optim.Adam(p1_params)
                for it in range(p1_iters):
                    b_idx = it % n_batches
                    xin_q = cached_in_q[b_idx].to(device=device, dtype=torch.float32)
                    ytgt = cached_out_fp[b_idx].to(device=device, dtype=torch.float32)
                    if eff_qdrop > 0.0:
                        xin_fp = cached_in_fp[b_idx].to(device=device, dtype=torch.float32)
                        xin = torch.where(torch.rand_like(xin_q) < eff_qdrop, xin_fp, xin_q)
                    else:
                        xin = xin_q
                    opt1.zero_grad()
                    loss = F.mse_loss(q_blk(xin).float(), ytgt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for g in p1_params for p in g["params"]], max_norm=5.0)
                    opt1.step()

            for c in blk_qconvs:
                c.commit_lsq_scale_and_reinit_alpha()

        p2_params = []
        for c in blk_qconvs:
            c.lsq_w_mode = False
            c.soft_round = True
            c.qdrop_prob = eff_qdrop
            if c.alpha is not None:
                p2_params.append({"params": [c.alpha], "lr": lr_alpha})
            if c.act_quant.enabled:
                p2_params.append({"params": [c.act_quant.log_scale, c.act_quant.zero_point], "lr": lr_act})

        if p2_params:
            opt2 = torch.optim.Adam(p2_params)
            for it in range(p2_iters):
                b_idx = it % n_batches
                xin_q = cached_in_q[b_idx].to(device=device, dtype=torch.float32)
                ytgt = cached_out_fp[b_idx].to(device=device, dtype=torch.float32)
                if eff_qdrop > 0.0:
                    xin_fp = cached_in_fp[b_idx].to(device=device, dtype=torch.float32)
                    xin = torch.where(torch.rand_like(xin_q) < eff_qdrop, xin_fp, xin_q)
                else:
                    xin = xin_q

                opt2.zero_grad()
                loss_mse = F.mse_loss(q_blk(xin).float(), ytgt)
                if it >= int(0.2 * p2_iters):
                    prog = (it - 0.2 * p2_iters) / max(0.8 * p2_iters, 1.0)
                    beta = 20.0 - 18.0 * prog
                    reg_sum = torch.zeros((), device=device)
                    reg_cnt = 0
                    for c in blk_qconvs:
                        if c.alpha is not None:
                            hs = c.get_soft_targets()
                            reg_sum = reg_sum + (1.0 - (2.0 * hs - 1.0).abs().pow(beta)).sum()
                            reg_cnt += hs.numel()
                    loss = loss_mse + reg_weight * (reg_sum / max(reg_cnt, 1))
                else:
                    loss = loss_mse

                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in p2_params for p in g["params"]], max_norm=5.0)
                opt2.step()

        for c in blk_qconvs:
            c.lsq_w_mode = False
            c.soft_round = False
            c.qdrop_prob = 0.0

    q_wrapper.verify_all_hard()
    return q_wrapper


def main() -> None:
    parser = argparse.ArgumentParser(description="Incoherence & Wide-Grid PTQ Ablation (v6)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calib-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--calib-bs", type=int, default=8)
    parser.add_argument("--calib-crop", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--dense-thresh", type=float, default=500.0)
    parser.add_argument("--bits-list", type=str, default="W4A8,W4A4")
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--qdrop-prob", type=float, default=0.5)
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-hadamard", action="store_true")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fp32_raw, _, cfg, _ = load_model_from_ckpt(Path(args.checkpoint), device, use_ema=True, config_path=args.config)
    fp32_raw.eval()
    mc = fp32_raw.cfg
    stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
    d_cfg = cfg.get("data", {})
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))

    fp32_folded = copy.deepcopy(fp32_raw).eval()
    disable_inplace_activations(fp32_folded)
    n_fused = fold_conv_bn_in_place(fp32_folded)

    calib_ds = CrowdManifestDataset(
        Path(args.calib_manifest), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode,
    )
    rng = np.random.RandomState(args.seed)
    calib_idx = select_stratified_indices(calib_ds, args.calib_samples, rng)
    calib_list = [_center_crop(calib_ds[i]["image"], args.calib_crop).unsqueeze(0) for i in calib_idx]
    calib_batches = [
        torch.cat(calib_list[i : i + args.calib_bs], dim=0)
        for i in range(0, len(calib_list), args.calib_bs)
    ]

    fp32_cle = copy.deepcopy(fp32_folded).eval()
    n_cle = apply_relu_smoothquant_cle(fp32_cle, calib_batches, device, smooth_alpha=0.5)
    with torch.no_grad():
        dummy = calib_batches[0][:1].to(device)
        y0 = extract_density_map(fp32_folded(dummy))
        y1 = extract_density_map(fp32_cle(dummy))
        cle_abs = (y0 - y1).abs().max().item()
        cle_rel = cle_abs / max(float(y0.abs().max().item()), 1e-6)
    print(f"Conv+BN folded: {n_fused} | ReLU-CLE pairs: {n_cle} | CLE FP32 abs={cle_abs:.2e}, rel={cle_rel:.2e}", flush=True)
    assert cle_rel < 1e-3 or cle_abs < 1e-5, f"ReLU-CLE broke FP32 equivalence (abs={cle_abs:.2e}, rel={cle_rel:.2e})!"

    test_ds = CrowdManifestDataset(
        Path(args.test_manifest), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode,
    )
    n_eval = min(len(test_ds), args.limit_test) if args.limit_test is not None else len(test_ds)
    fp32_res = evaluate_dataset_ptq(fp32_folded, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
    fp32_mae = fp32_res["MAE"]
    all_results: Dict[str, Dict] = {"FP32": fp32_res}

    header = f"{'Setting / Method':<44} | {'MAE':>7} | {'dMAE':>7} | {'RMSE':>7} | {'NAE':>6} | {'Bias':>8} | {'S0':>7} | {'Dense':>7} | {'Time':>5}"
    print("=" * len(header))
    print(header)
    print("-" * len(header), flush=True)

    def _print_row(label: str, res: Dict, sec: float = 0.0):
        delta = res["MAE"] - fp32_mae
        s0_str = f"{res['S0_MAE']:7.2f}" if not math.isnan(res["S0_MAE"]) else "    n/a"
        dn_str = f"{res['Dense']:7.2f}" if not math.isnan(res["Dense"]) else "    n/a"
        print(
            f"{label:<44} | {res['MAE']:7.2f} | {delta:+7.2f} | {res['RMSE']:7.2f} | "
            f"{res['NAE']:6.3f} | {res['Bias']:+8.2f} | {s0_str} | {dn_str} | {sec:4.0f}s",
            flush=True,
        )

    _print_row("FP32 (baseline)", fp32_res, 0.0)
    bit_map = {"W8A8": (8, 8, 8), "W6A6": (6, 6, 8), "W4A8": (4, 8, 8), "W4A4": (4, 4, 8), "W3A8": (3, 8, 8)}

    for b_tag in [s.strip().upper() for s in args.bits_list.split(",") if s.strip()]:
        w_bits, a_bits, out_bits = bit_map[b_tag]
        print("-" * len(header), flush=True)

        variants = [
            ("BRECQ+QDrop (old alpha>=0.65)",     fp32_folded, 0.65, False, False),
            ("+ WideClip[0.15] + LSQ-W (0 FLOP)", fp32_folded, 0.15, True,  False),
            ("+ ReLU-CLE + LSQ-W (0 FLOP)",       fp32_cle,    0.15, True,  False),
        ]
        if not args.skip_hadamard:
            variants.append(("+ ReLU-CLE + Hadamard + LSQ-W", fp32_cle, 0.15, True, True))

        for name, base_fp, amin, use_lsqw, use_had in variants:
            t0 = time.time()
            q_mod, _ = build_incoherence_quant_model(
                base_fp, calib_batches, w_bits, a_bits, out_bits, True, amin, use_had, device
            )
            blocks = discover_reconstruction_blocks(q_mod.model, calib_batches[0][:1].to(device))
            q_rec = run_2phase_block_reconstruction(
                base_fp, q_mod, blocks, calib_batches, device,
                use_lsq_w_phase=use_lsqw, qdrop_prob=args.qdrop_prob, iters_per_block=args.iters,
            )
            dt = time.time() - t0
            res = evaluate_dataset_ptq(q_rec, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
            all_results[f"{b_tag}_{name}"] = res
            _print_row(f"{b_tag} | {name}", res, dt)
            del q_mod, q_rec
            gc.collect()
            torch.cuda.empty_cache()

    print("=" * len(header))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
