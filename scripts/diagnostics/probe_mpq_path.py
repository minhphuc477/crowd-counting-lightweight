#!/usr/bin/env python3
"""MPQ-Path (v5) — True Block-wise PTQ + Exact Post-Softplus Head Reconstruction + Full-Res Boundary Calibration:
  1) FP32 (baseline)
  2) RTN (MSE-W/A, first/last 8-bit)
  3) BRECQ+QDrop (True Block-wise Feature-MSE, first/last 8-bit)
  4) BRECQ+QDrop + PostSP-Head (Exact Post-Softplus + out_quant Measure-Preserving Head Reconstruction, 0 full-res)
  5) BRECQ+QDrop + PostSP-Head + FullRes-Aff8p (8 scalars on final out_conv, out_quant-aware STE, exact fold)
  6) BRECQ+QDrop + PostSP-Head + FullRes-PyrCalib (FPN lateral GN affine + out_conv, ~296 scalars, exact fold)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
from probe_mpq_vs_brecq import (  # noqa: E402
    AdaRoundConv2d,
    QuantModelWrapper,
)

BLOCK_CLASS_NAMES = {
    "UniversalInvertedResidual",
    "InvertedResidual",
    "DepthwiseSeparableConv",
    "EdgeResidual",
    "ConvNeXtBlock",
    "BasicBlock",
    "Bottleneck",
    "DSResidual",
    "HDCLiteContext",
    "HeadTrunk",
}


def disable_inplace_activations(module: nn.Module) -> None:
    for m in module.modules():
        if hasattr(m, "inplace") and isinstance(m.inplace, bool) and m.inplace:
            m.inplace = False


class QDropAdaRoundConv2d(AdaRoundConv2d):
    """AdaRoundConv2d with intra-block QDrop and bit-exact frozen integer weight support for Affine8p."""

    def __init__(self, conv: nn.Conv2d, w_bits: int, a_bits: int, act_scale: float, act_zp: float):
        super().__init__(conv, w_bits, a_bits, act_scale, act_zp)
        self.qdrop_prob: float = 0.0
        self.register_buffer("w_int_frozen", None)

    def freeze_integer_weights(self) -> None:
        """Freeze exact quantized integers so subsequent scale folding has 0 ULP bit-flips."""
        if self.w_bits >= 32:
            return
        with torch.no_grad():
            w_floor = torch.floor(self.weight_fp32 / self.w_scale)
            w_int = torch.clamp(w_floor + (self.alpha >= 0.0).float(), self.qmin, self.qmax)
            self.w_int_frozen = w_int.detach().clone()

    def get_quantized_weight(self) -> torch.Tensor:
        if self.w_bits >= 32:
            return self.weight_fp32
        if self.w_int_frozen is not None:
            return self.w_int_frozen * self.w_scale
        return super().get_quantized_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_quant.enabled:
            xq = self.act_quant(x)
            if self.soft_round and self.qdrop_prob > 0.0:
                xq = torch.where(torch.rand_like(x) < self.qdrop_prob, x, xq)
        else:
            xq = x
        return F.conv2d(xq, self.get_quantized_weight(), self.bias, self.stride, self.padding, self.dilation, self.groups)


@torch.no_grad()
def build_quant_model_first_last(
    fp32_folded: nn.Module,
    calib_batches: List[torch.Tensor],
    w_bits: int,
    a_bits: int,
    out_bits: int,
    keep_first_last_8bit: bool,
    device: torch.device,
) -> Tuple[QuantModelWrapper, List[str]]:
    fp32_copy = copy.deepcopy(fp32_folded).to(device).eval()
    disable_inplace_activations(fp32_copy)

    ordered_convs: List[str] = []
    pre_hooks = []
    for name, mod in fp32_copy.named_modules():
        if isinstance(mod, nn.Conv2d):
            def _rec(n: str):
                def _h(_m, _inp):
                    if n not in ordered_convs:
                        ordered_convs.append(n)
                return _h
            pre_hooks.append(mod.register_forward_pre_hook(_rec(name)))
    _ = fp32_copy(calib_batches[0][:1].to(device))
    for h in pre_hooks:
        h.remove()

    first_name, last_name = ordered_convs[0], ordered_convs[-1]
    conv_bits: Dict[str, Tuple[int, int]] = {}
    conv_obs: Dict[str, ActivationObserver] = {}
    hooks = []
    for name, mod in fp32_copy.named_modules():
        if isinstance(mod, nn.Conv2d) and name in ordered_convs:
            wb, ab = (max(w_bits, 8), max(a_bits, 8)) if (keep_first_last_8bit and name in (first_name, last_name)) else (w_bits, a_bits)
            conv_bits[name] = (wb, ab)
            obs = ActivationObserver(bits=ab, method="mse").to(device)
            conv_obs[name] = obs
            hooks.append(mod.register_forward_pre_hook(lambda _m, inp, o=obs: o.observe(inp[0])))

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
                    parent, name,
                    QDropAdaRoundConv2d(child, w_bits=wb, a_bits=ab, act_scale=float(o.scale.item()), act_zp=float(o.zero_point.item())),
                )
            else:
                _replace(child, full)

    _replace(fp32_copy)
    out_sc = float(out_obs.scale.item()) if out_obs is not None else 1.0
    out_zp = float(out_obs.zero_point.item()) if out_obs is not None else 0.0
    wrapper = QuantModelWrapper(fp32_copy, out_bits=out_bits, out_scale=out_sc, out_zp=out_zp).to(device).eval()
    return wrapper, ordered_convs


def discover_reconstruction_blocks(q_model: nn.Module, sample_x: torch.Tensor) -> List[str]:
    candidate_blocks: List[str] = []

    def _walk(mod: nn.Module, prefix: str = ""):
        if not any(isinstance(m, QDropAdaRoundConv2d) for m in mod.modules()):
            return
        if isinstance(mod, QDropAdaRoundConv2d) or (prefix and type(mod).__name__ in BLOCK_CLASS_NAMES):
            candidate_blocks.append(prefix)
            return
        for cname, child in mod.named_children():
            _walk(child, f"{prefix}.{cname}" if prefix else cname)

    _walk(q_model)

    mod_dict = dict(q_model.named_modules())
    exec_order: List[str] = []
    hooks = []
    for name in candidate_blocks:
        def _mk(n: str):
            def _h(_m, _inp):
                if n not in exec_order:
                    exec_order.append(n)
            return _h
        hooks.append(mod_dict[name].register_forward_pre_hook(_mk(name)))
    with torch.no_grad():
        _ = q_model(sample_x)
    for h in hooks:
        h.remove()

    total_qconvs = sum(1 for m in q_model.modules() if isinstance(m, QDropAdaRoundConv2d))
    covered_qconvs = sum(
        sum(1 for m in mod_dict[n].modules() if isinstance(m, QDropAdaRoundConv2d)) for n in exec_order
    )
    assert covered_qconvs == total_qconvs, f"Block coverage mismatch: {covered_qconvs} vs {total_qconvs}"
    return exec_order


def find_pyramid_boundary_targets(q_model: nn.Module, ordered_convs: List[str]) -> List[str]:
    """Locate FPN lateral boundary modules (post-norm GN if present, else Conv) + final out_conv."""
    mods = dict(q_model.named_modules())
    targets: List[str] = []
    for lat_key in ("lat4", "lat8", "lat16", "p4", "p8", "p16"):
        gn_matches = [
            n for n, m in mods.items()
            if f".{lat_key}." in f".{n}." and isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)) and getattr(m, "affine", True)
        ]
        if gn_matches:
            if gn_matches[0] not in targets:
                targets.append(gn_matches[0])
            continue
        conv_matches = [
            n for n in ordered_convs
            if f".{lat_key}." in f".{n}." or n.endswith(f".{lat_key}")
        ]
        if conv_matches and conv_matches[0] not in targets:
            targets.append(conv_matches[0])
    last_conv = ordered_convs[-1]
    if last_conv not in targets:
        targets.append(last_conv)
    return targets


def mpq_fp32_block_loss(
    ypred: torch.Tensor,
    ytgt: torch.Tensor,
    g_fp32: torch.Tensor,
    lambda_int: float = 0.2,
    beta_sp: float = 0.25,
) -> torch.Tensor:
    """Floor-protected Spatial Fisher w_sp in [1, 2] + Capped Rank-1 Count-Fisher Projection."""
    diff = ypred.float() - ytgt.float()
    g = g_fp32.float()
    bsz = diff.shape[0]
    diff_flat = diff.reshape(bsz, -1)
    g_flat = g.reshape(bsz, -1)

    l_mse = diff_flat.pow(2).mean()

    g_sq = g_flat.pow(2)
    g_sq_mean = g_sq.mean(dim=1, keepdim=True)
    norm_g_sq = torch.where(
        g_sq_mean > 1e-14,
        (g_sq / g_sq_mean.clamp(min=1e-14)).clamp(min=0.0, max=4.0),
        torch.zeros_like(g_sq),
    )
    w_sp = 1.0 + beta_sp * norm_g_sq
    l_sp = (w_sp * diff_flat.pow(2)).mean()

    g_norm = g_flat.norm(dim=1, keepdim=True)
    valid = (g_norm.squeeze(1) > 1e-7).float()
    g_unit = g_flat / g_norm.clamp(min=1e-7)
    proj_sq = (g_unit * diff_flat).sum(dim=1).pow(2)
    l_int_raw = (proj_sq * valid).sum() / valid.sum().clamp(min=1.0)
    scale_cap = (l_int_raw.detach() / (1.5 * l_mse.detach() + 1e-12)).clamp(min=1.0)
    l_int = l_int_raw / scale_cap

    return l_sp + lambda_int * l_int


def run_blockwise_reconstruction(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    block_names: List[str],
    calib_batches: List[torch.Tensor],
    device: torch.device,
    use_mpq_fp32: bool = True,
    lambda_int: float = 0.2,
    beta_sp: float = 0.25,
    qdrop_prob: float = 0.5,
    iters_per_block: int = 400,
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
        blk_qconvs = [m for m in q_blk.modules() if isinstance(m, QDropAdaRoundConv2d)]
        if not blk_qconvs:
            continue

        cached_in_q: List[torch.Tensor] = []
        cached_in_fp: List[torch.Tensor] = []
        cached_out_fp: List[torch.Tensor] = []
        cached_g_fp32: List[torch.Tensor] = []

        h_qin = q_blk.register_forward_pre_hook(
            lambda _m, inp: cached_in_q.append(inp[0].detach().clone().to(dtype=torch.float16, device="cpu"))
        )
        with torch.no_grad():
            for xb in calib_batches:
                _ = q_wrapper(xb.to(device))
        h_qin.remove()

        for xb in calib_batches:
            in_box, out_box = [], []
            hf_in = fp_blk.register_forward_pre_hook(lambda _m, inp: in_box.append(inp[0].detach().clone()))

            if use_mpq_fp32:
                def _cap_fp(_m, _inp, out):
                    out.retain_grad()
                    out_box.append((out, out.detach().clone()))

                hf_out = fp_blk.register_forward_hook(_cap_fp)
                with torch.enable_grad():
                    xb_dev = xb.to(device).requires_grad_(True)
                    y_fp = extract_density_map(fp32_folded(xb_dev))
                    c_fp = y_fp.float().sum(dim=(1, 2, 3))
                    (2.0 * torch.sqrt(c_fp.clamp(min=0.0) + 0.375)).sum().backward()
                    g_fp32 = out_box[0][0].grad.detach()
                    out_fp_clone = out_box[0][1]
                hf_out.remove()
                hf_in.remove()

                cached_in_fp.append(in_box[0].to(dtype=torch.float16, device="cpu"))
                cached_out_fp.append(out_fp_clone.to(dtype=torch.float16, device="cpu"))
                cached_g_fp32.append(g_fp32.to(dtype=torch.float16, device="cpu"))
            else:
                hf_out = fp_blk.register_forward_hook(lambda _m, _inp, out: out_box.append(out.detach().clone()))
                with torch.no_grad():
                    _ = fp32_folded(xb.to(device))
                hf_out.remove()
                hf_in.remove()
                cached_in_fp.append(in_box[0].to(dtype=torch.float16, device="cpu"))
                cached_out_fp.append(out_box[0].to(dtype=torch.float16, device="cpu"))

        params = []
        any_lowbit_act = any(c.act_quant.enabled and c.a_bits <= 4 for c in blk_qconvs)
        eff_qdrop = qdrop_prob if any_lowbit_act else 0.0

        for c in blk_qconvs:
            c.soft_round = True
            c.qdrop_prob = eff_qdrop
            if c.alpha is not None:
                params.append({"params": [c.alpha], "lr": lr_alpha})
            if c.act_quant.enabled:
                params.append({"params": [c.act_quant.log_scale, c.act_quant.zero_point], "lr": lr_act})

        if not params:
            for c in blk_qconvs:
                c.soft_round = False
                c.qdrop_prob = 0.0
            continue

        opt = torch.optim.Adam(params)
        n_batches = len(cached_in_q)

        for it in range(iters_per_block):
            b_idx = it % n_batches
            xin_q = cached_in_q[b_idx].to(device=device, dtype=torch.float32)
            ytgt = cached_out_fp[b_idx].to(device=device, dtype=torch.float32)

            if eff_qdrop > 0.0:
                xin_fp = cached_in_fp[b_idx].to(device=device, dtype=torch.float32)
                xin = torch.where(torch.rand_like(xin_q) < eff_qdrop, xin_fp, xin_q)
            else:
                xin = xin_q

            opt.zero_grad()
            ypred = q_blk(xin)
            loss_rec = (
                mpq_fp32_block_loss(ypred, ytgt, cached_g_fp32[b_idx].to(device=device, dtype=torch.float32), lambda_int, beta_sp)
                if use_mpq_fp32 else F.mse_loss(ypred.float(), ytgt.float())
            )

            if it >= int(0.2 * iters_per_block):
                prog = (it - 0.2 * iters_per_block) / max(0.8 * iters_per_block, 1.0)
                beta = 20.0 - 18.0 * prog
                reg_sum = torch.zeros((), device=device)
                reg_cnt = 0
                for c in blk_qconvs:
                    if c.alpha is not None:
                        h_soft = c.get_soft_targets()
                        reg_sum = reg_sum + (1.0 - (2.0 * h_soft - 1.0).abs().pow(beta)).sum()
                        reg_cnt += h_soft.numel()
                loss = loss_rec + reg_weight * (reg_sum / max(reg_cnt, 1))
            else:
                loss = loss_rec

            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], max_norm=5.0)
            opt.step()

        for c in blk_qconvs:
            c.soft_round = False
            c.qdrop_prob = 0.0

    q_wrapper.verify_all_hard()
    return q_wrapper


def reconstruct_density_head_exact(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    calib_batches: List[torch.Tensor],
    device: torch.device,
    qdrop_prob: float = 0.5,
    iters: int = 600,
    lr_alpha: float = 2e-2,
    lr_act: float = 3e-3,
    reg_weight: float = 1e-2,
) -> QuantModelWrapper:
    """Exact Post-Softplus + out_quant Measure-Preserving Reconstruction of fine_head (0 Taylor error)."""
    fp32_folded.eval()
    q_wrapper.eval()
    q_wrapper.set_soft_round(False)

    q_head = getattr(q_wrapper.model, "fine_head", None)
    fp_head = getattr(fp32_folded, "fine_head", None)
    if q_head is None or fp_head is None:
        return q_wrapper

    head_qconvs = [m for m in q_head.modules() if isinstance(m, QDropAdaRoundConv2d)]
    if not head_qconvs:
        return q_wrapper

    cached_p4_q: List[torch.Tensor] = []
    cached_p4_fp: List[torch.Tensor] = []
    cached_y_fp: List[torch.Tensor] = []

    hq_in = q_head.body.register_forward_pre_hook(
        lambda _m, inp: cached_p4_q.append(inp[0].detach().clone().to(dtype=torch.float16, device="cpu"))
    )
    hf_in = fp_head.body.register_forward_pre_hook(
        lambda _m, inp: cached_p4_fp.append(inp[0].detach().clone().to(dtype=torch.float16, device="cpu"))
    )
    with torch.no_grad():
        for xb in calib_batches:
            xb_dev = xb.to(device)
            _ = q_wrapper(xb_dev)
            y_fp = extract_density_map(fp32_folded(xb_dev))
            cached_y_fp.append(y_fp.detach().clone().to(dtype=torch.float16, device="cpu"))
    hq_in.remove()
    hf_in.remove()

    params = []
    any_lowbit_act = any(c.act_quant.enabled and c.a_bits <= 4 for c in head_qconvs)
    eff_qdrop = qdrop_prob if any_lowbit_act else 0.0

    for c in head_qconvs:
        c.soft_round = True
        c.qdrop_prob = eff_qdrop
        if c.alpha is not None:
            params.append({"params": [c.alpha], "lr": lr_alpha})
        if c.act_quant.enabled:
            params.append({"params": [c.act_quant.log_scale, c.act_quant.zero_point], "lr": lr_act})
    if q_wrapper.out_quant.enabled:
        params.append({"params": [q_wrapper.out_quant.log_scale, q_wrapper.out_quant.zero_point], "lr": lr_act})

    opt = torch.optim.Adam(params)
    n_batches = len(cached_p4_q)

    for it in range(iters):
        b_idx = it % n_batches
        p4_q = cached_p4_q[b_idx].to(device=device, dtype=torch.float32)
        y_fp = cached_y_fp[b_idx].to(device=device, dtype=torch.float32)
        if eff_qdrop > 0.0:
            p4_fp = cached_p4_fp[b_idx].to(device=device, dtype=torch.float32)
            p4_in = torch.where(torch.rand_like(p4_q) < eff_qdrop, p4_fp, p4_q)
        else:
            p4_in = p4_q

        opt.zero_grad()
        y_raw = q_head(p4_in)
        y_q = q_wrapper.out_quant(y_raw).float()

        c_q = y_q.sum(dim=(1, 2, 3))
        c_fp = y_fp.sum(dim=(1, 2, 3))
        area_scale = float(y_q.shape[-2] * y_q.shape[-1]) / 64.0
        m8_q = F.adaptive_avg_pool2d(y_q, (8, 8)) * area_scale
        m8_fp = F.adaptive_avg_pool2d(y_fp, (8, 8)) * area_scale

        l_cnt = F.l1_loss(
            2.0 * torch.sqrt(c_q.clamp(min=0.0) + 0.375),
            2.0 * torch.sqrt(c_fp.clamp(min=0.0) + 0.375),
        )
        l_sp = F.l1_loss(
            2.0 * torch.sqrt(m8_q.clamp(min=0.0) + 0.375),
            2.0 * torch.sqrt(m8_fp.clamp(min=0.0) + 0.375),
        )
        l_pix = F.l1_loss(y_q, y_fp) * 100.0
        loss_rec = l_cnt + 2.0 * l_sp + l_pix

        if it >= int(0.2 * iters):
            prog = (it - 0.2 * iters) / max(0.8 * iters, 1.0)
            beta = 20.0 - 18.0 * prog
            reg_sum = torch.zeros((), device=device)
            reg_cnt = 0
            for c in head_qconvs:
                if c.alpha is not None:
                    h_soft = c.get_soft_targets()
                    reg_sum = reg_sum + (1.0 - (2.0 * h_soft - 1.0).abs().pow(beta)).sum()
                    reg_cnt += h_soft.numel()
            loss = loss_rec + reg_weight * (reg_sum / max(reg_cnt, 1))
        else:
            loss = loss_rec

        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], max_norm=5.0)
        opt.step()

    for c in head_qconvs:
        c.soft_round = False
        c.qdrop_prob = 0.0

    q_wrapper.verify_all_hard()
    return q_wrapper


def run_fullres_boundary_calib(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    target_names: List[str],
    calib_ds: CrowdManifestDataset,
    fullres_indices: List[int],
    device: torch.device,
    epochs: int = 6,
    lr: float = 1e-2,
) -> QuantModelWrapper:
    """Calibrate affine (scale, bias) on pyramid boundary layers + out_conv over full-res images; exact 0-cost fold."""
    q_wrapper.eval()
    q_wrapper.set_soft_round(False)
    for p in q_wrapper.parameters():
        p.requires_grad_(False)

    q_mods = dict(q_wrapper.model.named_modules())

    full_tensors: List[torch.Tensor] = []
    fp_targets: List[Tuple[float, torch.Tensor]] = []
    with torch.no_grad():
        for idx in fullres_indices:
            x = calib_ds[idx]["image"].unsqueeze(0)
            y_fp = extract_density_map(fp32_folded(x.to(device))).detach().float()
            c_fp = float(y_fp.sum().item())
            m8_fp = F.adaptive_avg_pool2d(y_fp, (8, 8)) * (y_fp.shape[-2] * y_fp.shape[-1] / 64.0)
            full_tensors.append(x)
            fp_targets.append((c_fp, m8_fp.cpu()))

    target_layers: List[Tuple[str, nn.Module, nn.Parameter, nn.Parameter]] = []
    hooks = []
    opt_params: List[nn.Parameter] = []

    for name in target_names:
        layer = q_mods[name]
        if isinstance(layer, QDropAdaRoundConv2d):
            c_out = int(layer.weight_fp32.shape[0])
        elif isinstance(layer, (nn.GroupNorm, nn.BatchNorm2d)):
            c_out = int(layer.weight.shape[0])
        else:
            raise TypeError(f"Unsupported boundary target {name}: {type(layer)}")

        log_a = nn.Parameter(torch.zeros(c_out, device=device))
        b_shift = nn.Parameter(torch.zeros(c_out, device=device))
        opt_params.extend([log_a, b_shift])
        target_layers.append((name, layer, log_a, b_shift))

        def _make_hook(la: nn.Parameter, bs: nn.Parameter):
            def _h(_m, _inp, out):
                return out * la.exp().view(1, -1, 1, 1) + bs.view(1, -1, 1, 1)
            return _h

        hooks.append(layer.register_forward_hook(_make_hook(log_a, b_shift)))

    opt = torch.optim.Adam(opt_params, lr=lr)
    n_imgs = len(full_tensors)
    accum = 8
    steps_per_epoch = math.ceil(n_imgs / accum)
    total_steps = max(epochs * steps_per_epoch, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.02)
    order_rng = np.random.RandomState(0)

    for _ in range(epochs):
        perm = order_rng.permutation(n_imgs)
        opt.zero_grad()
        for step_i, idx_pos in enumerate(perm):
            x_cpu = full_tensors[int(idx_pos)]
            c_fp_val, m8_fp_cpu = fp_targets[int(idx_pos)]
            # Include out_quant (STE) in forward pass so calibration directly compensates output truncation bias!
            y_q = q_wrapper(x_cpu.to(device)).float()
            c_q = y_q.sum()
            m8_q = F.adaptive_avg_pool2d(y_q, (8, 8)) * (y_q.shape[-2] * y_q.shape[-1] / 64.0)
            c_fp_t = torch.tensor(c_fp_val, device=device, dtype=torch.float32)
            l_cnt = torch.abs(2.0 * torch.sqrt(c_q.clamp(min=0.0) + 0.375) - 2.0 * torch.sqrt(c_fp_t + 0.375))
            l_sp = F.l1_loss(
                2.0 * torch.sqrt(m8_q.clamp(min=0.0) + 0.375),
                2.0 * torch.sqrt(m8_fp_cpu.to(device).clamp(min=0.0) + 0.375),
            )
            reg = sum(0.05 * la.pow(2).mean() + 0.01 * bs.pow(2).mean() for _, _, la, bs in target_layers) / len(target_layers)
            ((l_cnt + 2.0 * l_sp + reg) / float(accum)).backward()
            if (step_i + 1) % accum == 0 or (step_i + 1) == n_imgs:
                torch.nn.utils.clip_grad_norm_(opt_params, max_norm=2.0)
                opt.step()
                sched.step()
                opt.zero_grad()

    # Capture per-layer inputs/outputs AND end-to-end count BEFORE removing hooks
    layer_inputs: Dict[str, torch.Tensor] = {}
    layer_out_before: Dict[str, torch.Tensor] = {}
    cap_hooks = []
    for name, layer, _, _ in target_layers:
        def _cap(n: str):
            def _h(_m, inp, out):
                layer_inputs[n] = inp[0].detach().clone()
                layer_out_before[n] = out.detach().clone()
            return _h
        cap_hooks.append(layer.register_forward_hook(_cap(name)))

    with torch.no_grad():
        test_x = full_tensors[0].to(device)
        y_before_fold = extract_density_map(q_wrapper.model(test_x)).clone()
    for h in cap_hooks:
        h.remove()
    for h in hooks:
        h.remove()

    # Bit-exact fold: freeze integer weights for Conv2d, fold directly into weight/bias for GroupNorm
    with torch.no_grad():
        for name, layer, log_a, b_shift in target_layers:
            a_scale = log_a.exp().detach()
            b_val = b_shift.detach()
            if isinstance(layer, QDropAdaRoundConv2d):
                layer.freeze_integer_weights()
                layer.w_scale.mul_(a_scale.view(-1, 1, 1, 1))
                if layer.bias is None:
                    layer.bias = nn.Parameter(b_val.clone(), requires_grad=False)
                else:
                    layer.bias.mul_(a_scale).add_(b_val)
            else:
                layer.weight.mul_(a_scale)
                layer.bias.mul_(a_scale).add_(b_val)
            # 1) Exact algebraic equivalence directly at the folded layer (immune to downstream round() flips)
            out_after = layer(layer_inputs[name])
            layer_err = (layer_out_before[name] - out_after).abs().max().item()
            assert layer_err < 1e-4, f"Layer {name} exact fold mismatch: {layer_err:.2e}"

        # 2) End-to-end count stability check (tolerates isolated 1-in-100M downstream rounding flips)
        y_after_fold = extract_density_map(q_wrapper.model(test_x))
        c_before = float(y_before_fold.sum().item())
        c_after = float(y_after_fold.sum().item())
        rel_c_err = abs(c_before - c_after) / max(abs(c_before), 1.0)
        assert rel_c_err < 5e-3, f"End-to-end count fold drift: {rel_c_err:.2e} ({c_before:.2f} vs {c_after:.2f})"

    q_wrapper.verify_all_hard()
    return q_wrapper


def select_stratified_indices(ds: CrowdManifestDataset, n_select: int, rng: np.random.RandomState) -> List[int]:
    gt_counts = [
        int(it["points_tensor"].shape[0]) if it.get("points_tensor") is not None else len(it.get("points", []))
        for it in ds.items
    ]
    order = np.argsort(gt_counts)
    pos = np.linspace(0, len(order) - 1, min(n_select, len(order)), dtype=int)
    chosen = [int(order[p]) for p in pos]
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="MPQ-Path v4: Block-wise PTQ + Full-Res Pyramid Boundary Calibration")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calib-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--fullres-samples", type=int, default=48)
    parser.add_argument("--fullres-epochs", type=int, default=6)
    parser.add_argument("--calib-bs", type=int, default=8)
    parser.add_argument("--calib-crop", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--dense-thresh", type=float, default=500.0)
    parser.add_argument("--bits-list", type=str, default="W8A8,W4A8,W4A4")
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--qdrop-prob", type=float, default=0.5)
    parser.add_argument("--lambda-int", type=float, default=0.2)
    parser.add_argument("--beta-sp", type=float, default=0.25)
    parser.add_argument("--keep-first-last-8bit", dest="keep_first_last_8bit", action="store_true", default=True)
    parser.add_argument("--all-lowbit", dest="keep_first_last_8bit", action="store_false")
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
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
    with torch.no_grad():
        dummy = torch.randn(1, 3, 512, 512, device=device) * 0.5
        y_r = extract_density_map(fp32_raw(dummy))
        y_f = extract_density_map(fp32_folded(dummy))
        rel_diff = (y_r - y_f).abs().max().item() / max(float(y_r.abs().max().item()), 1e-6)
    print(f"Conv+BN folded: {n_fused} pairs | rel diff={rel_diff:.2e}", flush=True)
    assert rel_diff < 1e-2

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
    fullres_idx = select_stratified_indices(calib_ds, args.fullres_samples, rng)
    print(f"Calib: {len(calib_list)} stratified {args.calib_crop}x{args.calib_crop} crops + {len(fullres_idx)} full-res images", flush=True)

    test_ds = CrowdManifestDataset(
        Path(args.test_manifest), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode,
    )
    n_eval = min(len(test_ds), args.limit_test) if args.limit_test is not None else len(test_ds)
    print(f"Test set: {n_eval} images from {args.test_manifest}\n", flush=True)

    fp32_res = evaluate_dataset_ptq(fp32_folded, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
    fp32_mae = fp32_res["MAE"]
    all_results: Dict[str, Dict] = {"FP32": fp32_res}

    header = f"{'Setting / Method':<40} | {'MAE':>7} | {'dMAE':>7} | {'RMSE':>7} | {'NAE':>6} | {'Bias':>8} | {'S0':>7} | {'Dense':>7} | {'Time':>5}"
    print("=" * len(header))
    print(header)
    print("-" * len(header), flush=True)

    def _print_row(label: str, res: Dict, sec: float = 0.0):
        delta = res["MAE"] - fp32_mae
        s0_str = f"{res['S0_MAE']:7.2f}" if not math.isnan(res["S0_MAE"]) else "    n/a"
        dn_str = f"{res['Dense']:7.2f}" if not math.isnan(res["Dense"]) else "    n/a"
        print(
            f"{label:<40} | {res['MAE']:7.2f} | {delta:+7.2f} | {res['RMSE']:7.2f} | "
            f"{res['NAE']:6.3f} | {res['Bias']:+8.2f} | {s0_str} | {dn_str} | {sec:4.0f}s",
            flush=True,
        )

    _print_row("FP32 (baseline)", fp32_res, 0.0)
    bit_map = {"W8A8": (8, 8, 8), "W4A8": (4, 8, 8), "W4A4": (4, 4, 8)}

    for b_tag in [s.strip().upper() for s in args.bits_list.split(",") if s.strip()]:
        w_bits, a_bits, out_bits = bit_map[b_tag]
        print("-" * len(header), flush=True)

        t0 = time.time()
        base_q, ordered_convs = build_quant_model_first_last(
            fp32_folded, calib_batches, w_bits, a_bits, out_bits, args.keep_first_last_8bit, device
        )
        block_names = discover_reconstruction_blocks(base_q.model, calib_batches[0][:1].to(device))
        last_conv_name = ordered_convs[-1]
        pyr_targets = find_pyramid_boundary_targets(base_q.model, ordered_convs)
        t_init = time.time() - t0
        if b_tag == [s.strip().upper() for s in args.bits_list.split(",") if s.strip()][0]:
            print(
                f"[Info] Discovered {len(block_names)} blocks (from {len(ordered_convs)} Conv2d). "
                f"PyrCalib targets ({len(pyr_targets)}): {pyr_targets}",
                flush=True,
            )

        base_q.set_soft_round(False)
        base_q.verify_all_hard()
        res_rtn = evaluate_dataset_ptq(base_q, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_RTN"] = res_rtn
        _print_row(f"{b_tag} | RTN (first/last 8b)", res_rtn, t_init)

        t0 = time.time()
        m_brecq = run_blockwise_reconstruction(
            fp32_folded, copy.deepcopy(base_q), block_names, calib_batches, device,
            use_mpq_fp32=False, qdrop_prob=args.qdrop_prob, iters_per_block=args.iters,
        )
        t_brecq = time.time() - t0
        res_brecq = evaluate_dataset_ptq(m_brecq, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_BRECQ_Block_MSE"] = res_brecq
        _print_row(f"{b_tag} | BRECQ+QDrop (Block-MSE)", res_brecq, t_brecq)

        t0 = time.time()
        m_postsp = reconstruct_density_head_exact(
            fp32_folded, copy.deepcopy(m_brecq), calib_batches, device,
            qdrop_prob=args.qdrop_prob, iters=max(args.iters, 600),
        )
        t_postsp = time.time() - t0
        res_postsp = evaluate_dataset_ptq(m_postsp, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_BRECQ_PostSP_Head"] = res_postsp
        _print_row(f"{b_tag} | + PostSP-Head (Ours)", res_postsp, t_brecq + t_postsp)

        t0 = time.time()
        m_aff = run_fullres_boundary_calib(
            fp32_folded, copy.deepcopy(m_postsp), [last_conv_name], calib_ds, fullres_idx, device,
            epochs=args.fullres_epochs,
        )
        t_aff = time.time() - t0
        res_aff = evaluate_dataset_ptq(m_aff, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_PostSP_FullResAff8p"] = res_aff
        _print_row(f"{b_tag} | + PostSP-Head + FullRes-Aff8p", res_aff, t_brecq + t_postsp + t_aff)

        t0 = time.time()
        m_pyr = run_fullres_boundary_calib(
            fp32_folded, copy.deepcopy(m_postsp), pyr_targets, calib_ds, fullres_idx, device,
            epochs=args.fullres_epochs,
        )
        t_pyr = time.time() - t0
        res_pyr = evaluate_dataset_ptq(m_pyr, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_PostSP_FullResPyrCalib"] = res_pyr
        _print_row(f"{b_tag} | + PostSP-Head + FullRes-PyrCalib", res_pyr, t_brecq + t_postsp + t_pyr)

    print("=" * len(header))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
