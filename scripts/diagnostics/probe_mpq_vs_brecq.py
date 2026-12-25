#!/usr/bin/env python3
"""Fair PTQ Benchmark on Crowd Counting (0 GT labels, 64 unlabeled train images):
  1) FP32 (baseline)
  2) RTN + MSE-Weight/Act
  3) Layer-wise AdaRound (BRECQ-style Feature-MSE)
  4) E2E Pixel-MSE PTQ (AdaRound + LSQ-Act + INT32 Bias, isotropic MSE objective)
  5) MPQ (Ours: Rank-1 Integral + Multi-Scale Spatial Anscombe Measure + Post-Snap INT32 Bias)

Tests W8A8, W4A8, and W4A4 (all Conv W4A4, output density map 8-bit).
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


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


@torch.no_grad()
def compute_mse_weight_scale_per_channel(w: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 32:
        return torch.ones((w.shape[0], 1, 1, 1), device=w.device, dtype=w.dtype)
    qmax = float((1 << (bits - 1)) - 1)
    qmin = float(-(1 << (bits - 1)))
    wf = w.detach().float()
    max_abs = wf.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)

    best_scale = max_abs / qmax
    best_err = torch.full((w.shape[0], 1, 1, 1), float("inf"), device=w.device)

    for alpha in np.linspace(0.65, 1.0, 20):
        sc = (max_abs * float(alpha)) / qmax
        wq = torch.clamp(torch.round(wf / sc), qmin, qmax) * sc
        err = (wf - wq).pow(2).sum(dim=(1, 2, 3), keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, sc, best_scale)

    return best_scale.to(dtype=w.dtype)


class LSQAsymActQuantizer(nn.Module):
    def __init__(self, bits: int = 8, init_scale: float = 1.0, init_zp: float = 0.0):
        super().__init__()
        self.bits = bits
        self.qmax = float((1 << bits) - 1) if bits < 32 else 1.0
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(init_scale, 1e-6)), dtype=torch.float32))
        self.zero_point = nn.Parameter(torch.tensor(float(init_zp), dtype=torch.float32))
        self.enabled = bits < 32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        s = self.log_scale.exp().clamp(min=1e-6, max=1e3)
        zp = torch.clamp(round_ste(self.zero_point), 0.0, self.qmax)
        x_int = torch.clamp(round_ste(x / s) + zp, 0.0, self.qmax)
        return (x_int - zp) * s


class AdaRoundConv2d(nn.Module):
    GAMMA = -0.1
    ZETA = 1.1

    def __init__(self, conv: nn.Conv2d, w_bits: int, a_bits: int, act_scale: float, act_zp: float):
        super().__init__()
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.w_bits = w_bits
        self.a_bits = a_bits

        w = conv.weight.detach().clone().float()
        self.register_buffer("weight_fp32", w)

        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.detach().clone().float())
        else:
            self.bias = nn.Parameter(torch.zeros(w.shape[0], dtype=torch.float32))

        self.act_quant = LSQAsymActQuantizer(bits=a_bits, init_scale=act_scale, init_zp=act_zp)

        if w_bits < 32:
            self.qmax = float((1 << (w_bits - 1)) - 1)
            self.qmin = float(-(1 << (w_bits - 1)))
            w_scale = compute_mse_weight_scale_per_channel(w, w_bits)
            self.register_buffer("w_scale", w_scale)

            w_floor = torch.floor(w / w_scale)
            rest = ((w / w_scale) - w_floor).clamp(1e-4, 1.0 - 1e-4)
            init_alpha = -torch.log((self.ZETA - self.GAMMA) / (rest - self.GAMMA) - 1.0)
            self.alpha = nn.Parameter(init_alpha)
        else:
            self.qmax, self.qmin = 1.0, -1.0
            self.register_buffer("w_scale", torch.ones((w.shape[0], 1, 1, 1)))
            self.alpha = None

        self.soft_round = False

    def get_soft_targets(self) -> torch.Tensor:
        return torch.clamp(torch.sigmoid(self.alpha) * (self.ZETA - self.GAMMA) + self.GAMMA, 0.0, 1.0)

    def get_quantized_weight(self) -> torch.Tensor:
        if self.w_bits >= 32:
            return self.weight_fp32
        w_floor = torch.floor(self.weight_fp32 / self.w_scale)
        if self.soft_round:
            w_int = w_floor + self.get_soft_targets()
        else:
            w_int = w_floor + (self.alpha >= 0.0).float()
        return torch.clamp(w_int, self.qmin, self.qmax) * self.w_scale

    def verify_hard_integer(self) -> None:
        if self.w_bits >= 32:
            return
        assert not self.soft_round, "Must disable soft_round before eval!"
        q_int = self.get_quantized_weight() / self.w_scale
        max_dev = (q_int - q_int.round()).abs().max().item()
        assert max_dev < 1e-4, f"Weights are not hard integers (dev={max_dev:.2e})!"
        assert q_int.min().item() >= self.qmin - 1e-3 and q_int.max().item() <= self.qmax + 1e-3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            self.act_quant(x), self.get_quantized_weight(), self.bias,
            self.stride, self.padding, self.dilation, self.groups,
        )


class QuantModelWrapper(nn.Module):
    def __init__(self, model: nn.Module, out_bits: int, out_scale: float, out_zp: float):
        super().__init__()
        self.model = model
        self.out_quant = LSQAsymActQuantizer(bits=out_bits, init_scale=out_scale, init_zp=out_zp)

    def set_soft_round(self, flag: bool) -> None:
        for m in self.modules():
            if isinstance(m, AdaRoundConv2d):
                m.soft_round = flag

    def verify_all_hard(self) -> None:
        for m in self.modules():
            if isinstance(m, AdaRoundConv2d):
                m.verify_hard_integer()

    def adaround_reg_loss(self, beta: float) -> torch.Tensor:
        reg = torch.zeros((), device=next(self.parameters()).device)
        count = 0
        for m in self.modules():
            if isinstance(m, AdaRoundConv2d) and m.alpha is not None:
                h = m.get_soft_targets()
                reg = reg + (1.0 - (2.0 * h - 1.0).abs().pow(beta)).sum()
                count += h.numel()
        return reg / max(count, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_quant(extract_density_map(self.model(x)))


@torch.no_grad()
def build_initialized_quant_model(
    fp32_folded: nn.Module,
    calib_batches: List[torch.Tensor],
    w_bits: int,
    a_bits: int,
    out_bits: int,
    device: torch.device,
) -> Tuple[QuantModelWrapper, List[str]]:
    fp32_copy = copy.deepcopy(fp32_folded).to(device).eval()
    conv_observers: Dict[str, ActivationObserver] = {}
    ordered_names: List[str] = []
    hooks = []

    for name, mod in fp32_copy.named_modules():
        if isinstance(mod, nn.Conv2d):
            obs = ActivationObserver(bits=a_bits, method="mse").to(device)
            conv_observers[name] = obs

            def _make_hook(n: str, o: ActivationObserver):
                def _hook(_m, inp):
                    if n not in ordered_names:
                        ordered_names.append(n)
                    o.observe(inp[0])
                return _hook

            hooks.append(mod.register_forward_pre_hook(_make_hook(name, obs)))

    out_obs = ActivationObserver(bits=out_bits, method="mse").to(device) if out_bits < 32 else None

    for xb in calib_batches:
        dmap = extract_density_map(fp32_copy(xb.to(device)))
        if out_obs is not None:
            out_obs.observe(dmap)

    for h in hooks:
        h.remove()
    for obs in conv_observers.values():
        obs.finalize()
    if out_obs is not None:
        out_obs.finalize()

    def _replace(parent: nn.Module, prefix: str = ""):
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Conv2d) and full_name in conv_observers:
                o = conv_observers[full_name]
                setattr(
                    parent, name,
                    AdaRoundConv2d(child, w_bits=w_bits, a_bits=a_bits, act_scale=float(o.scale.item()), act_zp=float(o.zero_point.item())),
                )
            else:
                _replace(child, full_name)

    _replace(fp32_copy)
    out_sc = float(out_obs.scale.item()) if out_obs is not None else 1.0
    out_zp = float(out_obs.zero_point.item()) if out_obs is not None else 0.0
    wrapper = QuantModelWrapper(fp32_copy, out_bits=out_bits, out_scale=out_sc, out_zp=out_zp).to(device).eval()
    return wrapper, ordered_names


def anscombe_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(
        2.0 * torch.sqrt(pred.float().clamp(min=0.0) + 0.375),
        2.0 * torch.sqrt(target.float().clamp(min=0.0) + 0.375),
    )


def exact_sum_pool(dmap: torch.Tensor, grid: int) -> torch.Tensor:
    b, c, h, w = dmap.shape
    return dmap.reshape(b, c, grid, h // grid, grid, w // grid).sum(dim=(3, 5))


def mpq_objective(y_q: torch.Tensor, y_fp32: torch.Tensor) -> torch.Tensor:
    c_q = y_q.float().sum(dim=(1, 2, 3))
    c_fp = y_fp32.float().sum(dim=(1, 2, 3))
    l_int = anscombe_l1(c_q, c_fp)

    m8_q, m8_fp = exact_sum_pool(y_q.float(), 8), exact_sum_pool(y_fp32.float(), 8)
    m32_q, m32_fp = exact_sum_pool(y_q.float(), 32), exact_sum_pool(y_fp32.float(), 32)
    l_spatial = anscombe_l1(m8_q, m8_fp) + anscombe_l1(m32_q, m32_fp)

    l_pix = anscombe_l1(y_q.float(), y_fp32.float())
    return 1.0 * l_int + 1.0 * l_spatial + 0.5 * l_pix


def pixel_mse_objective(y_q: torch.Tensor, y_fp32: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(y_q.float(), y_fp32.float())


def run_layerwise_adaround_mse(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    ordered_names: List[str],
    calib_batches: List[torch.Tensor],
    device: torch.device,
    iters_per_layer: int = 200,
    lr_alpha: float = 2e-2,
    lr_act: float = 5e-3,
    reg_weight: float = 1e-2,
) -> QuantModelWrapper:
    fp32_mods = dict(fp32_folded.named_modules())
    q_mods = dict(q_wrapper.model.named_modules())
    q_wrapper.set_soft_round(False)

    for layer_name in ordered_names:
        q_layer: AdaRoundConv2d = q_mods[layer_name]
        fp_layer: nn.Conv2d = fp32_mods[layer_name]
        cached_in_q: List[torch.Tensor] = []
        cached_out_fp: List[torch.Tensor] = []

        h_q = q_layer.register_forward_pre_hook(lambda _m, inp: cached_in_q.append(inp[0].detach().cpu()))
        h_fp = fp_layer.register_forward_hook(lambda _m, _inp, out: cached_out_fp.append(out.detach().cpu()))
        with torch.no_grad():
            for xb in calib_batches:
                xb_dev = xb.to(device)
                _ = q_wrapper(xb_dev)
                _ = fp32_folded(xb_dev)
        h_q.remove()
        h_fp.remove()

        q_layer.soft_round = True
        params = []
        if q_layer.alpha is not None:
            params.append({"params": [q_layer.alpha], "lr": lr_alpha})
        if q_layer.act_quant.enabled:
            params.append({"params": [q_layer.act_quant.log_scale, q_layer.act_quant.zero_point], "lr": lr_act})
        if not params:
            q_layer.soft_round = False
            continue

        opt = torch.optim.Adam(params)
        n_batches = len(cached_in_q)
        for it in range(iters_per_layer):
            b_idx = it % n_batches
            opt.zero_grad()
            ypred = q_layer(cached_in_q[b_idx].to(device))
            loss_mse = F.mse_loss(ypred.float(), cached_out_fp[b_idx].to(device).float())
            if q_layer.alpha is not None and it >= int(0.2 * iters_per_layer):
                prog = (it - 0.2 * iters_per_layer) / max(0.8 * iters_per_layer, 1.0)
                beta = 20.0 - 18.0 * prog
                h_soft = q_layer.get_soft_targets()
                loss = loss_mse + reg_weight * (1.0 - (2.0 * h_soft - 1.0).abs().pow(beta)).mean()
            else:
                loss = loss_mse
            loss.backward()
            opt.step()
        q_layer.soft_round = False

    q_wrapper.verify_all_hard()
    return q_wrapper


def run_e2e_ptq(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    calib_batches: List[torch.Tensor],
    device: torch.device,
    mode: str = "mpq",
    epochs: int = 45,
    post_snap_epochs: int = 8,
    lr_alpha: float = 1.5e-2,
    lr_act: float = 3e-3,
    lr_bias: float = 2e-3,
    reg_weight: float = 0.05,
) -> QuantModelWrapper:
    cached_y_fp32: List[torch.Tensor] = []
    with torch.no_grad():
        for xb in calib_batches:
            cached_y_fp32.append(extract_density_map(fp32_folded(xb.to(device))).detach().cpu())

    obj_fn = mpq_objective if mode == "mpq" else pixel_mse_objective

    alpha_params, act_params, bias_params = [], [], []
    for m in q_wrapper.modules():
        if isinstance(m, AdaRoundConv2d):
            if m.alpha is not None:
                alpha_params.append(m.alpha)
            if m.act_quant.enabled:
                act_params.extend([m.act_quant.log_scale, m.act_quant.zero_point])
            bias_params.append(m.bias)
    if q_wrapper.out_quant.enabled:
        act_params.extend([q_wrapper.out_quant.log_scale, q_wrapper.out_quant.zero_point])

    param_groups = []
    if alpha_params:
        param_groups.append({"params": alpha_params, "lr": lr_alpha})
    if act_params:
        param_groups.append({"params": act_params, "lr": lr_act})
    if bias_params:
        param_groups.append({"params": bias_params, "lr": lr_bias})

    opt = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)

    q_wrapper.set_soft_round(True)
    eff_reg_w = reg_weight if mode == "mpq" else reg_weight * 1e-4

    for ep in range(epochs):
        prog = max(0.0, (ep - int(0.2 * epochs)) / max(0.8 * epochs, 1.0))
        beta = 20.0 - 18.0 * prog
        use_reg = ep >= int(0.2 * epochs)
        for xb, y_fp_cpu in zip(calib_batches, cached_y_fp32):
            opt.zero_grad()
            y_q = q_wrapper(xb.to(device))
            loss_task = obj_fn(y_q, y_fp_cpu.to(device))
            loss = loss_task + eff_reg_w * q_wrapper.adaround_reg_loss(beta) if (use_reg and alpha_params) else loss_task
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_wrapper.parameters(), max_norm=5.0)
            opt.step()
        scheduler.step()

    q_wrapper.set_soft_round(False)
    q_wrapper.verify_all_hard()

    if post_snap_epochs > 0 and (bias_params or act_params):
        snap_groups = []
        if bias_params:
            snap_groups.append({"params": bias_params, "lr": lr_bias * 0.5})
        if act_params:
            snap_groups.append({"params": act_params, "lr": lr_act * 0.3})
        opt_snap = torch.optim.Adam(snap_groups)
        for _ in range(post_snap_epochs):
            for xb, y_fp_cpu in zip(calib_batches, cached_y_fp32):
                opt_snap.zero_grad()
                loss = obj_fn(q_wrapper(xb.to(device)), y_fp_cpu.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bias_params + act_params, max_norm=5.0)
                opt_snap.step()

    q_wrapper.verify_all_hard()
    return q_wrapper


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair PTQ Benchmark: RTN vs AdaRound(BRECQ) vs E2E-MSE vs MPQ")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calib-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--calib-bs", type=int, default=8)
    parser.add_argument("--calib-crop", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--dense-thresh", type=float, default=500.0)
    parser.add_argument("--bits-list", type=str, default="W8A8,W4A8,W4A4")
    parser.add_argument("--e2e-epochs", type=int, default=45)
    parser.add_argument("--layer-iters", type=int, default=200)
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
    step = max(1, len(calib_ds) // args.calib_samples)
    chosen_idx = list(range(0, len(calib_ds), step))[: args.calib_samples]
    calib_list = [_center_crop(calib_ds[i]["image"], args.calib_crop).unsqueeze(0) for i in chosen_idx]
    calib_batches = [
        torch.cat(calib_list[i : i + args.calib_bs], dim=0)
        for i in range(0, len(calib_list), args.calib_bs)
    ]
    print(f"Prepared {len(calib_list)} calib images ({len(calib_batches)} batches of {args.calib_bs}x{args.calib_crop})", flush=True)

    test_ds = CrowdManifestDataset(
        Path(args.test_manifest), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode,
    )
    n_eval = min(len(test_ds), args.limit_test) if args.limit_test is not None else len(test_ds)
    print(f"Test set: {n_eval} images from {args.test_manifest}\n", flush=True)

    fp32_res = evaluate_dataset_ptq(fp32_folded, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
    fp32_mae = fp32_res["MAE"]
    all_results: Dict[str, Dict] = {"FP32": fp32_res}

    header = f"{'Setting / Method':<34} | {'MAE':>7} | {'dMAE':>7} | {'RMSE':>7} | {'NAE':>6} | {'Bias':>8} | {'S0':>7} | {'Dense':>7} | {'Time':>5}"
    print("=" * len(header))
    print(header)
    print("-" * len(header), flush=True)

    def _print_row(label: str, res: Dict, sec: float = 0.0):
        delta = res["MAE"] - fp32_mae
        s0_str = f"{res['S0_MAE']:7.2f}" if not math.isnan(res["S0_MAE"]) else "    n/a"
        dn_str = f"{res['Dense']:7.2f}" if not math.isnan(res["Dense"]) else "    n/a"
        print(
            f"{label:<34} | {res['MAE']:7.2f} | {delta:+7.2f} | {res['RMSE']:7.2f} | "
            f"{res['NAE']:6.3f} | {res['Bias']:+8.2f} | {s0_str} | {dn_str} | {sec:4.0f}s",
            flush=True,
        )

    _print_row("FP32 (baseline)", fp32_res, 0.0)

    bit_map = {"W8A8": (8, 8, 8), "W4A8": (4, 8, 8), "W4A4": (4, 4, 8)}

    for b_tag in [s.strip().upper() for s in args.bits_list.split(",") if s.strip()]:
        w_bits, a_bits, out_bits = bit_map[b_tag]
        print("-" * len(header), flush=True)

        t0 = time.time()
        base_q, ordered_names = build_initialized_quant_model(
            fp32_folded, calib_batches, w_bits=w_bits, a_bits=a_bits, out_bits=out_bits, device=device
        )
        init_sec = time.time() - t0

        base_q.set_soft_round(False)
        base_q.verify_all_hard()
        res_rtn = evaluate_dataset_ptq(base_q, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_RTN_MSE"] = res_rtn
        _print_row(f"{b_tag} | RTN (MSE-W/A)", res_rtn, init_sec)

        t0 = time.time()
        m_brecq = run_layerwise_adaround_mse(
            fp32_folded, copy.deepcopy(base_q), ordered_names, calib_batches, device, iters_per_layer=args.layer_iters
        )
        t_brecq = time.time() - t0
        res_brecq = evaluate_dataset_ptq(m_brecq, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_AdaRound_LayerMSE"] = res_brecq
        _print_row(f"{b_tag} | AdaRound (Layer-MSE)", res_brecq, t_brecq)

        t0 = time.time()
        m_e2e_mse = run_e2e_ptq(
            fp32_folded, copy.deepcopy(m_brecq), calib_batches, device, mode="e2e_mse", epochs=args.e2e_epochs
        )
        t_mse = time.time() - t0
        res_e2e_mse = evaluate_dataset_ptq(m_e2e_mse, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_E2E_PixelMSE"] = res_e2e_mse
        _print_row(f"{b_tag} | E2E Pixel-MSE", res_e2e_mse, t_brecq + t_mse)

        t0 = time.time()
        m_mpq = run_e2e_ptq(
            fp32_folded, copy.deepcopy(m_brecq), calib_batches, device, mode="mpq", epochs=args.e2e_epochs
        )
        t_mpq = time.time() - t0
        res_mpq = evaluate_dataset_ptq(m_mpq, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_MPQ_Ours"] = res_mpq
        _print_row(f"{b_tag} | MPQ (Ours)", res_mpq, t_brecq + t_mpq)

    print("=" * len(header))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
