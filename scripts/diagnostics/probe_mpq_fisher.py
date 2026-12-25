#!/usr/bin/env python3
"""Strict 1-Variable Fair PTQ Benchmark (0 GT labels, 128 unlabeled train crops, local layer-wise):
  1) FP32 (baseline)
  2) RTN (MSE-W/A)
  3) BRECQ+QDrop (Unweighted Feature-MSE, local alpha + LSQ-act + local bias)
  4) MPQ-Fisher (Ours: EXACT SAME params/QDrop/iters, ONLY replacing MSE with
     Local MSE + Rank-1 Count-Integral Projection + Normalized Spatial Fisher)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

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
    _center_crop,
    evaluate_dataset_ptq,
    extract_density_map,
    fold_conv_bn_in_place,
)
from probe_mpq_vs_brecq import (  # noqa: E402
    AdaRoundConv2d,
    QuantModelWrapper,
    build_initialized_quant_model,
    exact_sum_pool,
)


def disable_inplace_activations(module: nn.Module) -> None:
    """Disable inplace=True on ReLU/SiLU so forward hooks never observe post-activation overwrites."""
    for m in module.modules():
        if hasattr(m, "inplace") and isinstance(m.inplace, bool) and m.inplace:
            m.inplace = False


def mpq_fisher_layer_loss(
    ypred: torch.Tensor,
    ytgt: torch.Tensor,
    g_int: torch.Tensor,
    lambda_int: float = 0.2,
    lambda_sp: float = 0.5,
) -> torch.Tensor:
    """Dimension-matched (O(sigma^2)) local layer objective with capped rank-1 projection."""
    diff = ypred.float() - ytgt.float()
    g = g_int.float()
    bsz = diff.shape[0]

    diff_flat = diff.reshape(bsz, -1)
    g_flat = g.reshape(bsz, -1)

    l_mse = diff_flat.pow(2).mean()

    g_norm = g_flat.norm(dim=1, keepdim=True)
    valid = (g_norm.squeeze(1) > 1e-7).float()
    g_unit = g_flat / g_norm.clamp(min=1e-7)
    proj_sq = (g_unit * diff_flat).sum(dim=1).pow(2)
    l_int_raw = (proj_sq * valid).sum() / valid.sum().clamp(min=1.0)
    scale_cap = (l_int_raw.detach() / (2.0 * l_mse.detach() + 1e-12)).clamp(min=1.0)
    l_int = l_int_raw / scale_cap

    g_sq = g_flat.pow(2)
    g_sq_mean = g_sq.mean(dim=1, keepdim=True)
    w_sp = torch.where(
        g_sq_mean > 1e-14,
        (g_sq / g_sq_mean.clamp(min=1e-14)).clamp(min=0.1, max=10.0),
        torch.ones_like(g_sq),
    )
    l_sp = (w_sp * diff_flat.pow(2)).mean()

    return l_mse + lambda_int * l_int + lambda_sp * l_sp


def run_local_reconstruction(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    ordered_names: List[str],
    calib_batches: List[torch.Tensor],
    device: torch.device,
    use_fisher: bool = True,
    lambda_int: float = 0.5,
    lambda_sp: float = 1.0,
    qdrop_prob: float = 0.5,
    tune_local_bias: bool = True,
    iters_per_layer: int = 300,
    lr_alpha: float = 2e-2,
    lr_act: float = 3e-3,
    lr_bias: float = 1e-3,
    reg_weight: float = 1e-2,
) -> QuantModelWrapper:
    fp32_folded.eval()
    for p in fp32_folded.parameters():
        p.requires_grad_(False)

    fp32_mods = dict(fp32_folded.named_modules())
    q_mods = dict(q_wrapper.model.named_modules())
    q_wrapper.set_soft_round(False)

    for layer_name in ordered_names:
        q_layer: AdaRoundConv2d = q_mods[layer_name]
        fp_layer: nn.Conv2d = fp32_mods[layer_name]

        cached_in_q: List[torch.Tensor] = []
        cached_in_fp: List[torch.Tensor] = []
        cached_out_fp: List[torch.Tensor] = []
        cached_grad_fp: List[torch.Tensor] = []

        hq = q_layer.register_forward_pre_hook(
            lambda _m, inp: cached_in_q.append(inp[0].detach().to(dtype=torch.float16, device="cpu"))
        )
        with torch.no_grad():
            for xb in calib_batches:
                _ = q_wrapper(xb.to(device))
        hq.remove()

        out_box: List[torch.Tensor] = []
        in_box: List[torch.Tensor] = []

        def _pre_fp(_m, inp):
            in_box.append(inp[0].detach())

        def _fwd_fp(_m, _inp, out):
            if use_fisher:
                out.retain_grad()
            out_box.append((out, out.detach().clone()))

        hf_pre = fp_layer.register_forward_pre_hook(_pre_fp)
        hf_out = fp_layer.register_forward_hook(_fwd_fp)

        for xb in calib_batches:
            out_box.clear()
            in_box.clear()
            if use_fisher:
                with torch.enable_grad():
                    xb_dev = xb.to(device).requires_grad_(True)
                    y_fp = extract_density_map(fp32_folded(xb_dev))
                    c_fp = y_fp.float().sum(dim=(1, 2, 3))
                    scalar = (2.0 * torch.sqrt(c_fp.clamp(min=0.0) + 0.375)).sum()
                    scalar.backward()
                    yl_ref, yl_clone = out_box[0]
                    cached_out_fp.append(yl_clone.to(dtype=torch.float16, device="cpu"))
                    cached_grad_fp.append(yl_ref.grad.detach().to(dtype=torch.float16, device="cpu"))
                    cached_in_fp.append(in_box[0].to(dtype=torch.float16, device="cpu"))
            else:
                with torch.no_grad():
                    _ = fp32_folded(xb.to(device))
                    _, yl_clone = out_box[0]
                    cached_out_fp.append(yl_clone.to(dtype=torch.float16, device="cpu"))
                    cached_in_fp.append(in_box[0].to(dtype=torch.float16, device="cpu"))

        hf_pre.remove()
        hf_out.remove()

        q_layer.soft_round = True
        b_orig = q_layer.bias.detach().clone()

        params = []
        if q_layer.alpha is not None:
            params.append({"params": [q_layer.alpha], "lr": lr_alpha})
        if q_layer.act_quant.enabled:
            params.append({"params": [q_layer.act_quant.log_scale, q_layer.act_quant.zero_point], "lr": lr_act})
        if tune_local_bias:
            params.append({"params": [q_layer.bias], "lr": lr_bias})

        if not params:
            q_layer.soft_round = False
            continue

        opt = torch.optim.Adam(params)
        n_batches = len(cached_in_q)
        use_qdrop = qdrop_prob > 0.0 and q_layer.act_quant.enabled

        for it in range(iters_per_layer):
            b_idx = it % n_batches
            xin_q = cached_in_q[b_idx].to(device=device, dtype=torch.float32)
            ytgt = cached_out_fp[b_idx].to(device=device, dtype=torch.float32)

            if use_qdrop:
                xin_fp = cached_in_fp[b_idx].to(device=device, dtype=torch.float32)
                xin = torch.where(torch.rand_like(xin_q) < qdrop_prob, xin_fp, xin_q)
            else:
                xin = xin_q

            opt.zero_grad()
            ypred = q_layer(xin)

            if use_fisher:
                g_int = cached_grad_fp[b_idx].to(device=device, dtype=torch.float32)
                loss = mpq_fisher_layer_loss(ypred, ytgt, g_int, lambda_int=lambda_int, lambda_sp=lambda_sp)
            else:
                loss = F.mse_loss(ypred.float(), ytgt.float())

            if tune_local_bias:
                loss = loss + 1e-4 * (q_layer.bias - b_orig).pow(2).mean()

            if q_layer.alpha is not None and it >= int(0.2 * iters_per_layer):
                prog = (it - 0.2 * iters_per_layer) / max(0.8 * iters_per_layer, 1.0)
                beta = 20.0 - 18.0 * prog
                h_soft = q_layer.get_soft_targets()
                loss = loss + reg_weight * (1.0 - (2.0 * h_soft - 1.0).abs().pow(beta)).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_layer.parameters(), max_norm=5.0)
            opt.step()

        q_layer.soft_round = False

    q_wrapper.verify_all_hard()
    return q_wrapper


def run_pre_softplus_affine_calib(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    last_conv_name: str,
    calib_batches: List[torch.Tensor],
    device: torch.device,
    steps: int = 80,
    lr: float = 2e-2,
) -> QuantModelWrapper:
    """Calibrate ONLY (scale, bias) of final out_conv (8 scalars), then fold into w_scale & bias (0 infer cost)."""
    q_wrapper.eval()
    q_wrapper.set_soft_round(False)
    last_layer: AdaRoundConv2d = dict(q_wrapper.model.named_modules())[last_conv_name]
    c_out = last_layer.weight_fp32.shape[0]

    cached_fp = []
    with torch.no_grad():
        for xb in calib_batches:
            y_fp = extract_density_map(fp32_folded(xb.to(device))).detach().float()
            cached_fp.append((y_fp.sum(dim=(1, 2, 3)).cpu(), exact_sum_pool(y_fp, 16).cpu()))

    log_a = nn.Parameter(torch.zeros(c_out, device=device))
    b_shift = nn.Parameter(torch.zeros(c_out, device=device))

    def _affine_hook(_m, _inp, out):
        return out * log_a.exp().view(1, -1, 1, 1) + b_shift.view(1, -1, 1, 1)

    h = last_layer.register_forward_hook(_affine_hook)
    opt = torch.optim.Adam([log_a, b_shift], lr=lr)

    for step in range(steps):
        idx = step % len(calib_batches)
        xb = calib_batches[idx].to(device)
        c_fp, m16_fp = cached_fp[idx][0].to(device), cached_fp[idx][1].to(device)
        opt.zero_grad()
        y_q = q_wrapper(xb).float()
        c_q = y_q.sum(dim=(1, 2, 3))
        m16_q = exact_sum_pool(y_q, 16)
        l_cnt = F.l1_loss(2.0 * torch.sqrt(c_q.clamp(min=0.0) + 0.375), 2.0 * torch.sqrt(c_fp.clamp(min=0.0) + 0.375))
        l_sp = F.l1_loss(2.0 * torch.sqrt(m16_q.clamp(min=0.0) + 0.375), 2.0 * torch.sqrt(m16_fp.clamp(min=0.0) + 0.375))
        loss = l_cnt + 4.0 * l_sp + 1e-2 * (log_a.pow(2).mean() + 0.1 * b_shift.pow(2).mean())
        loss.backward()
        opt.step()

    with torch.no_grad():
        y_hooked = q_wrapper(calib_batches[0][:1].to(device)).detach()
    h.remove()

    # Exact integer-preserving fold: scale BOTH weight_fp32 and w_scale so w_int is unchanged!
    with torch.no_grad():
        a_scale = log_a.exp().detach()
        last_layer.weight_fp32.mul_(a_scale.view(-1, 1, 1, 1))
        last_layer.w_scale.mul_(a_scale.view(-1, 1, 1, 1))
        last_layer.bias.mul_(a_scale).add_(b_shift.detach())
        y_folded = q_wrapper(calib_batches[0][:1].to(device)).detach()
        fold_err = (y_hooked - y_folded).abs().max().item()
        assert fold_err < 1e-3, f"Pre-Softplus affine fold mismatch: {fold_err:.2e}"

    q_wrapper.verify_all_hard()
    return q_wrapper


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair Local PTQ Benchmark: BRECQ+QDrop vs MPQ-Fisher")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calib-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--calib-bs", type=int, default=8)
    parser.add_argument("--calib-crop", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--dense-thresh", type=float, default=500.0)
    parser.add_argument("--bits-list", type=str, default="W8A8,W4A8,W4A4")
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--qdrop-prob", type=float, default=0.5)
    parser.add_argument("--lambda-int", type=float, default=0.2)
    parser.add_argument("--lambda-sp", type=float, default=0.5)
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
    n_fused = fold_conv_bn_in_place(fp32_folded)
    disable_inplace_activations(fp32_folded)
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
    # Count-stratified calibration sampling (CrowdCC convention: covers S0, sparse, moderate, dense)
    gt_counts = [
        int(it["points_tensor"].shape[0]) if it.get("points_tensor") is not None else len(it.get("points", []))
        for it in calib_ds.items
    ]
    order_by_count = np.argsort(gt_counts)
    strat_pos = np.linspace(0, len(order_by_count) - 1, min(args.calib_samples, len(order_by_count)), dtype=int)
    chosen_idx = [int(order_by_count[p]) for p in strat_pos]
    calib_list = [_center_crop(calib_ds[i]["image"], args.calib_crop).unsqueeze(0) for i in chosen_idx]
    calib_batches = [
        torch.cat(calib_list[i : i + args.calib_bs], dim=0)
        for i in range(0, len(calib_list), args.calib_bs)
    ]
    print(
        f"Prepared {len(calib_list)} count-stratified calib images "
        f"(GT min={min(gt_counts[i] for i in chosen_idx)}, max={max(gt_counts[i] for i in chosen_idx)}) | "
        f"first_last_8bit={args.keep_first_last_8bit}",
        flush=True,
    )

    test_ds = CrowdManifestDataset(
        Path(args.test_manifest), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode,
    )
    n_eval = min(len(test_ds), args.limit_test) if args.limit_test is not None else len(test_ds)
    print(f"Test set: {n_eval} images from {args.test_manifest}\n", flush=True)

    fp32_res = evaluate_dataset_ptq(fp32_folded, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
    fp32_mae = fp32_res["MAE"]
    all_results: Dict[str, Dict] = {"FP32": fp32_res}

    header = f"{'Setting / Method':<38} | {'MAE':>7} | {'dMAE':>7} | {'RMSE':>7} | {'NAE':>6} | {'Bias':>8} | {'S0':>7} | {'Dense':>7} | {'Time':>5}"
    print("=" * len(header))
    print(header)
    print("-" * len(header), flush=True)

    def _print_row(label: str, res: Dict, sec: float = 0.0):
        delta = res["MAE"] - fp32_mae
        s0_str = f"{res['S0_MAE']:7.2f}" if not math.isnan(res["S0_MAE"]) else "    n/a"
        dn_str = f"{res['Dense']:7.2f}" if not math.isnan(res["Dense"]) else "    n/a"
        print(
            f"{label:<38} | {res['MAE']:7.2f} | {delta:+7.2f} | {res['RMSE']:7.2f} | "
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
        if args.keep_first_last_8bit and (w_bits < 8 or a_bits < 8) and len(ordered_names) >= 2:
            # BRECQ / QDrop convention: keep first & last Conv2d at W8A8
            q_mods = dict(base_q.model.named_modules())
            fp_mods = dict(fp32_folded.named_modules())
            for edge_name in (ordered_names[0], ordered_names[-1]):
                old_q = q_mods[edge_name]
                fp_c = fp_mods[edge_name]
                parent_path, _, child_attr = edge_name.rpartition(".")
                parent = q_mods[parent_path] if parent_path else base_q.model
                new_q = AdaRoundConv2d(
                    fp_c, w_bits=8, a_bits=8,
                    act_scale=float(old_q.act_quant.log_scale.exp().item()),
                    act_zp=float(old_q.act_quant.zero_point.item()),
                ).to(device)
                setattr(parent, child_attr, new_q)
        t_init = time.time() - t0

        base_q.set_soft_round(False)
        base_q.verify_all_hard()
        res_rtn = evaluate_dataset_ptq(base_q, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_RTN"] = res_rtn
        _print_row(f"{b_tag} | RTN (MSE-W/A)", res_rtn, t_init)

        t0 = time.time()
        m_brecq = run_local_reconstruction(
            fp32_folded, copy.deepcopy(base_q), ordered_names, calib_batches, device,
            use_fisher=False, qdrop_prob=args.qdrop_prob, tune_local_bias=False, iters_per_layer=args.iters,
        )
        t_brecq = time.time() - t0
        res_brecq = evaluate_dataset_ptq(m_brecq, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_BRECQ_QDrop_MSE"] = res_brecq
        _print_row(f"{b_tag} | BRECQ+QDrop (Feature-MSE)", res_brecq, t_brecq)

        t0 = time.time()
        m_mpq = run_local_reconstruction(
            fp32_folded, copy.deepcopy(base_q), ordered_names, calib_batches, device,
            use_fisher=True, lambda_int=args.lambda_int, lambda_sp=args.lambda_sp,
            qdrop_prob=args.qdrop_prob, tune_local_bias=False, iters_per_layer=args.iters,
        )
        t_mpq = time.time() - t0
        res_mpq = evaluate_dataset_ptq(m_mpq, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_MPQ_Fisher_Ours"] = res_mpq
        _print_row(f"{b_tag} | MPQ-Fisher (Ours)", res_mpq, t_mpq)

        t0 = time.time()
        m_mpq_aff = run_pre_softplus_affine_calib(
            fp32_folded, copy.deepcopy(m_mpq), ordered_names[-1], calib_batches, device,
        )
        t_aff = time.time() - t0
        res_aff = evaluate_dataset_ptq(m_mpq_aff, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_MPQ_Fisher_Affine"] = res_aff
        _print_row(f"{b_tag} | MPQ-Fisher + Affine8p", res_aff, t_mpq + t_aff)

    print("=" * len(header))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
