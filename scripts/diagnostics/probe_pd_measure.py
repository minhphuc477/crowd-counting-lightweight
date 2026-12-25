#!/usr/bin/env python3
"""PD-Measure — Exact Non-Linear Downstream Measure PTQ Benchmark (0 GT labels, 0 inference overhead):
  1) FP32 (baseline)
  2) RTN (first/last 8-bit)
  3) BRECQ+QDrop (Block-MSE, ICLR 2021/2022)
  4) PD-Quant (Block-MSE + Downstream Pixel-MSE, CVPR 2023 baseline)
  5) PD-Measure (Ours: Block-MSE + Exact Downstream Unbiased Anscombe-L2 Integral & 16x16 Spatial Measure)
  6) PD-Measure + FullRes-Aff8p-L2 (8 scalars on final out_conv, out_quant-aware Anscombe-L2, exact fold)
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
    _center_crop,
    evaluate_dataset_ptq,
    extract_density_map,
    fold_conv_bn_in_place,
)
from probe_mpq_vs_brecq import QuantModelWrapper  # noqa: E402
from probe_mpq_path import (  # noqa: E402
    QDropAdaRoundConv2d,
    build_quant_model_first_last,
    disable_inplace_activations,
    discover_reconstruction_blocks,
    select_stratified_indices,
)


def anscombe_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean-preserving L2 in Anscombe variance-stabilized space (no L1 median negative-bias shrinkage)."""
    a_p = 2.0 * torch.sqrt(pred.float().clamp(min=0.0) + 0.375)
    a_t = 2.0 * torch.sqrt(target.float().clamp(min=0.0) + 0.375)
    return F.mse_loss(a_p, a_t)


def exact_sum_pool_grid(dmap: torch.Tensor, grid: int = 16) -> torch.Tensor:
    """Exact mass-conserving spatial sum pooling to (B, C, grid, grid)."""
    b, c, h, w = dmap.shape
    if h % grid == 0 and w % grid == 0:
        return dmap.reshape(b, c, grid, h // grid, grid, w // grid).sum(dim=(3, 5))
    return F.adaptive_avg_pool2d(dmap, (grid, grid)) * (float(h * w) / float(grid * grid))


def downstream_pd_loss(
    y_hyb: torch.Tensor,
    y_fp: torch.Tensor,
    mode: str,  # "pd_mse" | "pd_measure"
    lambda_cnt: float = 0.15,
    lambda_sp: float = 4.0,
) -> torch.Tensor:
    yf = y_hyb.float()
    tf = y_fp.float()
    if mode == "pd_mse":
        var_t = tf.var().clamp(min=1e-6)
        return F.mse_loss(yf, tf) / var_t
    if mode == "pd_measure":
        c_q = yf.sum(dim=(1, 2, 3))
        c_t = tf.sum(dim=(1, 2, 3))
        l_cnt = anscombe_l2(c_q, c_t)

        m16_q = exact_sum_pool_grid(yf, 16)
        m16_t = exact_sum_pool_grid(tf, 16)
        l_sp = anscombe_l2(m16_q, m16_t)
        return lambda_cnt * l_cnt + lambda_sp * l_sp
    raise ValueError(f"Unknown mode: {mode}")


def run_blockwise_pd(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    block_names: List[str],
    calib_batches: List[torch.Tensor],
    device: torch.device,
    mode: str = "pd_measure",  # "local_mse" | "pd_mse" | "pd_measure"
    lambda_pd: float = 0.5,
    lambda_cnt: float = 0.15,
    lambda_sp: float = 4.0,
    qdrop_prob: float = 0.5,
    iters_per_block: int = 250,
    lr_alpha: float = 2e-2,
    lr_act: float = 3e-3,
    reg_weight: float = 1e-2,
) -> QuantModelWrapper:
    """1-to-1 fair block-wise reconstruction:
      - local_mse  : BRECQ+QDrop (ICLR 2021/2022)
      - pd_mse     : PD-Quant (CVPR 2023, downstream Pixel-MSE)
      - pd_measure : PD-Measure (Ours, downstream Unbiased Anscombe-L2 Integral + 16x16 Spatial)
    """
    fp32_folded.eval()
    disable_inplace_activations(fp32_folded)
    disable_inplace_activations(q_wrapper)
    for p in fp32_folded.parameters():
        p.requires_grad_(False)

    cached_y_fp_final: List[torch.Tensor] = []
    if mode != "local_mse":
        with torch.no_grad():
            for xb in calib_batches:
                yf = extract_density_map(fp32_folded(xb.to(device))).detach().to(dtype=torch.float16, device="cpu")
                cached_y_fp_final.append(yf)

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

        with torch.no_grad():
            blk_var = float(torch.cat([t.float() for t in cached_out_fp[:4]], dim=0).var().clamp(min=1e-5).item())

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
            l_local = F.mse_loss(ypred.float(), ytgt.float()) / blk_var

            if mode != "local_mse":
                xb_dev = calib_batches[b_idx].to(device)
                y_fp_final = cached_y_fp_final[b_idx].to(device=device, dtype=torch.float32)

                h_inj = fp_blk.register_forward_hook(lambda _m, _inp, _out: ypred)
                try:
                    y_hyb = extract_density_map(fp32_folded(xb_dev))
                finally:
                    h_inj.remove()

                l_pd = downstream_pd_loss(
                    y_hyb, y_fp_final, mode=mode, lambda_cnt=lambda_cnt, lambda_sp=lambda_sp
                )
                loss_rec = l_local + lambda_pd * l_pd
            else:
                loss_rec = l_local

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


def run_fullres_aff8p_l2(
    fp32_folded: nn.Module,
    q_wrapper: QuantModelWrapper,
    last_conv_name: str,
    calib_ds: CrowdManifestDataset,
    fullres_indices: List[int],
    device: torch.device,
    epochs: int = 6,
    lr: float = 1e-2,
) -> QuantModelWrapper:
    """8-scalar out_conv calibration with out_quant STE and mean-preserving Anscombe-L2; bit-exact fold."""
    q_wrapper.eval()
    q_wrapper.set_soft_round(False)
    for p in q_wrapper.parameters():
        p.requires_grad_(False)

    last_layer: QDropAdaRoundConv2d = dict(q_wrapper.model.named_modules())[last_conv_name]
    c_out = int(last_layer.weight_fp32.shape[0])

    full_tensors: List[torch.Tensor] = []
    fp_targets: List[Tuple[float, torch.Tensor]] = []
    with torch.no_grad():
        for idx in fullres_indices:
            x = calib_ds[idx]["image"].unsqueeze(0)
            y_fp = extract_density_map(fp32_folded(x.to(device))).detach().float()
            c_fp = float(y_fp.sum().item())
            m8_fp = exact_sum_pool_grid(y_fp, 8)
            full_tensors.append(x)
            fp_targets.append((c_fp, m8_fp.cpu()))

    log_a = nn.Parameter(torch.zeros(c_out, device=device))
    b_shift = nn.Parameter(torch.zeros(c_out, device=device))

    def _aff_hook(_m, _inp, out):
        return out * log_a.exp().view(1, -1, 1, 1) + b_shift.view(1, -1, 1, 1)

    h = last_layer.register_forward_hook(_aff_hook)
    opt = torch.optim.Adam([log_a, b_shift], lr=lr)
    n_imgs = len(full_tensors)
    accum = 8
    total_steps = max(epochs * math.ceil(n_imgs / accum), 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.02)
    order_rng = np.random.RandomState(0)

    for _ in range(epochs):
        perm = order_rng.permutation(n_imgs)
        opt.zero_grad()
        for step_i, idx_pos in enumerate(perm):
            x_cpu = full_tensors[int(idx_pos)]
            c_fp_val, m8_fp_cpu = fp_targets[int(idx_pos)]
            y_q = q_wrapper(x_cpu.to(device)).float()
            c_q = y_q.sum()
            m8_q = exact_sum_pool_grid(y_q, 8)
            c_fp_t = torch.tensor(c_fp_val, device=device, dtype=torch.float32)
            l_cnt = anscombe_l2(c_q, c_fp_t)
            l_sp = anscombe_l2(m8_q, m8_fp_cpu.to(device))
            reg = 0.05 * log_a.pow(2).mean() + 0.01 * b_shift.pow(2).mean()
            ((0.25 * l_cnt + 4.0 * l_sp + reg) / float(accum)).backward()
            if (step_i + 1) % accum == 0 or (step_i + 1) == n_imgs:
                torch.nn.utils.clip_grad_norm_([log_a, b_shift], max_norm=2.0)
                opt.step()
                sched.step()
                opt.zero_grad()

    layer_in_box: List[torch.Tensor] = []
    layer_out_box: List[torch.Tensor] = []
    def _cap(_m, inp, out):
        layer_in_box.append(inp[0].detach().clone())
        layer_out_box.append(out.detach().clone())

    h_cap = last_layer.register_forward_hook(_cap)
    with torch.no_grad():
        test_x = full_tensors[0].to(device)
        y_before = extract_density_map(q_wrapper.model(test_x)).clone()
    h_cap.remove()
    h.remove()

    with torch.no_grad():
        last_layer.freeze_integer_weights()
        a_scale = log_a.exp().detach()
        b_val = b_shift.detach()
        last_layer.w_scale.mul_(a_scale.view(-1, 1, 1, 1))
        if last_layer.bias is None:
            last_layer.bias = nn.Parameter(b_val.clone(), requires_grad=False)
        else:
            last_layer.bias.mul_(a_scale).add_(b_val)
        layer_err = (layer_out_box[0] - last_layer(layer_in_box[0])).abs().max().item()
        assert layer_err < 1e-4, f"out_conv exact fold mismatch: {layer_err:.2e}"
        y_after = extract_density_map(q_wrapper.model(test_x))
        c_b, c_a = float(y_before.sum().item()), float(y_after.sum().item())
        assert abs(c_b - c_a) / max(abs(c_b), 1.0) < 5e-3, f"Count fold drift: {c_b:.2f} vs {c_a:.2f}"

    q_wrapper.verify_all_hard()
    return q_wrapper


def main() -> None:
    parser = argparse.ArgumentParser(description="PD-Measure: BRECQ+QDrop vs PD-Quant vs PD-Measure")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calib-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--fullres-samples", type=int, default=48)
    parser.add_argument("--calib-bs", type=int, default=8)
    parser.add_argument("--calib-crop", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--dense-thresh", type=float, default=500.0)
    parser.add_argument("--bits-list", type=str, default="W8A8,W4A8,W4A4")
    parser.add_argument("--iters", type=int, default=250)
    parser.add_argument("--lambda-pd", type=float, default=0.5)
    parser.add_argument("--lambda-cnt", type=float, default=0.15)
    parser.add_argument("--lambda-sp", type=float, default=4.0)
    parser.add_argument("--qdrop-prob", type=float, default=0.5)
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
    print(f"Calib: {len(calib_list)} stratified {args.calib_crop}x{args.calib_crop} crops + {len(fullres_idx)} full-res", flush=True)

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
        t_init = time.time() - t0
        if b_tag == [s.strip().upper() for s in args.bits_list.split(",") if s.strip()][0]:
            print(f"[Info] Discovered {len(block_names)} blocks (from {len(ordered_convs)} Conv2d).", flush=True)

        base_q.set_soft_round(False)
        base_q.verify_all_hard()
        res_rtn = evaluate_dataset_ptq(base_q, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_RTN"] = res_rtn
        _print_row(f"{b_tag} | RTN (first/last 8b)", res_rtn, t_init)

        m_pd_measure = None
        t_pd_measure = 0.0
        for mode_key, label in [
            ("local_mse", f"{b_tag} | BRECQ+QDrop (Block-MSE)"),
            ("pd_mse", f"{b_tag} | PD-Quant (CVPR23 Pixel-MSE)"),
            ("pd_measure", f"{b_tag} | PD-Measure (Ours)"),
        ]:
            t0 = time.time()
            m_rec = run_blockwise_pd(
                fp32_folded, copy.deepcopy(base_q), block_names, calib_batches, device,
                mode=mode_key, lambda_pd=args.lambda_pd, lambda_cnt=args.lambda_cnt,
                lambda_sp=args.lambda_sp, qdrop_prob=args.qdrop_prob, iters_per_block=args.iters,
            )
            dt = time.time() - t0
            res = evaluate_dataset_ptq(m_rec, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
            all_results[f"{b_tag}_{mode_key}"] = res
            _print_row(label, res, dt)
            if mode_key == "pd_measure":
                m_pd_measure = m_rec
                t_pd_measure = dt

        assert m_pd_measure is not None
        t0 = time.time()
        m_aff = run_fullres_aff8p_l2(
            fp32_folded, m_pd_measure, last_conv_name, calib_ds, fullres_idx, device
        )
        t_aff = time.time() - t0
        res_aff = evaluate_dataset_ptq(m_aff, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
        all_results[f"{b_tag}_pd_measure_FullResAff8pL2"] = res_aff
        _print_row(f"{b_tag} | PD-Measure + FullRes-Aff8p-L2", res_aff, t_pd_measure + t_aff)

    print("=" * len(header))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
