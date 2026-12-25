#!/usr/bin/env python3
"""2-minute Internal Quantization Anatomy Probe (0 training / 0 reconstruction):
  Table 1: Per-Conv Activation Channel Outlier Ratio (max_c / median_c of channel absmax)
  Table 2: Per-Conv Weight Outlier Ratio after Conv+BN Folding (crest = max/rms, inter-channel)
  Table 3: Per-Block Leave-One-In Sensitivity at W4A8 and W4A4 (sorted by dMAE)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset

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
    fold_conv_bn_in_place,
)
from probe_mpq_path import (  # noqa: E402
    build_quant_model_first_last,
    disable_inplace_activations,
    discover_reconstruction_blocks,
    select_stratified_indices,
)


def conv_kind(conv: nn.Conv2d) -> str:
    kh, kw = conv.kernel_size
    if conv.groups == conv.in_channels and conv.in_channels > 1:
        return f"DW{kh}x{kw}"
    if kh == 1 and kw == 1:
        return "PW1x1"
    return f"C{kh}x{kw}"


@torch.no_grad()
def profile_activation_and_weight_outliers(
    fp32_folded: nn.Module,
    calib_batches: List[torch.Tensor],
    device: torch.device,
) -> Tuple[List[Dict], List[Dict]]:
    """Measure Activation Channel Outlier Ratio and Weight Crest Factor across all Conv2d layers."""
    act_ch_max: Dict[str, torch.Tensor] = {}
    act_ch_min: Dict[str, torch.Tensor] = {}
    conv_meta: Dict[str, Tuple[str, Tuple[int, ...]]] = {}
    hooks = []

    for name, mod in fp32_folded.named_modules():
        if isinstance(mod, nn.Conv2d):
            conv_meta[name] = (conv_kind(mod), tuple(mod.weight.shape))

            def _mk_hook(n: str):
                def _h(_m, inp):
                    x = inp[0].detach().float()  # (B, C, H, W)
                    c_absmax = x.abs().amax(dim=(0, 2, 3)).cpu()
                    c_min = x.amin(dim=(0, 2, 3)).cpu()
                    if n not in act_ch_max:
                        act_ch_max[n] = c_absmax
                        act_ch_min[n] = c_min
                    else:
                        act_ch_max[n] = torch.maximum(act_ch_max[n], c_absmax)
                        act_ch_min[n] = torch.minimum(act_ch_min[n], c_min)
                return _h

            hooks.append(mod.register_forward_pre_hook(_mk_hook(name)))

    for xb in calib_batches:
        _ = fp32_folded(xb.to(device))
    for h in hooks:
        h.remove()

    act_rows: List[Dict] = []
    for name, cmax in act_ch_max.items():
        med = float(cmax.median().item())
        mx = float(cmax.max().item())
        p95 = float(torch.quantile(cmax, 0.95).item()) if cmax.numel() > 1 else mx
        mn_val = float(act_ch_min[name].min().item())
        ratio = mx / max(med, 1e-8)
        kind, shape = conv_meta[name]
        act_rows.append(
            dict(
                name=name,
                kind=kind,
                c_in=shape[1],
                c_out=shape[0],
                max_over_med=ratio,
                ch_max=mx,
                ch_p95=p95,
                ch_med=med,
                min_val=mn_val,
            )
        )

    weight_rows: List[Dict] = []
    for name, mod in fp32_folded.named_modules():
        if isinstance(mod, nn.Conv2d):
            w = mod.weight.detach().float()
            w_flat = w.reshape(w.shape[0], -1)
            absmax = w_flat.abs().amax(dim=1)
            rms = w_flat.pow(2).mean(dim=1).sqrt().clamp(min=1e-8)
            crest = absmax / rms
            inter_ch_ratio = float(absmax.max().item() / max(float(absmax.median().item()), 1e-8))
            weight_rows.append(
                dict(
                    name=name,
                    kind=conv_kind(mod),
                    shape=tuple(w.shape),
                    crest_max=float(crest.max().item()),
                    crest_mean=float(crest.mean().item()),
                    inter_ch_ratio=inter_ch_ratio,
                    w_absmax=float(absmax.max().item()),
                )
            )

    act_rows.sort(key=lambda r: r["max_over_med"], reverse=True)
    weight_rows.sort(key=lambda r: r["crest_max"], reverse=True)
    return act_rows, weight_rows


@torch.no_grad()
def run_leave_one_in_sensitivity(
    fp32_folded: nn.Module,
    calib_batches: List[torch.Tensor],
    test_ds,
    n_eval: int,
    device: torch.device,
    dense_thresh: float,
) -> Tuple[Dict, List[Dict]]:
    """Keep full model FP32, quantize ONLY 1 block B to W4A8/W4A4 (RTN MSE scale) and measure dMAE."""
    fp32_res = evaluate_dataset_ptq(fp32_folded, test_ds, n_eval, device, dense_thresh=dense_thresh)
    total_params = sum(p.numel() for p in fp32_folded.parameters())

    q_w4a8, _ = build_quant_model_first_last(
        fp32_folded, calib_batches, w_bits=4, a_bits=8, out_bits=32, keep_first_last_8bit=False, device=device
    )
    q_w4a4, _ = build_quant_model_first_last(
        fp32_folded, calib_batches, w_bits=4, a_bits=4, out_bits=32, keep_first_last_8bit=False, device=device
    )
    q_w4a8.set_soft_round(False)
    q_w4a4.set_soft_round(False)

    block_names = discover_reconstruction_blocks(q_w4a8.model, calib_batches[0][:1].to(device))
    fp_mods = dict(fp32_folded.named_modules())
    q8_mods = dict(q_w4a8.model.named_modules())
    q4_mods = dict(q_w4a4.model.named_modules())

    rows: List[Dict] = []

    for b_name in block_names:
        fp_blk = fp_mods[b_name]
        blk_params = sum(p.numel() for p in fp_blk.parameters())
        n_convs = sum(1 for m in fp_blk.modules() if isinstance(m, nn.Conv2d))
        kinds = sorted({conv_kind(m) for m in fp_blk.modules() if isinstance(m, nn.Conv2d)})

        def _eval_single_block(q_blk_src: nn.Module) -> Dict:
            m_tmp = copy.deepcopy(fp32_folded).eval()
            parent_name, _, attr = b_name.rpartition(".")
            parent = dict(m_tmp.named_modules())[parent_name] if parent_name else m_tmp
            setattr(parent, attr, copy.deepcopy(q_blk_src))
            return evaluate_dataset_ptq(m_tmp, test_ds, n_eval, device, dense_thresh=dense_thresh)

        res_48 = _eval_single_block(q8_mods[b_name])
        res_44 = _eval_single_block(q4_mods[b_name])

        rows.append(
            dict(
                block=b_name,
                n_convs=n_convs,
                kinds=",".join(kinds),
                params=blk_params,
                param_pct=100.0 * blk_params / max(total_params, 1),
                dma_48=res_48["MAE"] - fp32_res["MAE"],
                dbias_48=res_48["Bias"] - fp32_res["Bias"],
                dma_44=res_44["MAE"] - fp32_res["MAE"],
                dbias_44=res_44["Bias"] - fp32_res["Bias"],
                s0_44=res_44["S0_MAE"],
            )
        )

    rows.sort(key=lambda r: r["dma_44"], reverse=True)
    return fp32_res, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Internal Quantization Anatomy Probe (2 min)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calib-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--calib-bs", type=int, default=8)
    parser.add_argument("--calib-crop", type=int, default=512)
    parser.add_argument("--eval-limit", type=int, default=200, help="Stratified test subset size (0 = all)")
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--dense-thresh", type=float, default=500.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    t_start = time.time()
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
    print(f"Conv+BN folded: {n_fused} pairs", flush=True)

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

    full_test_ds = CrowdManifestDataset(
        Path(args.test_manifest), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode,
    )
    if args.eval_limit and 0 < args.eval_limit < len(full_test_ds):
        test_idx = select_stratified_indices(full_test_ds, args.eval_limit, np.random.RandomState(args.seed))
        test_ds = Subset(full_test_ds, test_idx)
        n_eval = len(test_idx)
    else:
        test_ds = full_test_ds
        n_eval = len(full_test_ds)
    print(f"Using {n_eval} stratified test images for Leave-One-In sensitivity.\n", flush=True)

    act_rows, weight_rows = profile_activation_and_weight_outliers(fp32_folded, calib_batches, device)

    print("=== TABLE 1: TOP-12 ACTIVATION CHANNEL OUTLIER RATIOS (max_c / median_c) ===")
    print(f"{'Layer':<42} | {'Kind':<6} | {'Cin':>4} | {'Max/Med':>8} | {'ChMax':>7} | {'ChMed':>7} | {'MinVal':>7}")
    print("-" * 97)
    for r in act_rows[:12]:
        print(
            f"{r['name']:<42} | {r['kind']:<6} | {r['c_in']:4d} | {r['max_over_med']:7.2f}x | "
            f"{r['ch_max']:7.2f} | {r['ch_med']:7.2f} | {r['min_val']:7.2f}"
        )

    print("\n=== TABLE 2: TOP-12 WEIGHT OUTLIER LAYERS AFTER CONV+BN FOLDING (Crest = max/rms) ===")
    print(f"{'Layer':<42} | {'Kind':<6} | {'Shape':<18} | {'CrestMax':>8} | {'CrestAvg':>8} | {'InterCh':>7}")
    print("-" * 102)
    for r in weight_rows[:12]:
        print(
            f"{r['name']:<42} | {r['kind']:<6} | {str(r['shape']):<18} | {r['crest_max']:8.2f} | "
            f"{r['crest_mean']:8.2f} | {r['inter_ch_ratio']:6.1f}x"
        )

    fp32_res, sens_rows = run_leave_one_in_sensitivity(
        fp32_folded, calib_batches, test_ds, n_eval, device, args.dense_thresh
    )
    print(
        f"\n=== TABLE 3: PER-BLOCK LEAVE-ONE-IN SENSITIVITY (FP32 MAE={fp32_res['MAE']:.2f}, Bias={fp32_res['Bias']:+.2f}) ==="
    )
    print(
        f"{'Block':<38} | {'Kinds':<12} | {'%Param':>6} | {'dMAE(48)':>8} | {'dBias(48)':>9} | {'dMAE(44)':>8} | {'dBias(44)':>9}"
    )
    print("-" * 108)
    for r in sens_rows:
        print(
            f"{r['block']:<38} | {r['kinds']:<12} | {r['param_pct']:5.1f}% | "
            f"{r['dma_48']:+8.2f} | {r['dbias_48']:+9.2f} | {r['dma_44']:+8.2f} | {r['dbias_44']:+9.2f}"
        )

    top3_pct = sum(r["param_pct"] for r in sens_rows[:3])
    print(f"\nTop-3 most sensitive blocks account for {top3_pct:.1f}% of total parameters. Done in {time.time()-t_start:.1f}s.")

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(
                dict(fp32=fp32_res, act_outliers=act_rows, weight_outliers=weight_rows, block_sensitivity=sens_rows),
                f,
                indent=2,
            )
        print(f"Saved anatomy JSON to {args.output_json}")


if __name__ == "__main__":
    main()
