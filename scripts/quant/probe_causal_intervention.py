#!/usr/bin/env python3
"""
Milestone C1.2: Causal Intervention Proof via FP32-Invariant Outlier Re-Injection.
Across a ReLU boundary (ConvA -> ReLU -> ConvB) AFTER Conv+BN folding:
  ConvA.weight[c] *= alpha, ConvA.bias[c] *= alpha
  ConvB.weight[:, c] /= alpha   (or ConvB.weight[c] /= alpha if ConvB is DWConv)
Guarantees IDENTICAL FP32 output (assert |dMAE_FP32| < 0.15) while injecting a controlled
alpha-x activation/weight outlier -> proves 4-bit collapse is CAUSAL, not correlational!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from probe_mpq_path import (  # noqa: E402
    build_quant_model_first_last,
    disable_inplace_activations,
    fold_conv_bn_in_place,
    select_stratified_indices,
)
from probe_quantization import _center_crop, evaluate_dataset_ptq  # noqa: E402
from run_milestone_b_diagnosis import eval_ext, load_manifest, make_calib_batches  # noqa: E402


@torch.no_grad()
def inject_fp32_invariant_outlier(
    model_folded: nn.Module,
    conv_a_name: str,
    conv_b_name: str,
    alpha: float,
    channel_idx: int = 0,
) -> nn.Module:
    m = copy.deepcopy(model_folded).eval()
    if abs(alpha - 1.0) < 1e-6:
        return m

    mods = dict(m.named_modules())
    conv_a: nn.Conv2d = mods[conv_a_name]
    conv_b: nn.Conv2d = mods[conv_b_name]
    assert isinstance(conv_a, nn.Conv2d) and isinstance(conv_b, nn.Conv2d)
    assert conv_a.out_channels == conv_b.in_channels

    conv_a.weight.data[channel_idx].mul_(alpha)
    if conv_a.bias is not None:
        conv_a.bias.data[channel_idx].mul_(alpha)

    if conv_b.groups == conv_b.in_channels:
        conv_b.weight.data[channel_idx].div_(alpha)
    elif conv_b.groups == 1:
        conv_b.weight.data[:, channel_idx].div_(alpha)
    else:
        raise ValueError(f"Unsupported groups={conv_b.groups} on {conv_b_name}")
    return m


@torch.inference_mode()
def measure_conv_act_ratio(model: nn.Module, conv_name: str, calib_batches: List[torch.Tensor], device: torch.device) -> float:
    model.to(device).eval()
    c_max: Optional[torch.Tensor] = None
    mod = dict(model.named_modules())[conv_name]

    def _h(_m, inp):
        nonlocal c_max
        cur = inp[0].detach().float().abs().amax(dim=(0, 2, 3)).cpu()
        c_max = cur if c_max is None else torch.maximum(c_max, cur)

    h = mod.register_forward_pre_hook(_h)
    for xb in calib_batches[:4]:
        _ = model(xb.to(device))
    h.remove()
    assert c_max is not None
    return float((c_max.max() / c_max.median().clamp(min=1e-8)).item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal Proof: FP32-Invariant Outlier Re-Injection")
    parser.add_argument("--arch", required=True, choices=["rmr", "bl", "dmcount", "csrnet"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--conv-a", required=True)
    parser.add_argument("--conv-b", required=True)
    parser.add_argument("--calib-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--alphas", type=str, default="1,3,5,10,15,25")
    parser.add_argument("--eval-limit", type=int, default=200)
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data_root = REPO_ROOT / "data"

    if args.arch == "rmr":
        base_model, _, cfg, _ = load_model_from_ckpt(Path(args.checkpoint), device, use_ema=True, config_path=args.config)
        mc = base_model.cfg
        stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
        d_cfg = cfg.get("data", {})
        norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))
        calib_ds = CrowdManifestDataset(Path(args.calib_manifest), train=False, output_stride=stride, data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode)
        rng = np.random.RandomState(42)
        c_idx = select_stratified_indices(calib_ds, 64, rng)
        c_list = [_center_crop(calib_ds[i]["image"], 512).unsqueeze(0) for i in c_idx]
        calib_batches = [torch.cat(c_list[i : i + 8], dim=0) for i in range(0, len(c_list), 8)]
        test_ds = CrowdManifestDataset(Path(args.test_manifest), train=False, output_stride=stride, data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode)
        n_eval = min(len(test_ds), args.eval_limit) if args.eval_limit > 0 else len(test_ds)
    else:
        from scripts.external_models.loaders import build_and_load_strict
        base_model = build_and_load_strict(args.arch, args.checkpoint, device)
        train_items = load_manifest(Path(args.calib_manifest))
        test_items_all = load_manifest(Path(args.test_manifest))
        min_s = 512 if "qnrf" in args.test_manifest.lower() else None
        max_s = 2048 if "qnrf" in args.test_manifest.lower() else None
        calib_batches = make_calib_batches(train_items, data_root, min_s, max_s, n_samples=64, bs=8)
        if 0 < args.eval_limit < len(test_items_all):
            counts = np.array([len(it["points"]) for it in test_items_all])
            order = np.argsort(counts)
            idx = order[np.linspace(0, len(order) - 1, args.eval_limit).astype(int)]
            test_items = [test_items_all[int(i)] for i in idx]
        else:
            test_items = test_items_all

    base_model.eval()
    disable_inplace_activations(base_model)
    fold_conv_bn_in_place(base_model)

    def _eval(mod: nn.Module, fp32_p: Optional[np.ndarray] = None):
        if args.arch == "rmr":
            return evaluate_dataset_ptq(mod, test_ds, n_eval, device, fp32_preds=fp32_p, return_preds=True)
        return eval_ext(mod, test_items, data_root, min_s, max_s, device, fp32_preds=fp32_p)

    with torch.no_grad():
        c_box = []
        hb = dict(base_model.named_modules())[args.conv_b].register_forward_pre_hook(
            lambda _m, inp: c_box.append(inp[0].detach().float().abs().amax(dim=(0, 2, 3)).cpu())
        )
        _ = base_model(calib_batches[0].to(device))
        hb.remove()
        ch_max = c_box[0]
        target_ch = int(torch.argsort(ch_max)[len(ch_max) // 2].item())
    print(f"Target ReLU pair: {args.conv_a} -> {args.conv_b} | channel={target_ch}", flush=True)

    fp32_base_res, fp32_base_preds = _eval(base_model)
    base_mae = fp32_base_res["MAE"]

    header = f"{'alpha':>6} | {'FP32 MAE':>8} | {'dFP32':>7} | {'ActMax/Med':>10} | {'W4A4 MAE':>8} | {'dMAE':>8} | {'dMAE%':>7} | {'MRR':>6} | {'ZPR%':>6}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header), flush=True)

    rows = []
    for alpha in [float(x) for x in args.alphas.split(",")]:
        m_inj = inject_fp32_invariant_outlier(base_model, args.conv_a, args.conv_b, alpha=alpha, channel_idx=target_ch).to(device)
        r_fp, _ = _eval(m_inj)
        dfp = r_fp["MAE"] - base_mae
        assert abs(dfp) < 0.15, f"Not FP32-invariant at alpha={alpha} (dFP32={dfp:+.3f})!"

        ratio_b = measure_conv_act_ratio(m_inj, args.conv_b, calib_batches, device)
        q_mod, _ = build_quant_model_first_last(m_inj, calib_batches, 4, 4, 8, True, device)
        q_mod.set_soft_round(False)
        q_mod.verify_all_hard()
        m_inj.cpu()
        torch.cuda.empty_cache()

        r_q, _ = _eval(q_mod, fp32_p=fp32_base_preds)
        dmae = r_q["MAE"] - base_mae
        dmae_pct = 100.0 * dmae / max(base_mae, 1e-6)
        print(
            f"{alpha:6.1f} | {r_fp['MAE']:8.2f} | {dfp:+7.3f} | {ratio_b:9.2f}x | "
            f"{r_q['MAE']:8.2f} | {dmae:+8.2f} | {dmae_pct:+6.1f}% | {r_q['MRR']:6.3f} | {r_q['ZPR_pct']:5.1f}%",
            flush=True,
        )
        rows.append(dict(alpha=alpha, fp32_mae=r_fp["MAE"], dfp32=round(dfp, 4), act_ratio=round(ratio_b, 2), w4a4=r_q))
        del m_inj, q_mod
        gc.collect()
        torch.cuda.empty_cache()

    print("=" * len(header))
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(dict(conv_a=args.conv_a, conv_b=args.conv_b, channel=target_ch, rows=rows), indent=2), encoding="utf-8")
    print(f"Saved causal proof JSON to {args.output_json}")


if __name__ == "__main__":
    main()
