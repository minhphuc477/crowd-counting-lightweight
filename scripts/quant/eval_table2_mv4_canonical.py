#!/usr/bin/env python3
"""Canonical full-split W8A8/W4A8/W4A4 RTN sweep on MV4-S QNRF & JHU++ s42.
Uses ckpt['config'] (config_path=None) to preserve exact trained init_m0."""
from __future__ import annotations

import copy
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts/diagnostics"), str(REPO_ROOT / "scripts/quant")):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from probe_mpq_path import disable_inplace_activations, select_stratified_indices  # noqa: E402
from probe_quantization import _center_crop, evaluate_dataset_ptq, fold_conv_bn_in_place  # noqa: E402
from run_milestone_b_diagnosis import apply_rtn_inplace, xray_outliers  # noqa: E402


def eval_one(name: str, ckpt_p: str, calib_m: str, test_m: str, dev: torch.device) -> dict:
    fp32_raw, _, cfg, _ = load_model_from_ckpt(Path(ckpt_p), dev, use_ema=True, config_path=None)
    fp32_raw.eval()
    mc = fp32_raw.cfg
    stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
    d_cfg = cfg.get("data", {})
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))

    fp32_folded = copy.deepcopy(fp32_raw).eval()
    disable_inplace_activations(fp32_folded)
    fold_conv_bn_in_place(fp32_folded)

    calib_ds = CrowdManifestDataset(
        Path(calib_m), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root", "data"), max_size=int(d_cfg.get("max_size", 2048)), norm_mode=norm_mode,
    )
    idx = select_stratified_indices(calib_ds, 64, np.random.RandomState(42))
    cb = [_center_crop(calib_ds[i]["image"], 512).unsqueeze(0) for i in idx]
    calib_batches = [torch.cat(cb[i:i + 8], dim=0) for i in range(0, len(cb), 8)]
    xray = xray_outliers(fp32_folded, calib_batches, dev)

    test_ds = CrowdManifestDataset(
        Path(test_m), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root", "data"), max_size=int(d_cfg.get("max_size", 2048)), norm_mode=norm_mode,
    )
    fp32_res, fp32_preds = evaluate_dataset_ptq(fp32_folded, test_ds, len(test_ds), dev, return_preds=True)
    n_params_raw = sum(p.numel() for p in fp32_raw.parameters())
    n_params_folded = sum(p.numel() for p in fp32_folded.parameters())
    print(
        f"[{name}] params_raw={n_params_raw} params_folded={n_params_folded} "
        f"FP32={fp32_res['MAE']:.2f} Crest={xray['top3_weight'][0]['crest_max']:.2f} "
        f"Act={xray['top3_act'][0]['max_med']:.2f}",
        flush=True,
    )

    out = {
        "params_raw": n_params_raw,
        "params_folded": n_params_folded,
        "crest_max": xray["top3_weight"][0]["crest_max"],
        "act_max_med": xray["top3_act"][0]["max_med"],
        "FP32": fp32_res,
        "RTN": {},
    }
    for tag, wb, ab in [("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)]:
        mq = copy.deepcopy(fp32_folded).to(dev).eval()
        disable_inplace_activations(mq)
        hooks = apply_rtn_inplace(mq, w_bits=wb, a_bits=ab, keep_first_last_8bit=True)
        res = evaluate_dataset_ptq(mq, test_ds, len(test_ds), dev, fp32_preds=fp32_preds)
        for h in hooks:
            h.remove()
        out["RTN"][tag] = res
        print(f"  [{name} | {tag}] MAE={res['MAE']:.2f} MRR={res['MRR']:.4f} ZPR={res['ZPR_pct']:.1f}%", flush=True)
        del mq
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    res = {
        "mv4_qnrf_std": eval_one(
            "MV4-QNRF",
            "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_qnrf_hdc_std_s42/best_val_mae.pt",
            "data/qnrf_train.jsonl",
            "data/qnrf_test.jsonl",
            dev,
        ),
        "mv4_jhu_std": eval_one(
            "MV4-JHU",
            "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt",
            "data/jhu_train.jsonl",
            "data/jhu_test.jsonl",
            dev,
        ),
    }
    out_p = REPO_ROOT / "artifacts/milestone_e_tcsvt/table2_mv4_canonical_rtn.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
