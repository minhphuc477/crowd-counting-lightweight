#!/usr/bin/env python3
"""G3: Multi-bit breakdown (W8A8, W6A6, W4A8, W4A4, W3A8, W3A4) on JHU++ MV4-S (Std vs Q-Ready+)."""
from __future__ import annotations

import copy
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from probe_mpq_path import (  # noqa: E402
    disable_inplace_activations,
    select_stratified_indices,
)
from probe_quantization import evaluate_dataset_ptq, fold_conv_bn_in_place  # noqa: E402
from probe_incoherence_ptq import apply_relu_smoothquant_cle, _center_crop  # noqa: E402
from run_milestone_b_diagnosis import apply_rtn_inplace, xray_outliers  # noqa: E402


def run_model_sweep(name: str, cfg_path: str, ckpt_path: str, test_ds, calib_batches, dev, do_cle: bool = True, bits_list=None) -> dict:
    fp32_raw, _, _, _ = load_model_from_ckpt(Path(ckpt_path), dev, use_ema=True, config_path=cfg_path)
    fp32_raw.eval()
    fp32_folded = copy.deepcopy(fp32_raw).eval()
    disable_inplace_activations(fp32_folded)
    fold_conv_bn_in_place(fp32_folded)
    xray = xray_outliers(fp32_folded, calib_batches, dev)
    fp32_res, fp32_preds = evaluate_dataset_ptq(fp32_folded, test_ds, len(test_ds), dev, return_preds=True)

    fp32_cle = copy.deepcopy(fp32_folded).eval()
    if do_cle:
        apply_relu_smoothquant_cle(fp32_cle, calib_batches, dev, smooth_alpha=0.5)

    out = {
        "crest_max": xray["top3_weight"][0]["crest_max"],
        "act_max_med": xray["top3_act"][0]["max_med"],
        "FP32": fp32_res,
        "RTN": {},
        "CLE_RTN": {},
    }
    if bits_list is None:
        bits_list = [("W8A8", 8, 8), ("W6A6", 6, 6), ("W4A8", 4, 8), ("W4A4", 4, 4), ("W3A8", 3, 8), ("W3A4", 3, 4)]
    modes = [("RTN", fp32_folded), ("CLE_RTN", fp32_cle)] if do_cle else [("RTN", fp32_folded)]
    for tag, wb, ab in bits_list:
        for mode, base_m in modes:
            mq = copy.deepcopy(base_m).to(dev).eval()
            disable_inplace_activations(mq)
            hooks = apply_rtn_inplace(mq, w_bits=wb, a_bits=ab, keep_first_last_8bit=True)
            res = evaluate_dataset_ptq(mq, test_ds, len(test_ds), dev, fp32_preds=fp32_preds)
            for h in hooks:
                h.remove()
            out[mode][tag] = res
            print(f"[{name} | {mode:7s} | {tag}] MAE={res['MAE']:7.2f} RMSE={res['RMSE']:7.2f} MRR={res['MRR']:.4f} ZPR={res['ZPR_pct']:5.1f}%", flush=True)
            del mq; gc.collect(); torch.cuda.empty_cache()
    return out


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_jhu = "configs/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42.yaml"
    fp32_tmp, _, cfg, _ = load_model_from_ckpt(
        Path("runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt"),
        dev, use_ema=True, config_path=cfg_jhu
    )
    mc = fp32_tmp.cfg
    stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
    d_cfg = cfg.get("data", {})
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))
    del fp32_tmp; gc.collect(); torch.cuda.empty_cache()

    calib_ds = CrowdManifestDataset(Path("data/jhu_train.jsonl"), train=False, output_stride=stride, data_root=d_cfg.get("data_root"), max_size=2048, norm_mode=norm_mode)
    rng = np.random.RandomState(42)
    idx = select_stratified_indices(calib_ds, 64, rng)
    calib_list = [_center_crop(calib_ds[i]["image"], 512).unsqueeze(0) for i in idx]
    calib_batches = [torch.cat(calib_list[i:i+8], dim=0) for i in range(0, len(calib_list), 8)]

    test_ds = CrowdManifestDataset(Path("data/jhu_test.jsonl"), train=False, output_stride=stride, data_root=d_cfg.get("data_root"), max_size=2048, norm_mode=norm_mode)
    out = {
        "mv4_jhu_std": run_model_sweep("MV4-JHU-Std", cfg_jhu, "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt", test_ds, calib_batches, dev),
        "mv4_jhu_qready": run_model_sweep("MV4-JHU-QReady+", cfg_jhu, "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt", test_ds, calib_batches, dev),
    }

    # Also verify MV4-S QNRF Std and ResNet18-C16 JHU Std for 100% JSON-grounded Table II
    cfg_qnrf = "configs/benchmarks/dsimr_matrix/m1_datasets/m1_qnrf_hdc_std_s42.yaml"
    q_cal = CrowdManifestDataset(Path("data/qnrf_train.jsonl"), train=False, output_stride=2, data_root="data", max_size=2048, norm_mode="imagenet")
    q_idx = select_stratified_indices(q_cal, 64, np.random.RandomState(42))
    q_list = [_center_crop(q_cal[i]["image"], 512).unsqueeze(0) for i in q_idx]
    q_batches = [torch.cat(q_list[i:i+8], dim=0) for i in range(0, len(q_list), 8)]
    q_test = CrowdManifestDataset(Path("data/qnrf_test.jsonl"), train=False, output_stride=2, data_root="data", max_size=2048, norm_mode="imagenet")
    out["mv4_qnrf_std"] = run_model_sweep(
        "MV4-QNRF-Std", cfg_qnrf,
        "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_qnrf_hdc_std_s42/best_val_mae.pt",
        q_test, q_batches, dev, do_cle=False, bits_list=[("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)],
    )

    r18_cfg = "runs_qready_v3/jhu_resnet18_v3/resolved_config.yaml"
    r18_std_candidates = [
        "runs_fixed/diagnostics/jhu_resnet18_std/best_val_mae.pt",
        "runs_qready_v3/jhu_resnet18_std/best_val_mae.pt",
        "runs_fixed/benchmarks/jhu_resnet18_std/best_val_mae.pt",
    ]
    r18_ckpt = next((p for p in r18_std_candidates if Path(p).exists()), None)
    if r18_ckpt is not None:
        out["resnet18_jhu_std"] = run_model_sweep(
            "ResNet18-JHU-Std", r18_cfg, r18_ckpt,
            test_ds, calib_batches, dev, do_cle=False, bits_list=[("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)],
        )
    else:
        print("WARN: ResNet18-C16 Std checkpoint not found in default paths.", flush=True)

    out_p = REPO_ROOT / "artifacts/milestone_e_tcsvt/g3_jhu_multibit_sweep.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
