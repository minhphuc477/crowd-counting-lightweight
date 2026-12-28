#!/usr/bin/env python3
"""Evaluate DM-Count QNRF ablation & (tau, lambda) sweep checkpoints (RTN W4A8/W4A4)."""
from __future__ import annotations

import copy
import gc
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.external_models.loaders import build_and_load_strict  # noqa: E402
from probe_mpq_path import disable_inplace_activations  # noqa: E402
from run_milestone_b_diagnosis import (  # noqa: E402
    apply_rtn_inplace,
    eval_ext,
    load_manifest,
    make_calib_batches,
    xray_outliers,
)


def main() -> None:
    dev = torch.device("cuda")
    data_root = REPO_ROOT / "data"
    train_items = load_manifest(data_root / "qnrf_train.jsonl")
    test_items = load_manifest(data_root / "qnrf_test.jsonl")
    calib_batches = make_calib_batches(train_items, data_root, 512, 2048, n_samples=64, bs=8)

    specs = [
        ("orig", REPO_ROOT / "pretrained_external/DM-Count/dmcount_qnrf.pth"),
        ("distill_only", REPO_ROOT / "runs_d_plus1/abl_dmcount_distill_only/last.pt"),
        ("weight_only", REPO_ROOT / "runs_d_plus1/abl_dmcount_weight_only/last.pt"),
        ("act_only", REPO_ROOT / "runs_d_plus1/abl_dmcount_act_only/last.pt"),
        ("kure", REPO_ROOT / "runs_c1/dmcount_qnrf_kure/last.pt"),
        ("tweo", REPO_ROOT / "runs_d_plus1/abl_dmcount_tweo/last.pt"),
        ("qready_tau30_lam15", REPO_ROOT / "runs_c1/dmcount_qnrf_qready/last.pt"),
        ("sweep_tau20_lam15", REPO_ROOT / "runs_d_plus1/sweep_dmcount_tau20/last.pt"),
        ("sweep_tau45_lam15", REPO_ROOT / "runs_d_plus1/sweep_dmcount_tau45/last.pt"),
        ("sweep_tau30_lam05", REPO_ROOT / "runs_d_plus1/sweep_dmcount_lam05/last.pt"),
        ("sweep_tau30_lam40", REPO_ROOT / "runs_d_plus1/sweep_dmcount_lam40/last.pt"),
    ]

    results = {}
    print(f"{'Name':20s} | {'Crest':>6s} | {'Act':>6s} | {'FP32':>6s} | {'W4A8_RTN':>8s} | {'W4A4_RTN':>8s} | {'MRR':>6s} | {'ZPR%':>6s}", flush=True)
    print("-" * 86, flush=True)
    for name, ckpt in specs:
        if not ckpt.exists():
            print(f"[SKIP] {name}: missing {ckpt}", flush=True)
            continue
        t0 = time.time()
        fp32_m = build_and_load_strict("dmcount", ckpt, dev)
        disable_inplace_activations(fp32_m)
        xray = xray_outliers(fp32_m, calib_batches, dev)
        fp32_res, fp32_p = eval_ext(fp32_m, test_items, data_root, 512, 2048, dev)
        fp32_m.cpu()
        gc.collect()
        torch.cuda.empty_cache()

        entry = {
            "crest_max": xray["top3_weight"][0]["crest_max"],
            "act_max_med": xray["top3_act"][0]["max_med"],
            "FP32": fp32_res,
            "RTN": {},
        }
        for tag, wb, ab in [("W4A8", 4, 8), ("W4A4", 4, 4)]:
            mq = copy.deepcopy(fp32_m).to(dev).eval()
            disable_inplace_activations(mq)
            apply_rtn_inplace(mq, calib_batches, w_bits=wb, a_bits=ab, keep_first_last_8bit=True, device=dev)
            q_res, _ = eval_ext(mq, test_items, data_root, 512, 2048, dev, fp32_preds=fp32_p)
            entry["RTN"][tag] = q_res
            del mq
            gc.collect()
            torch.cuda.empty_cache()

        w4a4 = entry["RTN"]["W4A4"]
        print(
            f"{name:20s} | {entry['crest_max']:6.2f} | {entry['act_max_med']:5.2f}x | "
            f"{fp32_res['MAE']:6.2f} | {entry['RTN']['W4A8']['MAE']:8.2f} | "
            f"{w4a4['MAE']:8.2f} | {w4a4.get('MRR', 0.0):6.3f} | {w4a4.get('ZPR_pct', 0.0):5.1f}%  ({time.time()-t0:.0f}s)",
            flush=True,
        )
        results[name] = entry
        del fp32_m
        gc.collect()
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "artifacts" / "milestone_d_plus1" / "table_p1_dmcount_ablation_sweep.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
