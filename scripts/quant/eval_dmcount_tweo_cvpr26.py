#!/usr/bin/env python3
"""Evaluate exact TWEO (CVPR'26) on DM-Count QNRF (n=334)."""
from __future__ import annotations

import copy
import gc
import json
import sys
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


def main():
    dev = torch.device("cuda")
    data_root = REPO_ROOT / "data"
    train_items = load_manifest(data_root / "qnrf_train.jsonl")
    test_items = load_manifest(data_root / "qnrf_test.jsonl")
    calib_batches = make_calib_batches(train_items, data_root, 512, 2048, n_samples=64, bs=8)

    ckpt = REPO_ROOT / "runs_e2/dmcount_tweo_cvpr26/last.pt"
    fp32_m = build_and_load_strict("dmcount", ckpt, dev)
    disable_inplace_activations(fp32_m)
    xray = xray_outliers(fp32_m, calib_batches, dev)
    fp32_res, fp32_p = eval_ext(fp32_m, test_items, data_root, 512, 2048, dev)
    fp32_m.cpu(); gc.collect(); torch.cuda.empty_cache()

    out = {
        "crest_max": xray["top3_weight"][0]["crest_max"],
        "act_max_med": xray["top3_act"][0]["max_med"],
        "FP32": fp32_res,
        "RTN": {},
    }
    for tag, wb, ab in [("W4A8", 4, 8), ("W4A4", 4, 4)]:
        mq = copy.deepcopy(fp32_m).to(dev).eval()
        disable_inplace_activations(mq)
        hooks = apply_rtn_inplace(mq, w_bits=wb, a_bits=ab, keep_first_last_8bit=True)
        q_res, _ = eval_ext(mq, test_items, data_root, 512, 2048, dev, fp32_preds=fp32_p)
        for h in hooks:
            h.remove()
        out["RTN"][tag] = q_res
        del mq; gc.collect(); torch.cuda.empty_cache()

    out_p = REPO_ROOT / "artifacts" / "milestone_e_proofs" / "e2_dmcount_tweo_cvpr26.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
