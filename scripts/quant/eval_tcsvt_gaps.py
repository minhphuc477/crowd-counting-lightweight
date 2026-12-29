#!/usr/bin/env python3
"""Evaluate G1 (exact TWEO CVPR'26 on CSRNet SHA & BL QNRF) and G2 (CSRNet SHA 30-ep LSQ-QAT)."""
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
from convert_qready_universal import FixedLSQQuantConv2d, wrap_model_for_fixed_lsq  # noqa: E402
from probe_mpq_path import disable_inplace_activations  # noqa: E402
from run_milestone_b_diagnosis import (  # noqa: E402
    apply_rtn_inplace,
    eval_ext,
    load_manifest,
    make_calib_batches,
    xray_outliers,
)


def eval_tweo(arch: str, ckpt: Path, train_jsonl: str, test_jsonl: str, min_sz, max_sz, dev) -> dict:
    data_root = REPO_ROOT / "data"
    train_items = load_manifest(data_root / train_jsonl)
    test_items = load_manifest(data_root / test_jsonl)
    calib_batches = make_calib_batches(train_items, data_root, min_sz, max_sz, n_samples=64, bs=8)

    fp32_m = build_and_load_strict(arch, ckpt, dev)
    disable_inplace_activations(fp32_m)
    xray = xray_outliers(fp32_m, calib_batches, dev)
    fp32_res, fp32_p = eval_ext(fp32_m, test_items, data_root, min_sz, max_sz, dev)
    fp32_m.cpu(); gc.collect(); torch.cuda.empty_cache()

    out = {
        "crest_max": xray["top3_weight"][0]["crest_max"],
        "act_max_med": xray["top3_act"][0]["max_med"],
        "FP32": fp32_res,
        "RTN": {},
    }
    for tag, wb, ab in [("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)]:
        mq = copy.deepcopy(fp32_m).to(dev).eval()
        disable_inplace_activations(mq)
        hooks = apply_rtn_inplace(mq, w_bits=wb, a_bits=ab, keep_first_last_8bit=True)
        q_res, _ = eval_ext(mq, test_items, data_root, min_sz, max_sz, dev, fp32_preds=fp32_p)
        for h in hooks:
            h.remove()
        out["RTN"][tag] = q_res
        del mq; gc.collect(); torch.cuda.empty_cache()
    return out


def eval_lsq(arch: str, orig_ckpt: Path, lsq_ckpt: Path, test_jsonl: str, min_sz, max_sz, dev) -> dict:
    data_root = REPO_ROOT / "data"
    test_items = load_manifest(data_root / test_jsonl)
    orig_m = build_and_load_strict(arch, orig_ckpt, dev)
    disable_inplace_activations(orig_m)
    fp32_res, fp32_p = eval_ext(orig_m, test_items, data_root, min_sz, max_sz, dev)
    dummy = [torch.zeros((1, 3, 512, 512), device=dev)]
    q_m = wrap_model_for_fixed_lsq(orig_m, dummy, w_bits=4, a_bits=4).to(dev)
    orig_m.cpu(); del orig_m; gc.collect(); torch.cuda.empty_cache()

    raw = torch.load(lsq_ckpt, map_location="cpu", weights_only=False)
    sd = raw["ema_model"] if isinstance(raw, dict) and "ema_model" in raw else raw
    q_m.load_state_dict(sd, strict=True)
    for mod in q_m.modules():
        if isinstance(mod, FixedLSQQuantConv2d):
            mod.verify_hard()
    q_res, _ = eval_ext(q_m, test_items, data_root, min_sz, max_sz, dev, fp32_preds=fp32_p)
    del q_m; gc.collect(); torch.cuda.empty_cache()
    return {"FP32": fp32_res, "W4A4_LSQ30": q_res}


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}

    print("=== G1: CSRNet SHA TWEO (CVPR'26) ===", flush=True)
    out["csrnet_sha_tweo_cvpr26"] = eval_tweo(
        "csrnet", REPO_ROOT / "runs_e_tcsvt/csrnet_sha_tweo_cvpr26/last.pt",
        "sha_a_train_all.jsonl", "sha_a_test.jsonl", None, None, dev
    )

    print("=== G1: BL QNRF TWEO (CVPR'26) ===", flush=True)
    out["bl_qnrf_tweo_cvpr26"] = eval_tweo(
        "bl", REPO_ROOT / "runs_e_tcsvt/bl_qnrf_tweo_cvpr26/last.pt",
        "qnrf_train.jsonl", "qnrf_test.jsonl", 512, 2048, dev
    )

    print("=== G2: CSRNet SHA LSQ30 (Direct & Q-Ready) ===", flush=True)
    out["csrnet_lsq30_direct"] = eval_lsq(
        "csrnet", REPO_ROOT / "pretrained_external/CSRNet/csrnet_sha_official.pth.tar",
        REPO_ROOT / "runs_e_tcsvt/lsq30_csrnet_direct/last.pt",
        "sha_a_test.jsonl", None, None, dev
    )
    out["csrnet_lsq30_qready"] = eval_lsq(
        "csrnet", REPO_ROOT / "runs_c1/csrnet_sha_qready_v2/last.pt",
        REPO_ROOT / "runs_e_tcsvt/lsq30_csrnet_qready/last.pt",
        "sha_a_test.jsonl", None, None, dev
    )

    out_p = REPO_ROOT / "artifacts/milestone_e_tcsvt/g1_g2_external_parity.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")
    for k, v in out.items():
        print(k, "->", json.dumps(v)[:240])


if __name__ == "__main__":
    main()
