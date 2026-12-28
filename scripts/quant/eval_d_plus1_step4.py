#!/usr/bin/env python3
"""Evaluate Step 4 Fixed VGG19 LSQ-QAT (DM-Count & BL) -> artifacts/milestone_d_plus1/table_p3_vgg_lsq.json."""
from __future__ import annotations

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
from run_milestone_b_diagnosis import eval_ext, load_manifest  # noqa: E402


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data"
    test_items = load_manifest(data_root / "qnrf_test.jsonl")
    out = {}

    specs = [
        ("dmcount_direct", "dmcount", REPO_ROOT / "pretrained_external/DM-Count/dmcount_qnrf.pth", REPO_ROOT / "runs_d_plus1/lsq30_dmcount_direct/last.pt"),
        ("dmcount_qready", "dmcount", REPO_ROOT / "pretrained_external/DM-Count/dmcount_qnrf.pth", REPO_ROOT / "runs_d_plus1/lsq30_dmcount_qready/last.pt"),
        ("bl_direct", "bl", REPO_ROOT / "pretrained_external/Bayesian/bl_qnrf_official.pth", REPO_ROOT / "runs_d_plus1/lsq30_bl_direct/last.pt"),
        ("bl_qready", "bl", REPO_ROOT / "pretrained_external/Bayesian/bl_qnrf_official.pth", REPO_ROOT / "runs_d_plus1/lsq30_bl_qready/last.pt"),
    ]
    for key, arch, orig_c, lsq_c in specs:
        orig_m = build_and_load_strict(arch, orig_c, device)
        disable_inplace_activations(orig_m)
        fp32_res, fp32_p = eval_ext(orig_m, test_items, data_root, 512, 2048, device)
        dummy = [torch.zeros((1, 3, 512, 512), device=device)]
        q_m = wrap_model_for_fixed_lsq(orig_m, dummy, w_bits=4, a_bits=4).to(device)
        orig_m.cpu()
        del orig_m
        gc.collect()
        torch.cuda.empty_cache()

        raw = torch.load(lsq_c, map_location="cpu", weights_only=False)
        sd = raw["ema_model"] if isinstance(raw, dict) and "ema_model" in raw else raw
        q_m.load_state_dict(sd, strict=True)
        for mod in q_m.modules():
            if isinstance(mod, FixedLSQQuantConv2d):
                mod.verify_hard()
        q_res, _ = eval_ext(q_m, test_items, data_root, 512, 2048, device, fp32_preds=fp32_p)
        out[key] = {"FP32": fp32_res, "W4A4_LSQ30": q_res}
        print(
            f"[Table P3] {key:15s} | FP32={fp32_res['MAE']:6.2f} | W4A4={q_res['MAE']:6.2f} "
            f"(dMAE={q_res['dMAE']:+6.2f}, {q_res['dMAE_pct']:+5.1f}%) | MRR={q_res['MRR']:.4f} | ZPR={q_res['ZPR_pct']:4.1f}%",
            flush=True,
        )
        del q_m
        gc.collect()
        torch.cuda.empty_cache()

    out_p = REPO_ROOT / "artifacts/milestone_d_plus1/table_p3_vgg_lsq.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
