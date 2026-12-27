#!/usr/bin/env python3
"""Evaluate Milestone C2.1 + C2.2 external checkpoints (Table C2-1) and Mixed-4.15b PTQ (Table C2-3)."""
from __future__ import annotations

import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.external_models.loaders import build_and_load_strict  # noqa: E402
from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from convert_qready_universal import LSQQuantConv2d, wrap_model_for_lsq_qat  # noqa: E402
from probe_mpq_path import (  # noqa: E402
    build_quant_model_first_last,
    disable_inplace_activations,
    discover_reconstruction_blocks,
    fold_conv_bn_in_place,
    run_blockwise_reconstruction,
    select_stratified_indices,
)
from probe_quantization import _center_crop, evaluate_dataset_ptq  # noqa: E402
from run_milestone_b_diagnosis import (  # noqa: E402
    apply_rtn_inplace,
    eval_ext,
    load_manifest,
    make_calib_batches,
    xray_outliers,
)


def eval_lsq_external(arch: str, orig_ckpt: Path, lsq_ckpt: Path, test_m: Path, min_s, max_s, device: torch.device) -> Dict:
    data_root = REPO_ROOT / "data"
    orig_m = build_and_load_strict(arch, orig_ckpt, device)
    disable_inplace_activations(orig_m)
    test_items = load_manifest(test_m)
    fp32_res, fp32_p = eval_ext(orig_m, test_items, data_root, min_s, max_s, device)

    dummy = torch.zeros((1, 3, 512, 512), device=device)
    q_m = wrap_model_for_lsq_qat(orig_m, dummy, w_bits=4, a_bits=4).to(device)
    orig_m.cpu()
    del orig_m
    gc.collect()
    torch.cuda.empty_cache()

    raw = torch.load(lsq_ckpt, map_location="cpu", weights_only=False)
    sd = raw["ema_model"] if isinstance(raw, dict) and "ema_model" in raw else raw
    q_m.load_state_dict(sd, strict=True)
    for mod in q_m.modules():
        if isinstance(mod, LSQQuantConv2d):
            mod.verify_hard()
    q_res, _ = eval_ext(q_m, test_items, data_root, min_s, max_s, device, fp32_preds=fp32_p)
    del q_m
    gc.collect()
    torch.cuda.empty_cache()
    return {"FP32": fp32_res, "W4A4_LSQ30": q_res}


def eval_mixed_415b(cfg_p: Path, ckpt_p: Path, train_m: Path, test_m: Path, device: torch.device) -> Dict:
    m, _, cfg, _ = load_model_from_ckpt(ckpt_p, device, use_ema=True, config_path=str(cfg_p))
    disable_inplace_activations(m)
    fold_conv_bn_in_place(m)
    mc = m.cfg
    stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, cfg.get("data", {}).get("norm_mode", "auto"))
    train_ds = CrowdManifestDataset(train_m, train=False, output_stride=stride, max_size=2048, norm_mode=norm_mode)
    test_ds = CrowdManifestDataset(test_m, train=False, output_stride=stride, max_size=2048, norm_mode=norm_mode)
    fp32_res, fp32_p = evaluate_dataset_ptq(m, test_ds, len(test_ds), device, return_preds=True)

    rng = np.random.RandomState(42)
    c_idx = select_stratified_indices(train_ds, 64, rng)
    c_list = [_center_crop(train_ds[i]["image"], 512).unsqueeze(0) for i in c_idx]
    c_batches = [torch.cat(c_list[i : i + 8], dim=0) for i in range(0, len(c_list), 8)]

    # Keep first/last + top-3 sensitive neck/head blocks at 8-bit (~3.4% params -> ~4.14-bit avg)
    extra_8bit = ("fine_head.body.2", "fusion.ref16", "fusion.ref8")
    total_params = sum(p.numel() for p in m.parameters())
    conv_names = [n for n, mod in m.named_modules() if isinstance(mod, nn.Conv2d)]
    first_n, last_n = conv_names[0], conv_names[-1]
    p_8bit = 0
    for n, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d):
            if n in (first_n, last_n) or any(n.startswith(pref) for pref in extra_8bit):
                p_8bit += mod.weight.numel()
    avg_bits = (p_8bit * 8.0 + (total_params - p_8bit) * 4.0) / max(total_params, 1)

    q_mod, _ = build_quant_model_first_last(m, c_batches, 4, 4, 8, True, device)
    # Upgrade extra_8bit layers to 8-bit
    for n, mod in q_mod.model.named_modules():
        if any(n.startswith(pref) for pref in extra_8bit) and hasattr(mod, "w_bits"):
            mod.w_bits = 8
            mod.a_bits = 8
    blocks = discover_reconstruction_blocks(q_mod.model, c_batches[0][:1].to(device))
    q_rec = run_blockwise_reconstruction(m, q_mod, blocks, c_batches, device, qdrop_prob=0.5, iters_per_block=250)
    r = evaluate_dataset_ptq(q_rec, test_ds, len(test_ds), device, fp32_preds=fp32_p)
    del m, q_mod, q_rec
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "FP32": round(fp32_res["MAE"], 2),
        "avg_bits": round(avg_bits, 2),
        "pct_8bit_params": round(100.0 * p_8bit / max(total_params, 1), 2),
        "MAE": round(r["MAE"], 2),
        "dMAE": round(r["MAE"] - fp32_res["MAE"], 2),
        "MRR": r["MRR"],
        "ZPR_pct": r["ZPR_pct"],
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data"
    out_dir = REPO_ROOT / "artifacts" / "milestone_c2"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Eval fixed bl_qnrf_qready_v2/best_distill.pt and csrnet_sha_qready_v2/last.pt
    c2_ptq = {}
    for key, arch, ckpt, train_m, test_m, min_s, max_s in [
        ("bl_qnrf_qready_v2_best", "bl", REPO_ROOT / "runs_c1/bl_qnrf_qready_v2/best_distill.pt", data_root / "qnrf_train.jsonl", data_root / "qnrf_test.jsonl", 512, 2048),
        ("csrnet_sha_qready_v2", "csrnet", REPO_ROOT / "runs_c1/csrnet_sha_qready_v2/last.pt", data_root / "sha_a_train_all.jsonl", data_root / "sha_a_test.jsonl", None, None),
    ]:
        print(f"\n=== [C2.1 PTQ] {key} ===", flush=True)
        fp32_m = build_and_load_strict(arch, ckpt, device)
        disable_inplace_activations(fp32_m)
        train_items = load_manifest(train_m)
        test_items = load_manifest(test_m)
        calib_batches = make_calib_batches(train_items, data_root, min_s, max_s, n_samples=64, bs=8)
        xray = xray_outliers(fp32_m, calib_batches, device)
        fp32_res, fp32_p = eval_ext(fp32_m, test_items, data_root, min_s, max_s, device)
        fp32_m.cpu()
        gc.collect()
        torch.cuda.empty_cache()

        entry = {"xray": xray, "FP32": fp32_res, "sweep": {}}
        print(f"  FP32={fp32_res['MAE']} | TopW={xray['top3_weight'][0]['crest_max']} | TopA={xray['top3_act'][0]['max_med']}x", flush=True)
        for tag, wb, ab in [("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)]:
            mq = copy.deepcopy(fp32_m)
            apply_rtn_inplace(mq, wb, ab, keep_first_last_8bit=True)
            r_rtn, _ = eval_ext(mq, test_items, data_root, min_s, max_s, device, fp32_preds=fp32_p)
            entry["sweep"][f"{tag}_RTN"] = r_rtn
            print(f"  {tag} RTN  : MAE={r_rtn['MAE']:7.2f} | MRR={r_rtn['MRR']:.4f}", flush=True)
            del mq
            gc.collect()
            torch.cuda.empty_cache()

            if tag in ("W4A8", "W4A4"):
                fp32_dev = copy.deepcopy(fp32_m).to(device).eval()
                q_mod, _ = build_quant_model_first_last(fp32_dev, calib_batches, wb, ab, 8, True, device)
                blocks = discover_reconstruction_blocks(q_mod.model, calib_batches[0][:1].to(device))
                q_rec = run_blockwise_reconstruction(fp32_dev, q_mod, blocks, calib_batches, device, qdrop_prob=0.5, iters_per_block=200)
                fp32_dev.cpu()
                del fp32_dev
                gc.collect()
                torch.cuda.empty_cache()
                r_bq, _ = eval_ext(q_rec, test_items, data_root, min_s, max_s, device, fp32_preds=fp32_p)
                entry["sweep"][f"{tag}_BRECQ"] = r_bq
                print(f"  {tag} BRECQ: MAE={r_bq['MAE']:7.2f} | MRR={r_bq['MRR']:.4f}", flush=True)
                del q_mod, q_rec
                gc.collect()
                torch.cuda.empty_cache()
        c2_ptq[key] = entry
        del fp32_m
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Eval 4 Label-Free 30-ep LSQ-QAT external checkpoints
    c2_lsq = {}
    for key, arch, orig_c, lsq_c, test_m, min_s, max_s in [
        ("dmcount_direct", "dmcount", REPO_ROOT / "pretrained_external/DM-Count/dmcount_qnrf.pth", REPO_ROOT / "runs_c1/lsq30_dmcount_direct/last.pt", data_root / "qnrf_test.jsonl", 512, 2048),
        ("dmcount_qready", "dmcount", REPO_ROOT / "pretrained_external/DM-Count/dmcount_qnrf.pth", REPO_ROOT / "runs_c1/lsq30_dmcount_qready/last.pt", data_root / "qnrf_test.jsonl", 512, 2048),
        ("bl_direct", "bl", REPO_ROOT / "pretrained_external/Bayesian/bl_qnrf_official.pth", REPO_ROOT / "runs_c1/lsq30_bl_direct/last.pt", data_root / "qnrf_test.jsonl", 512, 2048),
        ("bl_qready", "bl", REPO_ROOT / "pretrained_external/Bayesian/bl_qnrf_official.pth", REPO_ROOT / "runs_c1/lsq30_bl_qready/last.pt", data_root / "qnrf_test.jsonl", 512, 2048),
    ]:
        print(f"\n=== [C2.2 LSQ-QAT Eval] {key} ===", flush=True)
        r = eval_lsq_external(arch, orig_c, lsq_c, test_m, min_s, max_s, device)
        c2_lsq[key] = r
        print(f"  {key}: W4A4 MAE={r['W4A4_LSQ30']['MAE']} (dMAE={r['W4A4_LSQ30']['dMAE']:+.2f}, MRR={r['W4A4_LSQ30']['MRR']})", flush=True)

    # 3. Eval Mixed-4.15b PTQ on JHU MV4 Q-Ready v2 & QNRF MV4 Q-Ready v2
    print("\n=== [C2.2 Mixed-4.15b PTQ] ===", flush=True)
    mixed = {
        "jhu_mv4_qready_v2": eval_mixed_415b(
            REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/resolved_config.yaml",
            REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt",
            data_root / "jhu_train.jsonl", data_root / "jhu_test.jsonl", device,
        ),
        "qnrf_mv4_qready_v2": eval_mixed_415b(
            REPO_ROOT / "runs_fixed/diagnostics/qready_v2/qnrf_mv4_s42/resolved_config.yaml",
            REPO_ROOT / "runs_fixed/diagnostics/qready_v2/qnrf_mv4_s42/best_val_mae.pt",
            data_root / "qnrf_train.jsonl", data_root / "qnrf_test.jsonl", device,
        ),
    }
    print("Mixed-4.15b:", json.dumps(mixed, indent=2), flush=True)

    (out_dir / "c2_external_and_mixed.json").write_text(
        json.dumps({"c2_ptq": c2_ptq, "c2_lsq": c2_lsq, "mixed_415b": mixed}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {out_dir / 'c2_external_and_mixed.json'}")


if __name__ == "__main__":
    main()
