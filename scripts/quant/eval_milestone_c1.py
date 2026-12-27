#!/usr/bin/env python3
"""Evaluate all 6 C1.1 converted checkpoints (Table C1) + C1.3 Protocol Ablations (Table C3)."""
from __future__ import annotations

import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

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


def apply_per_tensor_rtn(model: nn.Module, w_bits: int, a_bits: int, keep_first_last_8bit: bool = True) -> None:
    conv_names = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    first_n, last_n = conv_names[0], conv_names[-1]
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Conv2d):
            continue
        wb = 8 if (keep_first_last_8bit and name in (first_n, last_n)) else w_bits
        ab = 8 if (keep_first_last_8bit and name in (first_n, last_n)) else a_bits
        wqmax = (1 << (wb - 1)) - 1
        w = mod.weight.data.float()
        s = w.abs().amax().clamp(min=1e-8) / wqmax  # PER-TENSOR scalar scale
        mod.weight.data = (w / s).round().clamp(-wqmax - 1, wqmax) * s
        if ab < 8:
            aqmax_u = (1 << ab) - 1
            aqmax_s = (1 << (ab - 1)) - 1
            def _mk(qu: int, qs: int):
                def _hk(_m, inp):
                    x = inp[0].float()
                    if x.min() >= 0:
                        sa = x.amax().clamp(min=1e-8) / qu
                        return ((x / sa).round().clamp(0, qu) * sa).to(inp[0].dtype)
                    sa = x.abs().amax().clamp(min=1e-8) / qs
                    return ((x / sa).round().clamp(-qs - 1, qs) * sa).to(inp[0].dtype)
                return _hk
            mod.register_forward_pre_hook(_mk(aqmax_u, aqmax_s))


def eval_c1_external(device: torch.device, out_dir: Path) -> Dict:
    data_root = REPO_ROOT / "data"
    specs = [
        ("bl_qnrf_qready", "bl", REPO_ROOT / "runs_c1/bl_qnrf_qready/last.pt", data_root / "qnrf_train.jsonl", data_root / "qnrf_test.jsonl", 512, 2048),
        ("bl_qnrf_kure", "bl", REPO_ROOT / "runs_c1/bl_qnrf_kure/last.pt", data_root / "qnrf_train.jsonl", data_root / "qnrf_test.jsonl", 512, 2048),
        ("dmcount_qnrf_qready", "dmcount", REPO_ROOT / "runs_c1/dmcount_qnrf_qready/last.pt", data_root / "qnrf_train.jsonl", data_root / "qnrf_test.jsonl", 512, 2048),
        ("dmcount_qnrf_kure", "dmcount", REPO_ROOT / "runs_c1/dmcount_qnrf_kure/last.pt", data_root / "qnrf_train.jsonl", data_root / "qnrf_test.jsonl", 512, 2048),
        ("csrnet_sha_qready", "csrnet", REPO_ROOT / "runs_c1/csrnet_sha_qready/last.pt", data_root / "sha_a_train_all.jsonl", data_root / "sha_a_test.jsonl", None, None),
        ("csrnet_sha_kure", "csrnet", REPO_ROOT / "runs_c1/csrnet_sha_kure/last.pt", data_root / "sha_a_train_all.jsonl", data_root / "sha_a_test.jsonl", None, None),
    ]
    results = {}
    for key, arch, ckpt, train_m, test_m, min_s, max_s in specs:
        t0 = time.time()
        print(f"\n=== [C1.1 Eval] {key} ===", flush=True)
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

        results[key] = entry
        del fp32_m
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Done {key} ({time.time()-t0:.0f}s)", flush=True)

    (out_dir / "c1_external_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def eval_c1_3_ablations(device: torch.device, out_dir: Path) -> Dict:
    print("\n=== [C1.3] Protocol Ablations ===", flush=True)
    data_root = REPO_ROOT / "data"
    abl: Dict = {"per_tensor_vs_per_channel": {}, "calib_size_sweep_jhu_mv4": {}}

    # 1. Per-Tensor vs Per-Channel on JHU MV4 Std (200 stratified) & BL QNRF (334 full)
    cfg_p = REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/resolved_config.yaml"
    ckpt_p = REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt"
    m_jhu, _, cfg, _ = load_model_from_ckpt(ckpt_p, device, use_ema=True, config_path=str(cfg_p))
    disable_inplace_activations(m_jhu)
    fold_conv_bn_in_place(m_jhu)
    mc = m_jhu.cfg
    stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, cfg.get("data", {}).get("norm_mode", "auto"))
    jhu_test = CrowdManifestDataset(data_root / "jhu_test.jsonl", train=False, output_stride=stride, max_size=2048, norm_mode=norm_mode)
    jhu_train = CrowdManifestDataset(data_root / "jhu_train.jsonl", train=False, output_stride=stride, max_size=2048, norm_mode=norm_mode)

    fp32_jhu, fp32_jhu_p = evaluate_dataset_ptq(m_jhu, jhu_test, 200, device, return_preds=True)
    abl["per_tensor_vs_per_channel"]["jhu_mv4_FP32"] = fp32_jhu["MAE"]
    for gran in ("per_channel", "per_tensor"):
        for tag, wb, ab in [("W4A8", 4, 8), ("W4A4", 4, 4)]:
            mq = copy.deepcopy(m_jhu)
            if gran == "per_channel":
                apply_rtn_inplace(mq, wb, ab, keep_first_last_8bit=True)
            else:
                apply_per_tensor_rtn(mq, wb, ab, keep_first_last_8bit=True)
            r = evaluate_dataset_ptq(mq, jhu_test, 200, device, fp32_preds=fp32_jhu_p)
            abl["per_tensor_vs_per_channel"][f"jhu_mv4_{gran}_{tag}"] = {"MAE": round(r["MAE"], 2), "MRR": r["MRR"], "ZPR_pct": r["ZPR_pct"]}
            print(f"  JHU MV4 {gran:11s} {tag}: MAE={r['MAE']:7.2f} MRR={r['MRR']:.4f}", flush=True)
            del mq
            gc.collect()
            torch.cuda.empty_cache()

    # 2. Calibration Size Sweep (16, 32, 64, 128, 256) on JHU MV4 Std (W4A8 BRECQ)
    rng = np.random.RandomState(42)
    for n_cal in (16, 32, 64, 128, 256):
        c_idx = select_stratified_indices(jhu_train, n_cal, rng)
        c_list = [_center_crop(jhu_train[i]["image"], 512).unsqueeze(0) for i in c_idx]
        c_batches = [torch.cat(c_list[i : i + 8], dim=0) for i in range(0, len(c_list), 8)]
        q_mod, _ = build_quant_model_first_last(m_jhu, c_batches, 4, 8, 8, True, device)
        blocks = discover_reconstruction_blocks(q_mod.model, c_batches[0][:1].to(device))
        q_rec = run_blockwise_reconstruction(m_jhu, q_mod, blocks, c_batches, device, qdrop_prob=0.5, iters_per_block=200)
        r = evaluate_dataset_ptq(q_rec, jhu_test, 200, device, fp32_preds=fp32_jhu_p)
        abl["calib_size_sweep_jhu_mv4"][str(n_cal)] = {"MAE": round(r["MAE"], 2), "MRR": r["MRR"], "ZPR_pct": r["ZPR_pct"]}
        print(f"  Calib n={n_cal:3d} W4A8 BRECQ: MAE={r['MAE']:7.2f} MRR={r['MRR']:.4f}", flush=True)
        del q_mod, q_rec
        gc.collect()
        torch.cuda.empty_cache()

    m_jhu.cpu()
    del m_jhu
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Per-Tensor vs Per-Channel on BL QNRF
    m_bl = build_and_load_strict("bl", REPO_ROOT / "pretrained_external/Bayesian/bl_qnrf_official.pth", device)
    disable_inplace_activations(m_bl)
    qnrf_test = load_manifest(data_root / "qnrf_test.jsonl")
    fp32_bl, fp32_bl_p = eval_ext(m_bl, qnrf_test, data_root, 512, 2048, device)
    m_bl.cpu()
    abl["per_tensor_vs_per_channel"]["bl_qnrf_FP32"] = fp32_bl["MAE"]
    for gran in ("per_channel", "per_tensor"):
        for tag, wb, ab in [("W4A8", 4, 8), ("W4A4", 4, 4)]:
            mq = copy.deepcopy(m_bl)
            if gran == "per_channel":
                apply_rtn_inplace(mq, wb, ab, keep_first_last_8bit=True)
            else:
                apply_per_tensor_rtn(mq, wb, ab, keep_first_last_8bit=True)
            r, _ = eval_ext(mq, qnrf_test, data_root, 512, 2048, device, fp32_preds=fp32_bl_p)
            abl["per_tensor_vs_per_channel"][f"bl_qnrf_{gran}_{tag}"] = {"MAE": r["MAE"], "MRR": r["MRR"], "ZPR_pct": r["ZPR_pct"]}
            print(f"  BL QNRF {gran:11s} {tag}: MAE={r['MAE']:7.2f} MRR={r['MRR']:.4f}", flush=True)
            del mq
            gc.collect()
            torch.cuda.empty_cache()

    (out_dir / "c1_ablations.json").write_text(json.dumps(abl, indent=2), encoding="utf-8")
    return abl


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = REPO_ROOT / "artifacts" / "milestone_c1"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_c1_external(device, out_dir)
    eval_c1_3_ablations(device, out_dir)
    print("Milestone C1 evaluation & ablations complete!")


if __name__ == "__main__":
    main()
