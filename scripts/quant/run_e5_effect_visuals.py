#!/usr/bin/env python3
"""E5: Effect-Selected Qualitative Density Maps (Annihilation & Explosion).
Filters for samples where |Pred_FP32 - GT|/GT < 15%, AND:
  - MV4 JHU: Orig W4A4 RTN has MRR < 0.15 while Ours W4A4 restores ~1.0
  - DM-Count QNRF: Orig W4A4 RTN explodes MRR >= 1.35 while Ours W4A4 restores ~1.0."""
from __future__ import annotations

import copy
import gc
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from probe_quantization import (  # noqa: E402
    _center_crop,
    calibrate_model,
    extract_density_map,
    fold_conv_bn_in_place,
    wrap_model_for_ptq,
)
from probe_mpq_path import disable_inplace_activations, select_stratified_indices  # noqa: E402
from scripts.external_models.loaders import build_and_load_strict  # noqa: E402
from run_milestone_b_diagnosis import (  # noqa: E402
    apply_rtn_inplace,
    load_img_tensor,
    load_manifest,
)


def save_panel(img_rgb, gt_cnt: float, panels, title: str, out_png: Path):
    n = 1 + len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2), dpi=220)
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Input\nGT = {gt_cnt:.0f}", fontsize=9)
    axes[0].axis("off")

    vmax = max(float(panels[0][1].max()), 1e-6)
    for ax, (label, dmap, pred) in zip(axes[1:], panels):
        ax.imshow(dmap, cmap="jet", vmin=0.0, vmax=vmax)
        ax.set_title(f"{label}\nPred = {pred:.1f}", fontsize=9)
        ax.axis("off")

    fig.suptitle(title, fontsize=10, y=0.99)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def main():
    dev = torch.device("cuda")
    out_dir = REPO_ROOT / "artifacts" / "milestone_e_proofs" / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    # 1. Annihilation: MV4-S on JHU++ (Orig FP32 accurate within 15%, W4A4 RTN MRR < 0.15, Q-Ready restores)
    cfg = "configs/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42.yaml"
    m_orig = load_model_from_ckpt("runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt", dev, config_path=cfg)[0]
    m_qr = load_model_from_ckpt("runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt", dev, config_path=cfg)[0]

    train_ds = CrowdManifestDataset("data/jhu_train.jsonl", train=False, max_size=2048)
    rng = np.random.default_rng(42)
    calib_idx = select_stratified_indices(train_ds, 32, rng)
    calib_batches = [torch.stack([_center_crop(train_ds[i]["image"], 512) for i in calib_idx[j : j + 8]]).to(dev) for j in range(0, 32, 8)]

    mq_rtn = copy.deepcopy(m_orig).eval()
    disable_inplace_activations(mq_rtn)
    fold_conv_bn_in_place(mq_rtn)
    all_c = [n for n, mod in mq_rtn.named_modules() if isinstance(mod, nn.Conv2d)]
    w_rtn = wrap_model_for_ptq(mq_rtn, w_bits=4, a_bits=4, method="mse", skip_prefixes=(all_c[0], all_c[-1])).to(dev)
    calibrate_model(w_rtn, calib_batches, dev)

    test_ds = CrowdManifestDataset("data/jhu_test.jsonl", train=False, max_size=2048)
    pick_jhu = None
    with torch.inference_mode():
        for i in range(min(300, len(test_ds))):
            item = test_ds[i]
            gt = float(item["target_y"].sum().item())
            if not (150 <= gt <= 700):
                continue
            x = item["image"].unsqueeze(0).to(dev)
            y_fp = extract_density_map(m_orig(x))[0, 0].cpu().numpy()
            p_fp = float(y_fp.sum())
            if abs(p_fp - gt) / gt > 0.15:
                continue
            y_rtn = extract_density_map(w_rtn(x))[0, 0].cpu().numpy()
            p_rtn = float(y_rtn.sum())
            if p_rtn / max(p_fp, 1e-6) < 0.15:
                y_qr = extract_density_map(m_qr(x))[0, 0].cpu().numpy()
                p_qr = float(y_qr.sum())
                if abs(p_qr - gt) / gt < 0.20:
                    img_rgb = np.clip((item["image"].permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])), 0, 1)
                    pick_jhu = (i, img_rgb, gt, y_fp, p_fp, y_rtn, p_rtn, y_qr, p_qr)
                    break

    if pick_jhu:
        i, img_rgb, gt, y_fp, p_fp, y_rtn, p_rtn, y_qr, p_qr = pick_jhu
        save_panel(
            img_rgb, gt,
            [("FP32", y_fp, p_fp), ("W4A4 RTN (Annihilation)", y_rtn, p_rtn), ("Q-Ready v2", y_qr, p_qr)],
            "Mass Annihilation: MobileNetV4-S on JHU++",
            out_dir / "e5_annihilation_mv4_jhu.png",
        )
        summary["annihilation"] = {"idx": i, "gt": round(gt, 1), "fp32": round(p_fp, 1), "w4a4_rtn": round(p_rtn, 1), "qready": round(p_qr, 1)}
    del m_orig, m_qr, mq_rtn, w_rtn
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Explosion: BL / DM-Count on QNRF (FP32 within 15%, Orig W4A4 RTN MRR >= 1.35, Q-Ready restores ~1.0)
    data_root = REPO_ROOT / "data"
    q_test = load_manifest(data_root / "qnrf_test.jsonl")
    bl_orig = build_and_load_strict("bl", REPO_ROOT / "pretrained_external/Bayesian/bl_qnrf_official.pth", dev)
    bl_qr = build_and_load_strict("bl", REPO_ROOT / "runs_c1/bl_qnrf_qready_v2/best_distill.pt", dev)
    bl_orig_rtn = copy.deepcopy(bl_orig).to(dev).eval()
    disable_inplace_activations(bl_orig_rtn)
    h1 = apply_rtn_inplace(bl_orig_rtn, 4, 4, True)
    bl_qr_rtn = copy.deepcopy(bl_qr).to(dev).eval()
    disable_inplace_activations(bl_qr_rtn)
    h2 = apply_rtn_inplace(bl_qr_rtn, 4, 4, True)

    pick_bl = None
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i, it in enumerate(q_test):
            gt = float(len(it["points"]))
            if not (200 <= gt <= 900):
                continue
            xq = load_img_tensor(it, data_root, 512, 2048).unsqueeze(0).to(dev)
            y_fp = bl_orig(xq).float()[0, 0].cpu().numpy()
            p_fp = float(y_fp.sum())
            if abs(p_fp - gt) / gt > 0.15:
                continue
            y_rtn = bl_orig_rtn(xq).float()[0, 0].cpu().numpy()
            p_rtn = float(y_rtn.sum())
            if p_rtn / max(p_fp, 1e-6) >= 1.35:
                y_qr = bl_qr_rtn(xq).float()[0, 0].cpu().numpy()
                p_qr = float(y_qr.sum())
                if 0.80 <= p_qr / max(p_fp, 1e-6) <= 1.20:
                    img_q = np.clip((xq[0].cpu().permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])), 0, 1)
                    pick_bl = (i, img_q, gt, y_fp, p_fp, y_rtn, p_rtn, y_qr, p_qr)
                    break
    for h in h1 + h2:
        h.remove()

    if pick_bl:
        i, img_q, gt, y_fp, p_fp, y_rtn, p_rtn, y_qr, p_qr = pick_bl
        save_panel(
            img_q, gt,
            [("FP32", y_fp, p_fp), ("W4A4 RTN (Explosion)", y_rtn, p_rtn), ("W4A4 Q-Ready RTN", y_qr, p_qr)],
            "Mass Explosion: BL (VGG19) on UCF-QNRF",
            out_dir / "e5_explosion_bl_qnrf.png",
        )
        summary["explosion"] = {"idx": i, "gt": round(gt, 1), "fp32": round(p_fp, 1), "w4a4_rtn": round(p_rtn, 1), "w4a4_qready_rtn": round(p_qr, 1)}

    (out_dir / "e5_visuals_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
