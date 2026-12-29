#!/usr/bin/env python3
"""Re-render E5 Annihilation panel using true W4A4 Q-Ready LSQ-QAT model (strictly same-bit-width)."""
from __future__ import annotations

import copy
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
from train_lsq_qat import wrap_model_lsq  # noqa: E402


def main():
    dev = torch.device("cuda")
    cfg = "configs/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42.yaml"
    m_orig = load_model_from_ckpt("runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt", dev, config_path=cfg)[0]
    m_qr = load_model_from_ckpt("runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt", dev, config_path=cfg)[0]

    train_ds = CrowdManifestDataset("data/jhu_train.jsonl", train=False, max_size=2048)
    rng = np.random.default_rng(42)
    calib_idx = select_stratified_indices(train_ds, 32, rng)
    calib_batches = [torch.stack([_center_crop(train_ds[i]["image"], 512) for i in calib_idx[j : j + 8]]).to(dev) for j in range(0, 32, 8)]

    # Orig W4A4 RTN
    mq_rtn = copy.deepcopy(m_orig).eval()
    disable_inplace_activations(mq_rtn)
    fold_conv_bn_in_place(mq_rtn)
    all_c = [n for n, mod in mq_rtn.named_modules() if isinstance(mod, nn.Conv2d)]
    w_rtn = wrap_model_for_ptq(mq_rtn, w_bits=4, a_bits=4, method="mse", skip_prefixes=(all_c[0], all_c[-1])).to(dev)
    calibrate_model(w_rtn, calib_batches, dev)

    # Orig W4A4 LSQ-QAT (same protocol as Q-Ready W4A4 LSQ-QAT!)
    m_orig_lsq = copy.deepcopy(m_orig).eval()
    disable_inplace_activations(m_orig_lsq)
    fold_conv_bn_in_place(m_orig_lsq)
    wrap_model_lsq(m_orig_lsq, w_bits=4, a_bits=4, keep_first_last_8bit=True)
    sd_d = torch.load("artifacts/milestone_d_plus2/lsq50_jhu_direct_s123/best_val_mae.pt", map_location="cpu", weights_only=True)
    m_orig_lsq.load_state_dict(sd_d["model"] if isinstance(sd_d, dict) and "model" in sd_d else sd_d, strict=True)
    m_orig_lsq.to(dev).eval()

    # True W4A4 Q-Ready LSQ-QAT
    m_lsq = copy.deepcopy(m_qr).eval()
    disable_inplace_activations(m_lsq)
    fold_conv_bn_in_place(m_lsq)
    wrap_model_lsq(m_lsq, w_bits=4, a_bits=4, keep_first_last_8bit=True)
    sd = torch.load("artifacts/milestone_d_plus2/lsq50_jhu_qready_s123/best_val_mae.pt", map_location="cpu", weights_only=True)
    m_lsq.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd, strict=True)
    m_lsq.to(dev).eval()

    test_ds = CrowdManifestDataset("data/jhu_test.jsonl", train=False, max_size=2048)
    item = test_ds[3]
    gt = float(item["target_y"].sum().item())
    x = item["image"].unsqueeze(0).to(dev)
    img_rgb = np.clip((item["image"].permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])), 0, 1)

    with torch.inference_mode():
        y_fp = extract_density_map(m_orig(x))[0, 0].cpu().numpy()
        y_rtn = extract_density_map(w_rtn(x))[0, 0].cpu().numpy()
        y_orig_lsq = extract_density_map(m_orig_lsq(x))[0, 0].cpu().numpy()
        y_lsq = extract_density_map(m_lsq(x))[0, 0].cpu().numpy()

    out_dir = REPO_ROOT / "artifacts" / "milestone_e_proofs" / "visuals"
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.2), dpi=220)
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Input\nGT = {gt:.0f}", fontsize=9)
    axes[0].axis("off")
    vmax = max(float(y_fp.max()), 1e-6)
    for ax, (lbl, dm) in zip(axes[1:], [
        ("FP32", y_fp),
        ("Orig W4A4 RTN\n(Annihilation)", y_rtn),
        ("Orig W4A4 LSQ-QAT\n(Direct)", y_orig_lsq),
        ("Q-Ready W4A4 LSQ-QAT\n(Ours)", y_lsq),
    ]):
        ax.imshow(dm, cmap="jet", vmin=0.0, vmax=vmax)
        ax.set_title(f"{lbl}\nPred = {float(dm.sum()):.1f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Mass Annihilation & Same-Protocol W4A4 Recovery: MobileNetV4-S on JHU++", fontsize=10, y=0.99)
    plt.tight_layout()
    plt.savefig(out_dir / "e5_annihilation_mv4_jhu.png")
    plt.close(fig)

    sum_p = out_dir / "e5_visuals_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    summary["annihilation"] = {
        "idx": 3, "gt": round(gt, 1), "fp32": round(float(y_fp.sum()), 1),
        "orig_w4a4_rtn": round(float(y_rtn.sum()), 1),
        "orig_w4a4_lsq": round(float(y_orig_lsq.sum()), 1),
        "qready_w4a4_lsq": round(float(y_lsq.sum()), 1),
    }
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["annihilation"], indent=2))


if __name__ == "__main__":
    main()
