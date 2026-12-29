#!/usr/bin/env python3
"""Milestone D+2: Export qualitative density map comparisons (Annihilation & Explosion)
and Before/After (Orig vs Q-Ready) weight-crest & activation-magnitude histograms."""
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
from PIL import Image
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
    make_calib_batches,
)


def collect_layer_distributions(model: nn.Module, calib_batches, device: torch.device, is_rmr: bool = False):
    m = copy.deepcopy(model).to(device).eval()
    disable_inplace_activations(m)
    if is_rmr:
        fold_conv_bn_in_place(m)

    best_w_name, best_w_crest, best_w_vals = "", 0.0, None
    for name, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.weight.shape[1] * mod.weight.shape[2] * mod.weight.shape[3] >= 4:
            wf = mod.weight.detach().float().reshape(mod.weight.shape[0], -1)
            crest = (wf.abs().amax(1) / (wf.pow(2).mean(1) + 1e-12).sqrt()).max().item()
            if crest > best_w_crest:
                best_w_crest = crest
                best_w_name = name
                best_w_vals = wf.cpu().numpy().ravel()

    act_vals = {}
    act_ratios = {}
    hooks = []
    for name, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels >= 16:
            def _mk(n):
                def _h(_mod, inp):
                    x = inp[0].detach().float()
                    cm = x.abs().amax(dim=(0, 2, 3))
                    ratio = float((cm.max() / cm.median().clamp(min=1e-6)).item())
                    if ratio > act_ratios.get(n, 0.0):
                        act_ratios[n] = ratio
                        act_vals[n] = cm.cpu().numpy()
                return _h
            hooks.append(mod.register_forward_pre_hook(_mk(name)))

    with torch.inference_mode():
        for xb in calib_batches[:4]:
            _ = m(xb.to(device))
    for h in hooks:
        h.remove()

    best_a_name = max(act_ratios, key=act_ratios.get)
    return {
        "w_layer": best_w_name,
        "w_crest": best_w_crest,
        "w_vals": best_w_vals,
        "a_layer": best_a_name,
        "a_ratio": act_ratios[best_a_name],
        "a_ch_max": act_vals[best_a_name],
    }


def save_hist_figure(orig_d, qr_d, title_prefix: str, out_png: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=200)
    axes[0].hist(np.abs(orig_d["w_vals"]), bins=60, alpha=0.6, density=True, label=f"Orig (Crest={orig_d['w_crest']:.2f})")
    axes[0].hist(np.abs(qr_d["w_vals"]), bins=60, alpha=0.6, density=True, label=f"Q-Ready (Crest={qr_d['w_crest']:.2f})")
    axes[0].set_yscale("log")
    axes[0].set_title(f"{title_prefix}: |Weight| ({orig_d['w_layer']})")
    axes[0].set_xlabel("|Weight|")
    axes[0].set_ylabel("Density (log)")
    axes[0].legend(fontsize=8)

    axes[1].hist(orig_d["a_ch_max"], bins=30, alpha=0.6, label=f"Orig (Max/Med={orig_d['a_ratio']:.2f}x)")
    axes[1].hist(qr_d["a_ch_max"], bins=30, alpha=0.6, label=f"Q-Ready (Max/Med={qr_d['a_ratio']:.2f}x)")
    axes[1].set_title(f"{title_prefix}: Channel Max |Act| ({orig_d['a_layer']})")
    axes[1].set_xlabel("Channel Max |Activation|")
    axes[1].set_ylabel("Channels")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def save_dmap_panel(img_rgb, gt_cnt: float, panels, title: str, out_png: Path):
    n = 1 + len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2), dpi=200)
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Input\nGT = {gt_cnt:.0f}", fontsize=9)
    axes[0].axis("off")

    vmax = max(float(p[1].max()) for p in panels[:1])
    vmax = max(vmax, 1e-6)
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
    out_dir = REPO_ROOT / "artifacts" / "milestone_d_plus2" / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    # 1. Annihilation Regime: MobileNetV4-S on JHU++
    cfg = "configs/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42.yaml"
    m_orig = load_model_from_ckpt("runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt", dev, config_path=cfg)[0]
    m_qr = load_model_from_ckpt("runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt", dev, config_path=cfg)[0]

    train_ds = CrowdManifestDataset("data/jhu_train.jsonl", train=False, max_size=2048)
    rng = np.random.default_rng(42)
    calib_idx = select_stratified_indices(train_ds, 32, rng)
    calib_imgs = [_center_crop(train_ds[i]["image"], 512) for i in calib_idx]
    calib_batches = [torch.stack(calib_imgs[i : i + 8]) for i in range(0, len(calib_imgs), 8)]

    d_orig = collect_layer_distributions(m_orig, calib_batches, dev, is_rmr=True)
    d_qr = collect_layer_distributions(m_qr, calib_batches, dev, is_rmr=True)
    save_hist_figure(d_orig, d_qr, "MV4-S (JHU++)", out_dir / "hist_mv4_jhu.png")
    summary["mv4_jhu_hist"] = {
        "orig_w_crest": round(d_orig["w_crest"], 2), "qr_w_crest": round(d_qr["w_crest"], 2),
        "orig_a_ratio": round(d_orig["a_ratio"], 2), "qr_a_ratio": round(d_qr["a_ratio"], 2),
    }

    # Pick a dense JHU test sample (GT ~ 300-800)
    test_ds = CrowdManifestDataset("data/jhu_test.jsonl", train=False, max_size=2048)
    pick_i = 0
    for i in range(len(test_ds)):
        gt_i = float(test_ds[i]["target_y"].sum().item())
        if 350 <= gt_i <= 650:
            pick_i = i
            break
    item = test_ds[pick_i]
    x = item["image"].unsqueeze(0).to(dev)
    gt_cnt = float(item["target_y"].sum().item())
    img_rgb = np.clip((item["image"].permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])), 0, 1)

    with torch.inference_mode():
        y_fp32 = extract_density_map(m_orig(x))[0, 0].cpu().numpy()
        mq_rtn = copy.deepcopy(m_orig).eval()
        disable_inplace_activations(mq_rtn)
        fold_conv_bn_in_place(mq_rtn)
        all_c = [n for n, mod in mq_rtn.named_modules() if isinstance(mod, nn.Conv2d)]
        w_rtn = wrap_model_for_ptq(mq_rtn, w_bits=4, a_bits=4, method="mse", skip_prefixes=(all_c[0], all_c[-1])).to(dev)
        calibrate_model(w_rtn, [b.to(dev) for b in calib_batches], dev)
        y_rtn = extract_density_map(w_rtn(x))[0, 0].cpu().numpy()

        y_qr_fp32 = extract_density_map(m_qr(x))[0, 0].cpu().numpy()

    save_dmap_panel(
        img_rgb, gt_cnt,
        [("FP32", y_fp32, float(y_fp32.sum())), ("W4A4 RTN (Collapse)", y_rtn, float(y_rtn.sum())), ("Q-Ready v2", y_qr_fp32, float(y_qr_fp32.sum()))],
        "Annihilation Regime: MobileNetV4-S on JHU++",
        out_dir / "dmap_annihilation_mv4_jhu.png",
    )
    summary["annihilation_sample"] = {"idx": pick_i, "gt": round(gt_cnt, 1), "fp32": round(float(y_fp32.sum()), 1), "w4a4_rtn": round(float(y_rtn.sum()), 1), "qready": round(float(y_qr_fp32.sum()), 1)}
    del m_orig, m_qr, mq_rtn, w_rtn
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Explosion Regime: DM-Count (VGG19) on QNRF
    data_root = REPO_ROOT / "data"
    q_train = load_manifest(data_root / "qnrf_train.jsonl")
    q_test = load_manifest(data_root / "qnrf_test.jsonl")
    q_calib = make_calib_batches(q_train, data_root, 512, 2048, n_samples=32, bs=8)

    dm_orig = build_and_load_strict("dmcount", REPO_ROOT / "pretrained_external/DM-Count/dmcount_qnrf.pth", dev)
    dm_qr = build_and_load_strict("dmcount", REPO_ROOT / "runs_c1/dmcount_qnrf_qready/last.pt", dev)
    dm_d_orig = collect_layer_distributions(dm_orig, q_calib, dev, is_rmr=False)
    dm_d_qr = collect_layer_distributions(dm_qr, q_calib, dev, is_rmr=False)
    save_hist_figure(dm_d_orig, dm_d_qr, "DM-Count (QNRF)", out_dir / "hist_dmcount_qnrf.png")
    summary["dmcount_qnrf_hist"] = {
        "orig_w_crest": round(dm_d_orig["w_crest"], 2), "qr_w_crest": round(dm_d_qr["w_crest"], 2),
        "orig_a_ratio": round(dm_d_orig["a_ratio"], 2), "qr_a_ratio": round(dm_d_qr["a_ratio"], 2),
    }

    pick_q = 0
    for i, it in enumerate(q_test):
        if 400 <= len(it["points"]) <= 800:
            pick_q = i
            break
    it_q = q_test[pick_q]
    xq = load_img_tensor(it_q, data_root, 512, 2048).unsqueeze(0).to(dev)
    gt_q = float(len(it_q["points"]))
    img_q = np.clip((xq[0].cpu().permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])), 0, 1)

    with torch.inference_mode():
        yq_fp32 = dm_orig(xq)[0, 0].cpu().numpy()
        dm_rtn = copy.deepcopy(dm_orig).to(dev).eval()
        disable_inplace_activations(dm_rtn)
        apply_rtn_inplace(dm_rtn, w_bits=4, a_bits=4, keep_first_last_8bit=True)
        yq_rtn = dm_rtn(xq)[0, 0].cpu().numpy()

        dm_qr_rtn = copy.deepcopy(dm_qr).to(dev).eval()
        disable_inplace_activations(dm_qr_rtn)
        apply_rtn_inplace(dm_qr_rtn, w_bits=4, a_bits=4, keep_first_last_8bit=True)
        yq_qr_rtn = dm_qr_rtn(xq)[0, 0].cpu().numpy()

    save_dmap_panel(
        img_q, gt_q,
        [("FP32", yq_fp32, float(yq_fp32.sum())), ("W4A4 RTN (Explosion)", yq_rtn, float(yq_rtn.sum())), ("W4A4 Q-Ready RTN", yq_qr_rtn, float(yq_qr_rtn.sum()))],
        "Explosion Regime: DM-Count (VGG19) on UCF-QNRF",
        out_dir / "dmap_explosion_dmcount_qnrf.png",
    )
    summary["explosion_sample"] = {"idx": pick_q, "gt": round(gt_q, 1), "fp32": round(float(yq_fp32.sum()), 1), "w4a4_rtn": round(float(yq_rtn.sum()), 1), "w4a4_qready_rtn": round(float(yq_qr_rtn.sum()), 1)}

    (out_dir / "visuals_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
