"""ZIP-style mechanism diagnostic for DSIMR gate sigma(z_s) and rate phi(z_lambda).

Computes cell-level (Stride-4) AUROC, Average Precision (AP), background leakage rate,
false suppression rate (sigma(z_s) < tau on foreground cells), mean foreground/background
gate activations, and optional 4-panel visualizations (Image, sigma(z_s), phi(z_lambda), y_sub).

Usage:
    python scripts/diagnose_dsimr_gate.py \
        --checkpoint runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_nwpu_hdc_dsimr_s42/best_val_mae.pt \
        --manifest data/nwpu_val.jsonl \
        --save-vis-dir runs_fixed/benchmarks/dsimr_matrix/diagnostics/nwpu_gate_vis --num-vis 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rmr_core.data import CrowdManifestDataset, collate_eval
from rmr_v3.eval import load_model_from_ckpt


def _binary_auroc_ap(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Exact AUROC and Average Precision without requiring sklearn."""
    labels = labels.astype(np.int64)
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1 - sorted_labels)
    tpr = tp / float(n_pos)
    fpr = fp / float(n_neg)
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    precision = tp / np.maximum(tp + fp, 1)
    ap = float((precision * sorted_labels).sum() / float(n_pos))
    return auroc, ap


def _colormap_rgb(arr: np.ndarray, mode: str) -> np.ndarray:
    """Dependency-free [0,1] -> uint8 RGB colormap for Pillow fallback."""
    x = np.clip(arr, 0.0, 1.0)
    if mode == "viridis":
        r = np.clip(0.267 + 0.005 * x + 1.7 * (x**2) - 0.98 * (x**3), 0, 1)
        g = np.clip(0.005 + 1.40 * x - 0.50 * (x**2), 0, 1)
        b = np.clip(0.329 + 0.85 * x - 1.55 * (x**2) + 0.50 * (x**3), 0, 1)
    else:  # magma/inferno-like heat
        r = np.clip(np.power(x, 0.5), 0, 1)
        g = np.clip(np.power(x, 1.5), 0, 1)
        b = np.clip(np.sin(x * np.pi) * 0.65 + (x**3) * 0.35, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _save_vis_panel(
    out_path: Path,
    img_t: torch.Tensor,
    gate_2d: np.ndarray,
    rate_2d: np.ndarray,
    dens_2d: np.ndarray,
    gt_cnt: float,
    pred_cnt: float,
) -> None:
    img = img_t.detach().cpu().numpy().transpose(1, 2, 0)
    img = (img - img.min()) / max(float(img.max() - img.min()), 1e-6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(np.clip(img, 0.0, 1.0))
        axes[0].set_title(f"Image (GT={gt_cnt:.0f}, Pred={pred_cnt:.1f})")
        im1 = axes[1].imshow(gate_2d, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[1].set_title(f"Gate sigma(z_s) [mean={gate_2d.mean():.3f}]")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        im2 = axes[2].imshow(rate_2d, cmap="magma")
        axes[2].set_title(f"Rate phi(z_lam) [max={rate_2d.max():.2f}]")
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        im3 = axes[3].imshow(dens_2d, cmap="inferno")
        axes[3].set_title(f"Density y_sub [sum={dens_2d.sum():.1f}]")
        fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        from PIL import Image

        h, w = img.shape[:2]
        p0 = Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8))
        p1 = Image.fromarray(_colormap_rgb(gate_2d, "viridis")).resize((w, h), Image.NEAREST)
        r_norm = rate_2d / max(float(rate_2d.max()), 1e-6)
        p2 = Image.fromarray(_colormap_rgb(r_norm, "heat")).resize((w, h), Image.NEAREST)
        d_norm = dens_2d / max(float(dens_2d.max()), 1e-6)
        p3 = Image.fromarray(_colormap_rgb(d_norm, "heat")).resize((w, h), Image.NEAREST)
        canvas = Image.new("RGB", (w * 4 + 12, h), (255, 255, 255))
        for i, panel in enumerate((p0, p1, p2, p3)):
            canvas.paste(panel, (i * (w + 4), 0))
        canvas.save(out_path)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="ZIP-style DSIMR gate mechanism diagnostic")
    ap.add_argument("--checkpoint", "--ckpt", required=True, help="Path to checkpoint (.pt)")
    ap.add_argument("--manifest", required=True, help="Path to evaluation manifest (.jsonl)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cell-stride", type=int, default=16, help="Evaluation cell stride in px (4 or 16; 16 matches ZIP)")
    ap.add_argument("--suppress-thresh", type=float, default=0.10, help="Threshold for false suppression rate")
    ap.add_argument("--max-samples", type=int, default=0, help="Limit samples (0 = all)")
    ap.add_argument("--output-json", default=None, help="Optional path to save summary JSON")
    ap.add_argument("--save-vis-dir", default=None, help="Optional dir to save 4-panel visualizations")
    ap.add_argument("--num-vis", type=int, default=6, help="Number of visualizations to save")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, uniform_rel, cfg, _ = load_model_from_ckpt(Path(args.checkpoint), device=device, use_ema=True)
    d_cfg = cfg.get("data", {})
    m_cfg = cfg.get("model", {})
    stride = 2 if (m_cfg.get("subpixel_stride2") or m_cfg.get("subpixel_dm")) else int(m_cfg.get("output_stride", 4))
    norm_mode = CrowdManifestDataset.resolve_norm(m_cfg.get("backbone_name"), d_cfg.get("norm_mode", "auto"))

    ds = CrowdManifestDataset(
        args.manifest,
        train=False,
        output_stride=stride,
        data_root=d_cfg.get("data_root", "data"),
        max_size=int(d_cfg.get("max_size", 2048)),
        norm_mode=norm_mode,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_eval)

    all_gate_scores: list[np.ndarray] = []
    all_fg_labels: list[np.ndarray] = []
    total_pred_mass = 0.0
    total_bg_leak_mass = 0.0
    fg_cells = 0
    fg_suppressed = 0
    fg_gate_sum = 0.0
    bg_cells = 0
    bg_gate_sum = 0.0
    zero_scene_errs: list[float] = []
    zero_scene_gates: list[float] = []
    vis_saved = 0
    vis_dir = Path(args.save_vis_dir) if args.save_vis_dir else None

    for idx, batch_list in enumerate(loader):
        if args.max_samples > 0 and idx >= args.max_samples:
            break
        sample = batch_list[0]
        image = sample["image"].unsqueeze(0).to(device)
        target = sample["target_y"].to(device)  # [1, H/2, W/2] or [H/2, W/2]
        if target.ndim == 2:
            target = target.unsqueeze(0)
        target_4d = target.unsqueeze(0)  # [1, 1, H/2, W/2]

        out = model(image, uniform_reliability=uniform_rel, solver_strength=0.0)
        y_sub = out["y"]  # [1, 1, H/2, W/2]

        # Pool Stride-2 density & GT to evaluation cell stride (default 16px, matching ZIP)
        pool_k = max(1, int(args.cell_stride) // stride)
        if pool_k > 1:
            y_cell = F.avg_pool2d(y_sub, kernel_size=pool_k, stride=pool_k) * float(pool_k * pool_k)
            gt_cell = F.avg_pool2d(target_4d, kernel_size=pool_k, stride=pool_k) * float(pool_k * pool_k)
        else:
            y_cell = y_sub
            gt_cell = target_4d

        gt_cnt = float(target_4d.sum().item())
        pred_cnt = float(y_sub.sum().item())

        fg_mask = gt_cell > 0.0
        bg_mask = ~fg_mask
        total_pred_mass += float(y_cell.sum().item())
        total_bg_leak_mass += float(y_cell[bg_mask].sum().item())

        z_s = getattr(model.fine_head, "_last_support_logit", None)
        has_gate = z_s is not None and getattr(model.fine_head, "dsimr_use_support_gate", True)
        if has_gate:
            gate = torch.sigmoid(z_s)
            if gate.shape[-2:] != gt_cell.shape[-2:]:
                gate = F.adaptive_max_pool2d(gate, output_size=gt_cell.shape[-2:])
            g_flat = gate.flatten().cpu().numpy().astype(np.float32)
            l_flat = fg_mask.flatten().cpu().numpy().astype(np.int8)
            all_gate_scores.append(g_flat)
            all_fg_labels.append(l_flat)

            n_fg = int(fg_mask.sum().item())
            n_bg = int(bg_mask.sum().item())
            fg_cells += n_fg
            bg_cells += n_bg
            if n_fg > 0:
                fg_g = gate[fg_mask]
                fg_gate_sum += float(fg_g.sum().item())
                fg_suppressed += int((fg_g < args.suppress_thresh).sum().item())
            if n_bg > 0:
                bg_gate_sum += float(gate[bg_mask].sum().item())

            if gt_cnt == 0.0:
                zero_scene_errs.append(abs(pred_cnt))
                zero_scene_gates.append(float(gate.mean().item()))

            if vis_dir is not None and vis_saved < args.num_vis:
                z_lam = out["z0"]
                rate = model.fine_head._activate_base(z_lam, scale_weights=None)
                sid = str(sample.get("id", idx)).replace("/", "_")
                _save_vis_panel(
                    vis_dir / f"{vis_saved:02d}_{sid}.png",
                    sample["image"],
                    gate[0, 0].cpu().numpy(),
                    rate[0, 0].cpu().numpy(),
                    y_sub[0, 0].cpu().numpy(),
                    gt_cnt,
                    pred_cnt,
                )
                vis_saved += 1
        elif gt_cnt == 0.0:
            zero_scene_errs.append(abs(pred_cnt))

    summary: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "head_type": str(m_cfg.get("head_type", "unknown")),
        "bg_leakage_rate": total_bg_leak_mass / max(total_pred_mass, 1e-8),
        "zero_scene_count": len(zero_scene_errs),
        "zero_scene_mae": float(np.mean(zero_scene_errs)) if zero_scene_errs else None,
    }
    if all_gate_scores:
        scores_all = np.concatenate(all_gate_scores)
        labels_all = np.concatenate(all_fg_labels)
        auroc, ap_val = _binary_auroc_ap(scores_all, labels_all)
        summary.update({
            "gate_auroc": auroc,
            "gate_ap": ap_val,
            "gate_mean_fg": fg_gate_sum / max(fg_cells, 1),
            "gate_mean_bg": bg_gate_sum / max(bg_cells, 1),
            "false_suppression_thresh": args.suppress_thresh,
            "false_suppression_rate": fg_suppressed / max(fg_cells, 1),
            "zero_scene_mean_gate": float(np.mean(zero_scene_gates)) if zero_scene_gates else None,
        })

    print(json.dumps(summary, indent=2))
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
