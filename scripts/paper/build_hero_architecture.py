#!/usr/bin/env python3
"""Generate a publication-grade SVG + PDF Hero Architecture & Mechanism Figure
embedding real density-map data and a clean IEEE-palette vector architecture diagram."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.image as mpimg

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_FIG = REPO_ROOT / "paper" / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, text, fc, ec, tc="#1A202C", fs=8.0, bold_first=True, lw=1.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2, y + h * 0.66, lines[0], ha="center", va="center",
                fontsize=fs, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, "\n".join(lines[1:]), ha="center", va="center",
                fontsize=fs - 0.8, color=tc, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold_first else "normal", color=tc, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#4A5568", lw=1.3, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=2
    )
    ax.add_patch(arr)


def main():
    fig = plt.figure(figsize=(11.5, 4.9), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.14)

    # ------------------------------------------------------------------
    # Top Panel (a): Clean Vector Q-Ready Architecture & Conditioning Flow
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Background stage containers
    stage1 = FancyBboxPatch((0.01, 0.06), 0.72, 0.86, boxstyle="round,pad=0.01,rounding_size=0.02",
                            facecolor="#F7FAFC", edgecolor="#CBD5E0", linewidth=1.0, linestyle="--", zorder=1)
    stage2 = FancyBboxPatch((0.75, 0.06), 0.24, 0.86, boxstyle="round,pad=0.01,rounding_size=0.02",
                            facecolor="#F0FFF4", edgecolor="#9AE6B4", linewidth=1.0, linestyle="--", zorder=1)
    ax.add_patch(stage1)
    ax.add_patch(stage2)
    ax.text(0.37, 0.955, "(a) Q-Ready FP32 Conditioning Stage (Training / Calibration Only)", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="#2D3748")
    ax.text(0.87, 0.955, "(b) Zero-Overhead Deployment", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="#22543D")

    # Input
    draw_box(ax, 0.025, 0.36, 0.105, 0.28, "Unlabeled\nImage Crop\n$X \\in \\mathbb{R}^{3\\times H\\times W}$",
             fc="#FFFFFF", ec="#4A5568", fs=7.8)

    # Frozen Teacher & Trainable Student
    draw_box(ax, 0.175, 0.62, 0.165, 0.24, "Frozen FP32 Teacher\n$f_{\\theta_0}(X) \\rightarrow \\hat{Y}_0$\n(Original Weights)",
             fc="#EDF2F7", ec="#718096", fs=7.8)
    draw_box(ax, 0.175, 0.14, 0.165, 0.28, "Conditioned Student\n$f_{\\theta}(X) \\rightarrow \\hat{Y}$\n(BN-Folded $W_{\\mathrm{eff}}$)",
             fc="#EBF8FF", ec="#2B6CB0", fs=7.8)

    # Three Loss Modules
    draw_box(ax, 0.39, 0.64, 0.175, 0.22, "FP32 Measure Anchor\n$\\mathcal{L}_{\\mathrm{anchor}}(\\hat{Y}, \\hat{Y}_0)$\nAnscombe Count + $16{\\times}16$",
             fc="#FEFCBF", ec="#B7791F", fs=7.6)
    draw_box(ax, 0.39, 0.37, 0.175, 0.21, "Weight Crest Hinge\n$\\mathcal{L}_W$: $\\max_c \\frac{\\|W_c\\|_\\infty}{\\mathrm{RMS}(W_c)} \\leq \\tau_w$",
             fc="#FED7D7", ec="#C53030", fs=7.6)
    draw_box(ax, 0.39, 0.11, 0.175, 0.21, "Activation Hinge\n$\\mathcal{L}_A$: $\\frac{\\|A_c\\|_\\infty}{\\mathrm{med}_j \\|A_j\\|_\\infty} \\leq \\tau_a$",
             fc="#FEEBC8", ec="#C05621", fs=7.6)

    # Total Objective
    draw_box(ax, 0.605, 0.36, 0.11, 0.28, "Joint Loss\n$\\mathcal{L}_{\\mathrm{anchor}}$\n$+\\lambda_w\\mathcal{L}_W$\n$+\\lambda_a\\mathcal{L}_A$",
             fc="#FAF5FF", ec="#6B46C1", fs=7.6)

    # Deployment Stage
    draw_box(ax, 0.77, 0.56, 0.20, 0.28, "Single Q-Ready FP32\nCheckpoint\n(0 Extra Params/FLOPs)",
             fc="#C6F6D5", ec="#2F855A", fs=7.8)
    draw_box(ax, 0.77, 0.14, 0.20, 0.30, "4-Bit Edge Targets\nW4A8 NPU: 1.32 ms\nW4A4 Pack: 118.1 KB\n30-50 ep LSQ-QAT",
             fc="#FFFFFF", ec="#2F855A", fs=7.6)

    # Arrows
    draw_arrow(ax, 0.130, 0.54, 0.175, 0.72)
    draw_arrow(ax, 0.130, 0.46, 0.175, 0.28)
    draw_arrow(ax, 0.340, 0.74, 0.390, 0.74)
    draw_arrow(ax, 0.340, 0.36, 0.390, 0.69, color="#2B6CB0", rad=-0.12)
    draw_arrow(ax, 0.340, 0.28, 0.390, 0.47, color="#C53030")
    draw_arrow(ax, 0.340, 0.22, 0.390, 0.22, color="#C05621")
    draw_arrow(ax, 0.565, 0.74, 0.605, 0.56)
    draw_arrow(ax, 0.565, 0.48, 0.605, 0.50)
    draw_arrow(ax, 0.565, 0.22, 0.605, 0.44)
    draw_arrow(ax, 0.715, 0.50, 0.770, 0.70, color="#2F855A", lw=1.6)
    draw_arrow(ax, 0.870, 0.56, 0.870, 0.44, color="#2F855A", lw=1.6)

    # ------------------------------------------------------------------
    # Bottom Panel (c): Real Data Visual Proof (Annihilation & Explosion)
    # ------------------------------------------------------------------
    gs_bot = gs[1].subgridspec(1, 2, wspace=0.06)
    ax_l = fig.add_subplot(gs_bot[0])
    ax_r = fig.add_subplot(gs_bot[1])

    img_ann = mpimg.imread(str(REPO_ROOT / "artifacts/milestone_e_proofs/visuals/e5_annihilation_mv4_jhu.png"))
    img_exp = mpimg.imread(str(REPO_ROOT / "artifacts/milestone_e_proofs/visuals/e5_explosion_bl_qnrf.png"))

    ax_l.imshow(img_ann)
    ax_l.axis("off")
    ax_l.set_title("(c) Real Data: Count Collapse to Zero (MV4-S, JHU++)", fontsize=8.5, fontweight="bold", pad=3)

    ax_r.imshow(img_exp)
    ax_r.axis("off")
    ax_r.set_title("(d) Real Data: Background Over-Counting (BL VGG19, QNRF)", fontsize=8.5, fontweight="bold", pad=3)

    plt.savefig(OUT_FIG / "fig_architecture_hero.svg", bbox_inches="tight")
    plt.savefig(OUT_FIG / "fig_architecture_hero.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved SVG & PDF hero architecture figure -> {OUT_FIG / 'fig_architecture_hero.pdf'}")


if __name__ == "__main__":
    main()
