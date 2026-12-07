#!/usr/bin/env python3
"""Generate publication-grade vector figures for the DSIMR manuscript.

Outputs (PDF vector + 300 DPI PNG preview):
  1. manuscript/figures/fig1_dsimr_architecture.{pdf,png}
  2. manuscript/figures/fig2_gate_qualitative.{pdf,png}
  3. manuscript/figures/fig3_tradeoff_plot.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from PIL import Image
import numpy as np

OUT_DIR = Path("manuscript/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
})


def _box(ax, x, y, w, h, text, fc="#F8FAFC", ec="#334155", tc="#0F172A",
         fs=8.5, fw="normal", lw=1.1, ls="-", r=0.12):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center", fontsize=fs, fontweight=fw, color=tc,
        linespacing=1.22, zorder=4,
    )
    return patch


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.2, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2, shrinkB=2, zorder=2,
    )
    ax.add_patch(arr)


def _op_circle(ax, cx, cy, r, sym, fc="#FFFFFF", ec="#0F172A", fs=11):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=4)
    ax.add_patch(c)
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fs, fontweight="bold",
            color="#0F172A", zorder=5)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.7))
    ax.set_xlim(0.0, 14.2)
    ax.set_ylim(0.0, 7.1)
    ax.axis("off")

    # Panel containers
    p_top = FancyBboxPatch(
        (0.15, 4.80), 13.9, 2.08,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=1,
    )
    p_bot = FancyBboxPatch(
        (0.15, 0.15), 13.9, 4.40,
        boxstyle="round,pad=0.05,rounding_size=0.16",
        facecolor="#F0F9FF", edgecolor="#93C5FD", linewidth=1.1, zorder=1,
    )
    ax.add_patch(p_top)
    ax.add_patch(p_bot)

    # Panel titles
    ax.text(0.38, 6.62, "(a) Coupled Sub-Pixel Baseline (dw_subpixel)",
            fontsize=10.0, fontweight="bold", color="#334155", va="center")
    ax.text(0.38, 4.30, "(b) Proposed DSIMR Head (+98 params at W=48, +0.01 GFLOPs @ 512x512)",
            fontsize=10.0, fontweight="bold", color="#0C4A6E", va="center")

    # ===== TOP PANEL: Coupled Baseline =====
    y_t = 5.26
    bh = 0.92
    _box(ax, 0.38, y_t, 1.95, bh,
         "FPN Feature $P_4$\n$W\\times\\frac{H}{4}\\times\\frac{W_{im}}{4}$\n($W=48$)",
         fc="#E2E8F0", ec="#475569", fs=8.0)
    _box(ax, 2.80, y_t, 2.30, bh,
         "Shared Trunk\nDWConv $3\\times 3$ + GN + SiLU\nPWConv $1\\times 1$ + GN + SiLU",
         fc="#FFFFFF", ec="#475569", fs=7.8)
    _box(ax, 5.60, y_t, 1.95, bh,
         "Conv $1\\times 1$\n($48 \\rightarrow 4$)\n$z \\in \\mathbb{R}^{4\\times H/4\\times W/4}$",
         fc="#FEF3C7", ec="#B45309", fs=8.0)
    _box(ax, 8.05, y_t, 1.80, bh,
         "PixelShuffle(2)\n$1\\times\\frac{H}{2}\\times\\frac{W_{im}}{2}$",
         fc="#EDE9FE", ec="#6D28D9", fs=8.0)
    _box(ax, 10.35, y_t, 1.70, bh,
         "Coupled $\\phi(z)$\nSoftplus +\nAdapt. Scale",
         fc="#FEE2E2", ec="#B91C1C", fs=8.0, fw="bold", tc="#7F1D1D")
    _box(ax, 12.45, y_t, 1.40, bh,
         "Density $y_0$\n$1\\times\\frac{H}{2}\\times\\frac{W_{im}}{2}$",
         fc="#E2E8F0", ec="#475569", fs=8.0, fw="bold")

    _arrow(ax, 2.37, y_t + bh/2, 2.76, y_t + bh/2)
    _arrow(ax, 5.14, y_t + bh/2, 5.56, y_t + bh/2)
    _arrow(ax, 7.59, y_t + bh/2, 8.01, y_t + bh/2)
    _arrow(ax, 9.89, y_t + bh/2, 10.31, y_t + bh/2)
    _arrow(ax, 12.09, y_t + bh/2, 12.41, y_t + bh/2)

    ax.text(9.05, 4.97,
            "Coupled bottleneck: single logit must jointly represent empty support, wide intensity, and 2x2 placement.",
            fontsize=7.6, style="italic", color="#991B1B", ha="center", va="center")

    # ===== BOTTOM PANEL: DSIMR =====
    y_mid = 2.02
    _box(ax, 0.38, y_mid, 1.65, 0.96,
         "FPN $P_4$\n$48\\times\\frac{H}{4}\\times\\frac{W_{im}}{4}$",
         fc="#E0F2FE", ec="#0369A1", fs=8.0)
    _box(ax, 2.40, y_mid, 2.05, 0.96,
         "Shared Trunk\nDW $3\\times 3$ + PW $1\\times 1$\n$\\rightarrow h_4$ ($48$ ch)",
         fc="#FFFFFF", ec="#0369A1", fs=7.8)
    _arrow(ax, 2.07, y_mid + 0.48, 2.36, y_mid + 0.48, color="#0369A1")

    # Split point x = 4.62
    split_x = 4.62
    split_y = y_mid + 0.48
    ax.plot([4.49, split_x], [split_y, split_y], color="#0369A1", lw=1.3, zorder=2)

    # Branch 1 (Top): Support Gate
    y_b1 = 2.98
    _box(ax, 5.18, y_b1, 1.85, 0.72,
         "Conv $1\\times 1$ (ch 0)\n$z_s \\in \\mathbb{R}^{1\\times H/4\\times W/4}$",
         fc="#CCFBF1", ec="#0F766E", fs=7.7)
    _box(ax, 7.40, y_b1, 1.75, 0.72,
         "Support Gate\n$s = \\sigma(z_s) \\in (0,1)$\n(init $z_s = +2.0$)",
         fc="#99F6E4", ec="#0F766E", fs=7.6, fw="bold", tc="#134E4A")

    # Branch 2 (Middle): Cell Intensity Rate
    y_b2 = 2.06
    _box(ax, 5.18, y_b2, 1.85, 0.72,
         "Conv $1\\times 1$ (ch 1)\n$z_\\lambda \\in \\mathbb{R}^{1\\times H/4\\times W/4}$",
         fc="#FEF3C7", ec="#B45309", fs=7.7)
    _box(ax, 7.40, y_b2, 1.75, 0.72,
         "Cell Mass Rate\n$\\lambda = \\phi(z_\\lambda) > 0$\n(Step-0 calibrated)",
         fc="#FDE68A", ec="#B45309", fs=7.6, fw="bold", tc="#78350F")

    # Clean dashed container around shared 48->2 Conv (+98 params)
    shared_proj = FancyBboxPatch(
        (5.06, y_b2 - 0.08), 2.09, (y_b1 + 0.72) - (y_b2 - 0.08) + 0.22,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="none", edgecolor="#0F766E", linewidth=1.0, linestyle="--", zorder=2,
    )
    ax.add_patch(shared_proj)
    ax.text(6.10, y_b1 + 0.84, "Shared $1\\times 1$ Conv ($48\\!\\rightarrow\\!2$): +98 params",
            fontsize=7.0, fontweight="bold", color="#0F766E", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F0F9FF", ec="none"), zorder=5)

    # Branch 3 (Bottom): Sub-Pixel Allocation
    y_b3 = 1.12
    _box(ax, 5.18, y_b3, 1.85, 0.72,
         "Conv $1\\times 1$ ($48\\rightarrow 4$)\n$z_{\\mathrm{sub}} \\in \\mathbb{R}^{4\\times H/4\\times W/4}$",
         fc="#E0E7FF", ec="#4338CA", fs=7.7)
    _box(ax, 7.40, y_b3, 1.75, 0.72,
         "Mass Allocation\n$\\alpha = 4\\,\\mathrm{Softmax}_4(z_{\\mathrm{sub}})$\n($\\frac{1}{4}\\sum \\alpha_k = 1$)",
         fc="#C7D2FE", ec="#4338CA", fs=7.5, fw="bold", tc="#312E81")

    # Arrows from split to 3 branches
    ax.plot([split_x, split_x], [y_b3 + 0.36, y_b1 + 0.36], color="#0369A1", lw=1.2, zorder=2)
    _arrow(ax, split_x, y_b1 + 0.36, 5.14, y_b1 + 0.36, color="#0F766E")
    _arrow(ax, split_x, y_b2 + 0.36, 5.14, y_b2 + 0.36, color="#B45309")
    _arrow(ax, split_x, y_b3 + 0.36, 5.14, y_b3 + 0.36, color="#4338CA")

    _arrow(ax, 7.07, y_b1 + 0.36, 7.36, y_b1 + 0.36, color="#0F766E")
    _arrow(ax, 7.07, y_b2 + 0.36, 7.36, y_b2 + 0.36, color="#B45309")
    _arrow(ax, 7.07, y_b3 + 0.36, 7.36, y_b3 + 0.36, color="#4338CA")

    # Multiplication nodes
    _op_circle(ax, 9.65, 2.86, 0.21, "$\\times$", fc="#FFFFFF", ec="#0F766E", fs=11)
    _arrow(ax, 9.14, y_b1 + 0.36, 9.48, 2.98, color="#0F766E")
    _arrow(ax, 9.14, y_b2 + 0.36, 9.48, 2.74, color="#B45309")

    _op_circle(ax, 10.35, 2.02, 0.21, "$\\odot$", fc="#FFFFFF", ec="#4338CA", fs=11)
    _arrow(ax, 9.83, 2.74, 10.23, 2.21, color="#0369A1")
    _arrow(ax, 9.14, y_b3 + 0.36, 10.14, 1.96, color="#4338CA")

    # PixelShuffle + Output
    _box(ax, 10.88, 1.56, 1.38, 0.92,
         "PixelShuffle(2)\n$4 \\rightarrow 2\\times 2$",
         fc="#EDE9FE", ec="#6D28D9", fs=7.9, fw="bold")
    _box(ax, 12.56, 1.56, 1.30, 0.92,
         "Density $y_0$\n$1\\times\\frac{H}{2}\\times\\frac{W_{im}}{2}$",
         fc="#DBEAFE", ec="#1D4ED8", fs=8.0, fw="bold", tc="#1E3A8A")
    _arrow(ax, 10.58, 2.02, 10.84, 2.02, color="#1D4ED8")
    _arrow(ax, 12.30, 2.02, 12.52, 2.02, color="#1D4ED8")

    # Exact Conservation Equation Box at bottom
    _box(ax, 0.38, 0.32, 13.48, 0.62,
         "Exact Stride-4 Cell Conservation:   "
         "$y_{\\mathrm{sub},k}(u,v) = \\sigma(z_s)\\cdot \\phi(z_\\lambda)\\cdot \\left(4\\,\\mathrm{Softmax}_4(z_{\\mathrm{sub}})_k\\right)$"
         "    $\\Longrightarrow$    "
         "$\\frac{1}{4}\\sum_{k=1}^{4} y_{\\mathrm{sub},k}(u,v) = \\sigma(z_s)\\,\\phi(z_\\lambda)$   (unsupervised gate, zero mask loss)",
         fc="#FFFFFF", ec="#2563EB", tc="#0F172A", fs=8.1, lw=1.0, r=0.10)

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT_DIR / "fig1_dsimr_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_dsimr_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_dsimr_architecture.{pdf,png}")


def make_fig2_qualitative() -> None:
    diag = Path("runs_fixed/benchmarks/dsimr_matrix/diagnostics")
    rows = [
        ("NWPU-val\n(Indoor + Empty\nCeiling)", diag / "nwpu_gate_vis/00_3110.png"),
        ("JHU-test\n(Foggy Street +\nBackground)", diag / "jhu_gate_vis/00_jhu_test_0002.png"),
        ("UCF-QNRF\n(Dense Stadium +\nBanners)", diag / "qnrf_gate_vis/00_qnrf_test_img_0001.png"),
    ]
    col_titles = [
        "Input Image",
        "Unsupervised Support Gate $\\sigma(z_s)$",
        "Cell Mass Rate $\\phi(z_\\lambda)$",
        "Final Stride-2 Density $y_0$",
    ]

    fig, axes = plt.subplots(3, 4, figsize=(11.5, 5.4), gridspec_kw={"wspace": 0.04, "hspace": 0.08})
    for r_idx, (label, path) in enumerate(rows):
        im = Image.open(path).convert("RGB")
        w, h = im.size
        cw = w // 4
        for c_idx in range(4):
            crop = im.crop((c_idx * cw, 0, (c_idx + 1) * cw, h))
            ax = axes[r_idx, c_idx]
            ax.imshow(crop)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.6)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.2, fontweight="bold", color="#0F172A", pad=6)
            if c_idx == 0:
                ax.set_ylabel(label, fontsize=8.4, fontweight="bold", color="#1E293B", labelpad=6)

    fig.savefig(OUT_DIR / "fig2_gate_qualitative.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_gate_qualitative.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_gate_qualitative.{pdf,png}")


def make_fig3_tradeoff() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel A: ShanghaiTech Part A (Params in M vs Test MAE)
    # Verified from docs/LITERATURE_BENCHMARKS.md and docs/DSIMR_EXPERIMENTAL_RESULTS.md
    sha_standalone = [
        ("C-CNN", 0.073, 88.1),
        ("MCNN", 0.130, 110.2),
        ("Zhao et al.", 0.149, 63.0),
        ("Bayes-MS", 0.240, 61.9),
        ("LSANet", 0.260, 66.5),
        ("Lw-Count", 0.360, 65.5),
        ("CPMS-Net", 0.450, 66.1),
        ("ZIP-P", 0.900, 63.1),
        ("FFNet", 1.560, 56.6),
        ("CSRNet", 16.26, 68.2),
        ("BL", 21.50, 62.8),
        ("DM-Count", 21.50, 59.7),
        ("STEERER", 64.40, 54.5),
    ]
    sha_kd = [
        ("HybridCount-S (KD)", 0.220, 52.25),
        ("EdgeCount-S (KD)", 0.370, 62.6),
        ("LSKD (Self-KD)", 2.650, 63.17),
    ]
    sha_ours = [
        ("PlainFPN+DSIMR (best)", 0.225, 57.31),
        ("PlainFPN+DSIMR (3-seed)", 0.225, 59.69),
    ]

    ax1.scatter([p for _, p, _ in sha_standalone], [m for _, _, m in sha_standalone],
                c="#64748B", s=42, marker="o", label="Standalone literature", zorder=3)
    ax1.scatter([p for _, p, _ in sha_kd], [m for _, _, m in sha_kd],
                c="#D97706", s=52, marker="D", label="KD / Self-KD literature", zorder=4)
    ax1.scatter([0.225], [57.31], c="#DC2626", s=110, marker="*",
                label="Ours: PlainFPN+DSIMR (best / 3-seed)", zorder=6)
    ax1.scatter([0.225], [59.69], c="#DC2626", s=55, marker="s", zorder=5)

    offsets_a = {
        "C-CNN": (6, 3), "MCNN": (6, -3), "Zhao et al.": (-44, 7),
        "Bayes-MS": (-52, 4), "LSANet": (-42, 7), "Lw-Count": (2, 11),
        "CPMS-Net": (7, 4), "ZIP-P": (6, 3), "FFNet": (6, 3),
        "CSRNet": (-42, 4), "BL": (-22, 5), "DM-Count": (-54, -9),
        "STEERER": (-48, 5),
    }
    for name, p, m in sha_standalone:
        dx, dy = offsets_a[name]
        ax1.annotate(name, (p, m), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.1, color="#334155")
    ax1.annotate("HybridCount-S (KD)", (0.220, 52.25), xytext=(6, -3),
                 textcoords="offset points", fontsize=7.1, color="#B45309", fontweight="bold")
    ax1.annotate("EdgeCount-S", (0.370, 62.6), xytext=(6, -8),
                 textcoords="offset points", fontsize=7.0, color="#B45309")
    ax1.annotate("LSKD", (2.65, 63.17), xytext=(6, 3),
                 textcoords="offset points", fontsize=7.0, color="#B45309")
    ax1.annotate("Ours (57.31 / 59.69)", (0.225, 57.31), xytext=(-68, -11),
                 textcoords="offset points", fontsize=7.4, color="#B91C1C", fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(0.04, 115)
    ax1.set_ylim(48, 116)
    ax1.set_xlabel("Parameters (Millions, log scale)", fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("Test MAE (lower is better)", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) ShanghaiTech Part A (Official Test)", fontsize=9.8, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.3, framealpha=0.92)

    # Panel B: JHU-CROWD++ Official Test (Params in M vs Test MAE)
    jhu_standalone = [
        ("MCNN", 0.130, 188.9),
        ("ZIP-P", 0.900, 74.1),
        ("ZIP-N", 3.500, 61.9),
        ("CSRNet", 16.26, 85.9),
        ("BL", 21.50, 75.0),
        ("DM-Count", 21.50, 68.4),
        ("GL", 21.50, 59.9),
        ("STEERER", 64.40, 54.3),
    ]
    jhu_ours = [
        ("PlainFPN+Std", 0.225, 71.95, "#2563EB", "o"),
        ("PlainFPN+DSIMR", 0.225, 69.90, "#DC2626", "*"),
        ("HDC-Lite+DSIMR", 0.229, 69.46, "#B91C1C", "*"),
        ("ResNet18+Std", 2.820, 75.79, "#2563EB", "^"),
        ("ResNet18+DSIMR", 2.820, 70.88, "#DC2626", "^"),
    ]

    ax2.scatter([p for _, p, _ in jhu_standalone], [m for _, _, m in jhu_standalone],
                c="#64748B", s=42, marker="o", label="Standalone literature", zorder=3)
    ax2.scatter([0.225, 2.820], [71.95, 75.79], c="#2563EB", s=52, marker="o",
                label="Ours: Coupled Std baseline", zorder=4)
    ax2.scatter([0.229, 2.820], [69.46, 70.88], c="#DC2626", s=110, marker="*",
                label="Ours: +DSIMR (+98 params)", zorder=6)

    # Vertical improvement arrows
    ax2.annotate("", xy=(0.225, 69.5), xytext=(0.225, 71.95),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2))
    ax2.annotate("", xy=(2.820, 70.9), xytext=(2.820, 75.79),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2))

    offsets_b = {
        "MCNN": (6, -3), "ZIP-P": (-16, 8), "ZIP-N": (6, -4),
        "CSRNet": (-42, 4), "BL": (-22, 4), "DM-Count": (6, -3),
        "GL": (-22, -4), "STEERER": (-48, 5),
    }
    for name, p, m in jhu_standalone:
        dx, dy = offsets_b[name]
        ax2.annotate(name, (p, m), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.1, color="#334155")
    ax2.annotate("HDC+DSIMR (69.46)", (0.229, 69.46), xytext=(6, -12),
                 textcoords="offset points", fontsize=7.4, color="#B91C1C", fontweight="bold")
    ax2.annotate("R18+DSIMR (-4.91)", (2.820, 70.88), xytext=(7, 3),
                 textcoords="offset points", fontsize=7.3, color="#B91C1C", fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_xlim(0.08, 110)
    ax2.set_ylim(48, 200)
    ax2.set_xlabel("Parameters (Millions, log scale)", fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("Test MAE (lower is better)", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) JHU-CROWD++ (Official Test, N=1,600)", fontsize=9.8, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.45)
    ax2.legend(loc="upper right", fontsize=7.3, framealpha=0.92)

    fig.tight_layout(pad=0.6)
    fig.savefig(OUT_DIR / "fig3_tradeoff_plot.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_tradeoff_plot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_tradeoff_plot.{pdf,png}")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_qualitative()
    make_fig3_tradeoff()
