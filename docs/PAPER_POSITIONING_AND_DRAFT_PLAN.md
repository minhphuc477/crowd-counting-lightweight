# Paper Positioning, Contributions & Draft Plan (`DSIMR`)

> [!IMPORTANT]
> **Strict Constraints:** No hype/buzzwords, no "SOTA across all datasets" claims, separate standalone models from KD students, separate `val` from `test`, and never use the banned P-word. All numbers below are grounded in `runs_fixed/benchmarks/dsimr_matrix/`, [LITERATURE_BENCHMARKS.csv](LITERATURE_BENCHMARKS.csv), and [BENCHMARK_EFFICIENCY.md](BENCHMARK_EFFICIENCY.md).

---

## 1. Title Options & Venue Positioning

- **Primary Positioning:** *"A sub-300k, real-time crowd counting framework (`0.225–0.229M` params, `1.48 GFLOPs @ 512²`, `36.4 FPS` 1-thread CPU, `115.8 FPS` Full HD on RTX 5070 Ti) centered on **Decoupled Support-and-Intensity Measure Recovery (`DSIMR`, `+98` params)**, resolving the conflict between zero-inflation background suppression and mass-conserving Stride-2 density recovery."*
- **Target Venues:** *Pattern Recognition*, *IEEE TCSVT*, *Image and Vision Computing*, or *ICIP / ACCV*.
- **Title Candidates (modeled after *BL*, *DM-Count*, *ChfL*, *FFNet*, *ZIP*):**
  1. *(Recommended)* **`DSIMR: Scalable Crowd Counting via Decoupled Support-and-Intensity Measure Recovery`**
  2. **`Mass-Conserving Support-and-Intensity Factorization for Sub-300k Crowd Counting`**
  3. **`Decoupled Support Gating and Sub-Pixel Mass Allocation for Real-Time Crowd Counting`**

---

## 2. Core Problem Statement & Contributions

### The Problem: Coupled Density Regression Dilemma
Standard single-branch density heads ($\phi(z)$ via `Softplus` or `ReLU`) force one scalar activation to simultaneously solve three conflicting tasks:
1. **Zero-inflation suppression** on background pixels (`80–95%` of cells are empty, causing `Softplus` background fog or `ReLU` dead neurons),
2. **Dynamic intensity estimation** spanning three orders of magnitude (`0.01` sparse to `50+` ultra-dense),
3. **Sub-pixel spatial localization** inside each coarse Stride-4 cell.

### Four Verified Contributions
1. **Exact Mass-Conserving Measure Factorization (`DSIMR`, `+98` params at `w=48`, `+66` at `w=32`):**
   $$y_{\text{sub}}(u, v) = \underbrace{\sigma(z_s)}_{\text{Support Gate}} \cdot \underbrace{\phi(z_\lambda)}_{\text{Cell Mass Rate}} \cdot \underbrace{4\,\text{Softmax}_4(z_{\text{sub}})}_{\text{Mass-Conserving Sub-Pixel Allocation}}$$
   - **Vs. `Mask-aware` (2019) & `HDNet` (2022):** Single-stage and fully unsupervised on the gate (no auxiliary segmentation masks or multi-branch HRNet overhead).
   - **Vs. `D2CNet` (TIP 2021):** Single-stage end-to-end vs. sequential two-stage PMR→CMR.
   - **Vs. `SPCM` (2018):** Replaces unconstrained `PixelShuffle` with exact cell-sum conservation ($4\,\text{Softmax}_4$) + support gating.
   - **Vs. `ZIP` (TIP 2026):** `ZIP` uses $(1-\pi)\lambda$ at coarse **Stride-16** with a bin-classification head (`0.80M+` smallest). `DSIMR` recovers **Stride-2** fine density via $4\,\text{Softmax}_4$ in **`0.225M` params** (`3.6×` smaller than `ZIP-P`).
2. **Component & Mechanism Verification (No Mask Labels Required):**
   - On **`jhu_test` (`N=1,600`)**, every ablation degrades all three metrics (`MAE`, `RMSE`, `GAME2`): removing $4\,\text{Softmax}_4$ (leaving `σ × φ` like `ZIP`) worsens test MAE by **`+1.15`** and RMSE by **`+18.62`**; removing $\sigma(z_s)$ worsens MAE by `+0.31` / RMSE by `+4.04`; removing `density_adaptive_scale` worsens MAE by `+1.49` / RMSE by `+13.70`; using $S_c=16$ (`CSF-MR`) worsens MAE by **`+5.52`**.
   - Unsupervised gate $\sigma(z_s)$ achieves **Stride-16 AUROC = `0.9443` (NWPU-val), `0.9278` (JHU-test), `0.9157` (QNRF-test)**, suppresses empty-scene NWPU images to `mean σ = 0.0080` (**`-15.6%` zero-scene MAE**: `9.88 → 8.34`), with low foreground false-suppression (`3.7–5.9%` at `σ < 0.10`).
3. **Architecture-Agnostic Scaling & Cross-Domain Generalization:**
   - Beats `dw_subpixel` on **`jhu_test` (`N=1,600`) across 3/3 architectures**: `MNV4-PlainFPN` (`-2.05` MAE, `-20.53` RMSE), `MNV4-HDC-Lite` (`-2.02` MAE → **`69.46`**), and `ResNet-18` (`-4.91` MAE, `-28.54` RMSE). *(Pending: `VGG-19-BN` `20.11M` pair.)*
   - Zero-shot cross-dataset transfer wins **4/4 large-to-small transfers** (`QNRF→SHA` `-4.52`, `QNRF→SHB` `-0.48`, `JHU→SHA` `-4.69`, `JHU→SHB` `-0.24` MAE).
4. **Sub-300k Standalone Efficiency & Accuracy Balance:**
   - Outperforms `ZIP-P` (`0.80M`, `6.4G @ 1080p`) on SHA (`57.31` vs `71.1`), SHB (`7.94` vs `8.2`), and QNRF (`93.80` vs `96.2`) with **`3.6×` fewer parameters**, and outperforms classic `16M–45M` baselines (`CSRNet 85.9`, `BL-VGG19 75.0`, `CG-DRCN-Res101 71.0`) on `JHU-test` (`69.46 / 69.90`).

---

## 3. Honest Limitations & Boundary Conditions (Required in Paper)

1. **SHB & Heavy-Teacher KD Gap:** `SHB 7.94` (`3-seed mean 8.50`) trails `Zhao et al.` (`7.3`, `0.149M`), `Bayesian Multi-Scale` (`7.3`, `0.24M`), and `HybridCount-S` (`7.25`, `0.22M` distilled from a `24M` teacher). `SHA 57.31` also trails `HybridCount-S` (`52.25`) because our framework is **standalone (no KD)** — KD is orthogonal future work.
2. **Small-Dataset Seed Variance (`SHA`, `N=300`):** Single-seed SHA spread is `~3.9` MAE (`57.31–61.80`); 3-seed mean gain on SHA (`59.69` vs `60.22`, `Δ = -0.53`) is smaller than seed variance, whereas `SHB` RMSE wins `3/3` seeds (`13.02 ± 0.50` vs `13.70 ± 0.94`).
3. **FLOPs Resolution & Stride-2 Cost:** At `1920×1080`, `PlainFPN/HDC + DSIMR` requires `11.76–11.82 GFLOPs` (vs `ZIP-P 6.4G` at coarse Stride-16), while `Nano-98k + DSIMR` requires `5.39 GFLOPs` (lower than `ZIP-P` in both params and FLOPs).
4. **NWPU-val Extreme-Density Undercounting & Small-Source Transfer:** `NWPU-val` MAE regresses slightly (`80.61` vs `79.89`) due to `>=3k` undercounting (`bias = -2,414`), and `SHA→SHB` zero-shot transfer regresses (`+2.13` MAE).

---

## 4. Paper Structure & Checklist

- **Table 1:** System-level comparison across 5 benchmarks (`SHA`, `SHB`, `QNRF`, `JHU-test`, `NWPU-val`/`test`), strictly separating `<1M` standalone, `1–10M`, KD students, and `20M–105M` ceilings.
- **Table 2:** Controlled 1-variable `Std` vs `DSIMR` across 5 datasets + 3-seed `SHA/SHB/JHU`.
- **Table 3:** JHU-Crowd++ component & granularity ablation (`Std S2`, `Std-k5` capacity control, `w/o Gate`, `w/o Softmax₄`, `w/o Adapt Scale`, `CSF-MR S16`, `Full DSIMR`) + Plug-and-Play (`MNV4-PlainFPN`, `MNV4-HDC`, `ResNet-18`, `VGG-19-BN`).
- **Table 4:** Unsupervised gate mechanism diagnostics (`AUROC`, `AP`, `FG/BG mean`, `false suppression`, `zero-scene MAE`) + Zero-shot cross-dataset transfer.
- **Table 5:** Efficiency benchmark (`Params`, `GFLOPs @ 512² / 768p / 1080p`, `CPU 1-thread ONNX taskset -c 0`, `RTX 5070 Ti`, `RTX 3050 Ti`).
- **Figure 1:** Architecture & 3-factor decomposition diagram (`DSIMR` vs coupled `Std` head).
- **Figure 2:** 4-panel gate visualizations (`Image`, $\sigma(z_s)$, $\phi(z_\lambda)$, $y_{\text{sub}}$) on empty NWPU & dense JHU/QNRF scenes from `runs_fixed/benchmarks/dsimr_matrix/diagnostics/`.

### Remaining Runs Before Writing Full LaTeX
1. Finish Package-2 JHU runs (`m5_jhu_std_k5_s42`, 4 `m2_jhu_*` seeds, 2 `m3_jhu_vgg19bn_*` runs) + eval on `jhu_test.jsonl`.
2. *(Optional, 0 train hours)* Generate `nwpu_test` (`N=1,500`) predictions and submit to NWPU evaluation server for official `NWPU-test` score.
