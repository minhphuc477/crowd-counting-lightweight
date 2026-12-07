# Scientific Manuscript Outline & Peer-Review Audit (`DSIMR`)

> **Mode:** Evidence-bound scientific skeleton following `scientific-writing` principles (no fabricated claims, explicit evidence mapping, transparent uncertainty/failure-mode reporting, zero hype, zero banned P-word).

---

## 0. Evidence Registry (Primary Local Sources)
- `[E01]` Code & mathematical formulation: `rmr_core/heads.py`, `rmr_core/necks/`, `rmr_v3/losses/bayesian_fast.py`
- `[E02]` Complete 41-run benchmark results: [DSIMR_EXPERIMENTAL_RESULTS.md](DSIMR_EXPERIMENTAL_RESULTS.md), [DSIMR_EXPERIMENTAL_RESULTS.csv](DSIMR_EXPERIMENTAL_RESULTS.csv)
- `[E03]` Hardware efficiency & ONNX parity: [BENCHMARK_EFFICIENCY.md](BENCHMARK_EFFICIENCY.md)
- `[E04]` Primary-source literature tables: [LITERATURE_BENCHMARKS.md](LITERATURE_BENCHMARKS.md), [LITERATURE_BENCHMARKS.csv](LITERATURE_BENCHMARKS.csv)
- `[E05]` Gate mechanism diagnostics & 24 visualizations: `runs_fixed/benchmarks/dsimr_matrix/diagnostics/`

---

## 1. Proposed Title & Target Venues
- **Title:** *DSIMR: Scalable Crowd Counting via Decoupled Support-and-Intensity Measure Recovery*
- **Target Venues:** *Pattern Recognition* (Elsevier), *IEEE TCSVT*, *Image and Vision Computing*, or *ICIP / ACCV*.
- **Scope Statement:** Sub-300k standalone crowd counting framework (`0.225–0.229M` params, `1.48 GFLOPs @ 512²`) with a `+98`-parameter measure-recovery head (`DSIMR`), evaluated across 5 benchmarks, 3 seeds, 4 backbone/neck scales (`0.098M–20.11M`), cross-dataset transfer, and CPU/GPU deployment.

---

## 2. IMRAD Manuscript Skeleton (With Evidence Bindings)

### Abstract (~180 words)
- **Context & Gap:** Lightweight density-map counters must regress extreme zero-inflation (`80–95%` empty pixels), wide dynamic intensity (`0.01` to `50+`), and sub-pixel localization through a single coupled activation (`Softplus`/`ReLU`). `[E01]`
- **Method:** Propose **DSIMR**, a single-stage `+98`-param factorization $y_{\text{sub}} = \sigma(z_s)\cdot\phi(z_\lambda)\cdot(4\,\text{Softmax}_4(z_{\text{sub}}))$ decoupling unsupervised support gating, Stride-4 cell mass rate, and exact mass-conserving $2\times 2$ sub-pixel allocation at Stride-2. `[E01]`
- **Results (exact verified):**
  - Wins **5/5 official test sets** over coupled `dw_subpixel` (`SHA` `-1.61`, `SHB` `-0.13`, `QNRF` `-1.11` / `-9.76` RMSE, `JHU-test` `-2.05` / 3-seed `-1.66` MAE & `-14.02` RMSE `t=-3.14`, `NWPU-test` `-1.62` MAE). `[E02]`
  - Achieves `57.31` (SHA), `7.94` (SHB), `93.80` (QNRF), `69.46` (JHU-test), `84.58` (NWPU-test) at `0.225–0.229M` params, `36.4 FPS` 1-thread CPU, `115.8 FPS` 1080p FP16 (RTX 5070 Ti). `[E02, E03]`
- **Bounded Caveat:** Gains are strongest in compact/medium regimes (`0.225M–2.82M`) and vanish/reverse on `20.11M` VGG-19-BN (`jhu_test`: `64.38` vs `63.32`); `SHB` trails `Zhao et al.` (`7.3`) and KD-distilled `HybridCount-S` (`7.25`). `[E02, E04]`

### Section 1: Introduction
1. Edge crowd counting motivation & why `Softplus`/`ReLU` single-branch heads suffer the **Coupled Density Regression Dilemma** (background fog vs. dense undercounting vs. spatial blur).
2. Distinction from prior decoupled heads (`Mask-aware`, `HDNet`, `D2CNet`, `SPCM`, `ZIP` TIP 2026) — single-stage, unsupervised gate, exact $4\,\text{Softmax}_4$ cell-sum conservation at Stride-2. `[E01, E04]`
3. Summary of 4 verifiable contributions + explicit scope boundaries.

### Section 2: Related Work
1. **Heavy vs. Lightweight Crowd Counting:** Separate standalone `<1M` (`MCNN`, `C-CNN`, `LSANet`, `Lw-Count`, `CPMS-Net`, `Zhao et al.`, `ZIP-P`), `1–10M` (`FFNet`, `MobileCount`, `ZIP-N`), KD-distilled (`EdgeCount-S`, `HybridCount-S`, `LSKD`, `DHMoE`), and heavy ceilings (`BL`, `DM-Count`, `STEERER`, `APGCC`, `ZIP-B`). `[E04]`
2. **Decoupled & Sub-Pixel Density Heads:** Contrast with `Mask-aware` (auxiliary mask supervision), `HDNet` (multi-branch HRNet + mask loss), `D2CNet` (two-stage PMR→CMR), `SPCM` (unconstrained PixelShuffle), and `ZIP` (Stride-16 $(1-\pi)\lambda$ + EBC bin classification). `[E04]`

### Section 3: Method
1. **Lightweight Backbone + FPN Neck (`PlainFPN` 225k / `HDC-Lite` 229k):** Standard `MobileNetV4-Conv-S` (`b2[:4]`) + top-down `P16→P8→P4` width-48 fusion. `[E01]`
2. **DSIMR Head Formulation & Conservation Proof:**
   - Exact equation $y_{\text{sub}} = \sigma(z_s)\cdot\phi(z_\lambda)\cdot(4\,\text{Softmax}_4(z_{\text{sub}}))$, proving $\frac{1}{4}\sum_{k=1}^4 y_{\text{sub},k} = \sigma(z_s)\phi(z_\lambda)$. `[E01]`
   - Matched Step-0 bias initialization (`init_m0: auto`) ensuring zero initialization confounder vs. `dw_subpixel`. `[E01]`
   - `density_adaptive_scale` modulation & parameter/FLOPs accounting (`+98` params, `+0.01 GFLOPs @ 512²`). `[E01, E03]`
3. **Training Objective & Data Protocol:** Bayesian point supervision (`bayesian_adaptive_sigma`, `canonical_background`, `bg_ratio` matched to dataset `kNN-4`) + Anscombe + L1 count loss; unified `AdamW` + cosine schedule (`eval_every=5`). `[E01, E02]`

### Section 4: Experiments & Mechanism Analysis
- **4.1 Setup & Reproducibility Audit:** Dataset splits, image cap (`2048`), no TTA, no tiling, `best_val_mae.pt` selection, exact parameter & multi-resolution FLOPs (`512²`, `768p`, `1080p`) protocol. `[E02, E03]`
- **4.2 System-Level Comparison (Table 1):** 5 benchmarks vs. 2016–2026 literature (strictly separating standalone vs. KD and `val` vs. `test`). `[E02, E04]`
- **4.3 Controlled 1-Variable Head Study & Multi-Seed Rigor (Table 2):** `Std` vs. `DSIMR` across all 5 test sets + 3-seed `SHA`, `SHB`, `JHU-test` (`mean ± std`, paired $t$-tests). `[E02]`
- **4.4 Component, Granularity & Capacity-Control Ablations on `JHU-test` (Table 3):** `DSIMR Full` (`69.90`) vs. `w/o Gate` (`70.21`), `w/o Softmax₄` (`71.05`, `+18.62` RMSE), `w/o Adapt Scale` (`71.39`), `Std` (`71.95`), `Std-k5` (`72.98`, `+2,974` params), `CSF-MR S16` (`75.42`). `[E02]`
- **4.5 Plug-and-Play Backbone Scaling & Cross-Dataset Transfer (Table 4):** `MNV4-0.5x (98k)`, `MNV4-PlainFPN (225k)`, `MNV4-HDC (229k)`, `ResNet-18 (2.82M)`, `VGG-19-BN (20.11M)` + 6 zero-shot transfer pairs + JHU density stratification. `[E02]`
- **4.6 Mechanism Diagnostics & Efficiency (Table 5, Fig. 2):** Unsupervised gate `AUROC` (`0.916–0.944`), zero-scene suppression (`mean σ = 0.0080`), 4-panel visualizations, and `ONNX CPU 1T` / `RTX 5070 Ti` / `RTX 3050 Ti` latency. `[E03, E05]`

### Section 5: Limitations, Failure Modes & Conclusion
1. `VGG-19-BN (20.11M)` saturation (`64.38` vs `63.32` on `jhu_test`), `Nano-98k` bottleneck saturation on SHA (`65.29` vs `63.94`).
2. `NWPU-test` negative-sample outlier (`73.27` vs `61.32` despite `8.34` vs `9.88` on `nwpu_val`) and `>5000` undercounting (`2,231.8` MAE at `max_size=2048`).
3. `SHA→SHB` zero-shot regression (`+2.13` MAE) and small-dataset (`N=300`) seed variance (`±2.3` MAE).

---

## 3. Peer-Review Readiness Audit (Against Published Papers in `markdown/`)

### Already Complete (Zero Further Training Needed)
- All 5 major crowd benchmarks on **official `test` splits** (`SHA`, `SHB`, `QNRF`, `JHU-test`, `NWPU-test`).
- 3-seed statistical rigor (`SHA`, `SHB`, `JHU-test`), capacity-matched control (`Std-k5`), component & granularity ablations (`JHU-test`), backbone scaling (`0.098M → 20.11M`), zero-shot transfer (`6` pairs), mechanism diagnostics (`AUROC/AP`, visualizations), and multi-resolution FLOPs + locked-core ONNX/GPU latency.

### Minor Writing-Phase Items (0 Train Hours — Do During LaTeX Prep)
1. **Verified Hardware Footnote (Done):** Ubuntu server CPU = `Intel(R) Core(TM) i7-14700` (`20` cores / `28` threads, pinned `taskset -c 0`, ONNX Runtime `1.19.2`), GPU = `NVIDIA GeForce RTX 5070 Ti` (`PyTorch 2.8.0+cu128`); Laptop GPU = `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`PyTorch 2.6.0+cu124`). `[E03]`
2. **Generate 2 clean vector/composite figures:**
   - **Fig. 1:** Architecture diagram comparing coupled `Std` head vs. 3-branch `DSIMR` factorization (with exact dimensions & `+98` params).
   - **Fig. 2:** Curated 4-panel qualitative figure from `diagnostics/*_gate_vis/` (1 empty NWPU scene showing `σ ≈ 0`, 1 dense JHU/QNRF scene showing `σ`, `φ`, `y_sub`) + 1 complexity-accuracy trade-off plot (never using the banned P-word).
3. **Verify BibTeX entries** directly against the 62 primary `.md` sources in `markdown/` before final compilation (zero unverified DOIs or citations).
