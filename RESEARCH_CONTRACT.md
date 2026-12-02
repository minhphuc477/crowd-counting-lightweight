# RESEARCH_CONTRACT.md — Unified Sub-250k CSF-MR Thesis & Gate-1 Validation

## 1. Publication Target & Locked Scientific Thesis
- **Primary Venue:** *Journal of Visual Communication and Image Representation* (JVCI, Elsevier) / *Neurocomputing* / *Pattern Recognition Letters* (`0%-KD` unified `<250k` track); optional Section 4.6 Measure-Factorized KD add-on if upgrading to *Pattern Recognition* / *IEEE TCSVT*.
- **Empirical Problem Statement (Verified in `EXPERIMENTS.tsv` across 5 benchmarks):**
  In `<300k` Stride-2 crowd counting, **wide-receptive-field dilated context (`HDC [1,2,3]`, `TRF = 399 px`)** and **high-frequency local spatial resolution (`PlainFPN P4`, `TRF = 207 px`)** directly conflict when fused additively:
  - `PlainFPN + DSIMR` (`225,318` p, `58.3 ms` CPU 1T `512×512`): wins **SHA (`57.31 / 90.82`)**, **SHB (`8.49 / 13.02`)**, and **NWPU Zero-Crowd (`6.47`)**, but fails on **NWPU (`81.78 / 583.76`)** and **QNRF (`99.66 / 166.87`)**.
  - `HDC-Lite + DSIMR` (`229,302` p, `55.1 ms` CPU 1T `512×512`): wins **NWPU (`73.05 / 428.29`)** and **QNRF (`96.25 / 163.34`)**, but degrades **SHA (`60.88 / 98.86`, `+3.57` MAE)** and doubles **NWPU Zero-Crowd fog (`12.37`)**.
- **Original Architectural Contribution — Conservative Scale-Factorized Measure Recovery (`CSF-MR`):**
  Exact two-scale measure disintegration generalizing `DSIMR` (`2×2` Stride-4→2) to Stride-16→2 (`8×8` sub-cells per block, `0` dilated blur in `P4`, `~229k` params, `0%` KD, ONNX opset-17 native):
  $$\hat{y}(v) = \underbrace{M_k\!\left(F_{16}^{\text{HDC}}\right)}_{\text{Coarse Block Mass \& Zero-Support (Stride-16, TRF=399 px)}} \cdot \underbrace{\frac{\exp(a_{\text{fine}}(v; F_4^{\text{Plain}}))}{\sum_{u \in B_k} \exp(a_{\text{fine}}(u; F_4^{\text{Plain}}))}}_{\text{Exact Mass-Conserving Fine Allocation (Stride-4}\to\text{2 from crisp } F_4)}$$
  - **Prior-Art Transparency (`ADR-005`):** `0` prior crowd counting matches (2017–2026); cites Harder et al. (*JMLR 2023*, `SmCL`) as cross-domain climate precedent where coarse totals are observed physical inputs rather than jointly learned latent crowd mass + zero-support from RGB.
- **Canonical Invariants:**
  - Backbone: `mobilenetv4_conv_small.e2400_r224_in1k` (`b2[:4]`, `OS=16`, `norm_mode=imagenet`, `max_trainable_params <= 300,000`).
  - Loss: Pure Adaptive Bayesian (`lambda_bayesian=1.0`, `bayesian_adaptive_sigma=true`, `sigma_min=2.0`, `sigma_max=8.0`) + Anscombe (`1.0`) + Count L1 (`0.02`; `0.10` on SHB bias control), `lr=0.0003`, `backbone_lr_scale=0.25`, `weight_decay=0.0001`, `ema_decay=0.999`.
  - Hardware & Reporting Norm: Report `Best EMA MAE/RMSE`, `Final EMA MAE/RMSE`, `GAME0–3`, `Bias`, `Zero-Crowd MAE`, `3000+ RelBias`, `Params`, `GFLOPs`, and `CPU 1T ORT / GPU ms & FPS` (`512×512`).

## 2. Gate-1 Falsifiable Go/No-Go Criteria (Single Unified Architecture)
Do NOT expand to multi-seed 5-dataset sweeps or manuscript drafting until **Gate-1** passes:
- **H1 (`CSF-MR` Resolves the `PlainFPN` vs. `HDC` Conflict with 1 Single Model, `~229k` p):**
  - On **SHA**: `CSF-MR` (`~229k`) beats `HDC-Lite + DSIMR` (`60.88 / 64.37` EMA) cleanly and matches/beats `PlainFPN + DSIMR` (`<= 58.0` Best, `<= 58.5` EMA).
  - On **UCF-QNRF**: the **exact same `CSF-MR` architecture** beats `PlainFPN + DSIMR` (`99.66 / 106.07` EMA) and matches/beats `HDC-Lite + DSIMR` (`<= 97.0` Best).
  - On **SHB**: matches/beats `8.5–9.0` MAE without late-epoch collapse.
  - **Kill Criterion:** If `CSF-MR` fails to beat `HDC` on SHA (`< 58.5`) **AND** beat `PlainFPN` on QNRF (`< 97.5`), discard `CSF-MR` immediately.
- **H2 (`DSIMR` Head Contribution Control on SHA):**
  - `PlainFPN + DSIMR` (`clean_sha`, `57.31 / 58.40` EMA) must be compared against `PlainFPN + Standard Direct Stride-2 Head` (`head_type: dw_subpixel`, same `~225k` params, no support gate / no sub-cell Softmax) to quantify `DSIMR`'s exact standalone gain.
- **H3 (`CSF-MR` Structural Ablations — Only After H1 Passes):**
  - `csf_use_hdc=False` vs. `True` (proves coarse `HDC` drives the wide-RF gain without blurring `P4`), `block_stride=8` vs. `16`, and 3-seed `mean ± std` (`42, 123, 2025`) on SHA/SHB + full JHU/NWPU evaluation.

## 3. Required Evidence Checklist
- [x] Data leakage audit (`0` path overlap across all 5 datasets) + 68-row literature benchmark (`markdown/paper_results.csv`) + `S100` ImageNet norm fix (`bca9e1cf`).
- [x] Empirical proof of `PlainFPN` vs. `HDC` conflict across 5 datasets (`Gate-0` / `Gate-0B` / `clean_s100`).
- [ ] **Gate-1:** `CSF-MR` (`SHA`, `SHB`, `QNRF`) + `Standard Head (dw_subpixel)` control (`SHA`) + ONNX opset-17 export & CPU 1T ORT latency verification.
- [ ] **Gate-2 (only if Gate-1 passes):** 3-seed SHA/SHB, full JHU-CROWD++ & NWPU-Crowd (val + online test), `CSF-MR` coarse-mass $M_k$ vs. fine-allocation $p_{\text{fine}}$ visual diagnostics, and cross-dataset transfer (`QNRF -> SHA/SHB`).
