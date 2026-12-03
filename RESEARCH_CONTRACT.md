# RESEARCH_CONTRACT.md — Unified Sub-250k `VBSRF-FPN + DSIMR` Thesis & Gate-1 Plan

## 1. Publication Target & Locked Scientific Thesis (Direction B)
- **Primary Venue:** *Journal of Visual Communication and Image Representation* (JVCI, Elsevier) / *Neurocomputing* / *Pattern Recognition Letters* (`0%-KD` unified `<250k` track); optional Measure-Factorized KD add-on if upgrading to *Pattern Recognition* / *IEEE TCSVT*.
- **Contribution 1 — Head (`DSIMR`, PROVEN in `346f3be9`):**
  - Decoupled Support-and-Intensity Subpixel Measure Recovery (`+98` params over standard `dw_subpixel`, Stride-4→2 conservation):
    - Verified 1-var SHA ablation (`abl_sha_stdhead` vs `clean_sha`): **`-4.38` Best MAE** (`61.69 → 57.31`), **`-4.78` Final EMA MAE** (`63.18 → 58.40`), **`-10.05` Final EMA RMSE** (`101.54 → 91.49`), halving dense undercounting (`[500,1000): -21.7`, `>1000: -25.5` MAE).
    - Conservation-scale U-curve verified across $S_c \in \{2, 4, 16\}$ (`61.69 → 57.31 → 62.99`).
- **Contribution 2 — Mechanistic Diagnosis of 3 Neck Collapse Modes & Unified `VBSRF-FPN` Neck:**
  Measured directly across 5 trained `PlainFPN` and `HDC-Lite` checkpoints (`SHA`, `SHB`, `QNRF`):
  1. **`PlainFPN` Top-Down Amplitude Dominance:** Unnormalized `DSResidual` accumulation drives `||up(P8)|| / ||L4|| = 2.43–2.72×` (`5.9×–7.4×` energy), drowning `L4` (`HF(P4) = 1.6%–2.5%`) and collapsing `erank(P4) = 7.4–8.1 / 48`.
  2. **`PlainFPN` Narrow Empirical ERF & Weak FG/BG Separation on Multi-Scale Crowds:** `R50 = 35–44 px`, `QNRF FG/BG Fisher Sep = 0.518` (vs `0.646` in `HDC`), causing `PlainFPN` regressions on QNRF (`99.66`) and NWPU (`81.78 / 583.8`).
  3. **`HDC-Lite` Rank Collapse (`-29%`) & Rigid ERF Over-Smoothing on SHA:** Uniform `l16 + h1 + h2 + h3` (`||hdc||/||l16|| = 1.93×`) collapses `erank(P16)` from `10.4 → 7.4`, doubles `R50` (`35 → 74 px`), and flips block-error spatial correlation `err16_corr` from `-0.0072` to `+0.0065` (`+3.57` MAE on SHA).
  - **Proposed Neck — `VBSRFFPNNeck` (`rmr_core/necks/vb_rf_fpn.py`, `229,545` total params, `44.1 ms / 22.7 FPS` CPU 1T ORT `512×512`):**
    - **Mechanism 1 (`vb_fpn`, `+96` p):** Pre-fusion parameter-free GroupNorm variance equalization + WD-exempt 1D channel balance $\gamma_i$ (`1/sqrt(2)` variance-preserving blend).
    - **Mechanism 2 (`vb_rf_fpn`, `+4.1k` p):** Spatially-adaptive convex receptive-field Softmax router over 3 unit-variance branches (`d=0` local, `d=1`, `d=2→3` `TRF=399 px`) at `L16`, mathematically bounding `||f16_sel|| <= ||l16||`.

## 2. Gate-1 Falsifiable Go/No-Go Criteria (2-Stage Isolated Tests)
- **Test 1 (`vb_fpn` Mechanism 1 Only on SHA, `225,414` p vs `clean_sha` `57.31 / 58.40`):**
  - Verifies whether equalizing `||up8||/||l4||` (`2.43× → 1.0×`) improves `PlainFPN + DSIMR` MAE/EMA and increases `erank(P4)` & `HF(P4)`.
- **Test 2 (`vb_rf_fpn` Unified Architecture on SHA, SHB, QNRF, `229,545` p):**
  - **SHA:** Must beat `HDC-Lite` (`60.88 / 64.37`) cleanly and match/beat `PlainFPN` (`<= 57.5` Best, `<= 58.5` EMA) while preserving `erank(P16) >= 9.5` and `err16_corr <= 0`.
  - **QNRF:** Must beat `PlainFPN` (`99.66 / 106.07`) cleanly and match/beat `HDC-Lite` (`<= 96.5` Best).
  - **SHB:** Must match/beat `8.49 / 8.72` EMA without late-epoch collapse.
  - **Kill Criterion:** If `vb_rf_fpn` fails to resolve the SHA-vs-QNRF conflict under one single architecture, pivot to **Direction A** (pure plug-and-play `DSIMR` head across multiple standard backbones & 5 datasets).

## 3. Required Evidence Checklist
- [x] `DSIMR` vs `Standard Head (dw_subpixel)` SHA control (`-4.38/-4.78` MAE, `-10.05` RMSE) + $S_c \in \{2, 4, 16\}$ study.
- [x] Mechanistic neck forensic autopsy across 5 trained checkpoints (`PlainFPN` vs `HDC-Lite`).
- [x] `VBSRFFPNNeck` implementation, unit/invariant tests (`19/19`), ONNX opset-17 parity (`4.19e-09`), and CPU 1T ORT profiling (`44.1 ms`).
- [ ] **Gate-1:** `vbfpn_sha` (Test 1) + `vbrffpn_{sha,shb,qnrf}` (Test 2) + post-training mechanistic autopsy confirming collapse resolution.
- [ ] **Gate-2 (only if Gate-1 passes):** 3-seed SHA/SHB, full JHU/NWPU, `DSIMR` component ablations (`no_z_s`, `no_softmax`), and cross-backbone (`MobileNetV4-S050`, `ResNet-18`) plug-and-play proof.
