# DECISIONS.md — Architecture Decision Records (ADRs) & 5-Dataset Experimental Plan

Every decision below is grounded in `EXPERIMENTS.tsv`, `markdown/paper_results.csv`, `DEAD_ENDS.md`, and exact `timm` receptive-field measurements.

---

## ADR-001: Canonical Loss & Training Invariants
- **Status:** Accepted (`7596b2a1`, `9900a3be`)
- **Decision:** Keep **Pure Bayesian (`1.0`) + Anscombe Count (`1.0`) + Count L1 (`0.02`)**, `lr = 0.0003`, `backbone_lr_scale = 0.25`, `ema_decay = 0.999`.
- **Rationale:** `Radon-OT` caused `+7.12` MAE regression on SHA; `Support-BCE` caused `+3.78` MAE regression; pure `nb` starves `3000+` scenes via `1/y` gradient decay.

## ADR-002: Closure of `PGR-Neck` and `LER-Head`
- **Status:** Closed / Rejected (`5fc1c8c7`, `32277457`)
- **Decision:** Permanently discard `PGRFPNNeck` (`mean` and `mean_max`) and `LERSubpixelHead`.
- **Rationale:** Even isolated from `LER-Head`, `PGR-Neck` regressed `S100 + DSIMR` on SHA (`testD_pgrmean`: `64.92` EMA; `testD_pgrfull`: `61.29` EMA, `bias = -19.04` vs Baseline S100 `59.27` EMA). `LER-Head` consistently caused severe dense undercounting (`>1k` bias `-80.6` on QNRF, `-118.3` on SHA).

## ADR-003: Root-Cause Diagnosis of the 5-Dataset Scale-Aliasing & Zero-Support Paradox
- **Status:** Verified Diagnosis (`7373c757`)
- **Measured `timm` Theoretical Receptive Field (TRF):**
  - `C4` (`b0[0]`): `TRF = 7 px`, stride `4`.
  - `C8` (`b1[0]`): `TRF = 15 px`, stride `8`.
  - `STD_6` (`S050 98k`, `OS=16`): `TRF = 239 px`.
  - `OS8_6` (`Exp1B 98k`, `OS=8`): `TRF = 239 px`, stride `8`.
  - `OS8_4` (`S100 b2[:4] 225k`, `OS=8`): `TRF = 175 px` (Effective RF `~60–85 px`), **Stage 3 (`OS=32`) completely removed**.
- **Consequence Across All 5 Datasets:**
  1. **SHA (`60.03±2.17` Best / `60.91±1.43` EMA):** Tiny crowded heads fit inside `175 px` TRF $\rightarrow$ `OS=8` helps (`-6.1` MAE vs `PlainFPN_std`).
  2. **SHB (`10.09±1.02` Best / `11.75±0.97` EMA vs `9.32/9.62` on `LFI-Lite OS=16`):** Larger foreground heads exceed `ERF`, causing early best epochs (`@350`, `@90`, `@880`) and late-epoch overfitting (`+1.66` EMA drift).
  3. **UCF-QNRF (`102.35` Best / `107.27` EMA vs `94.67/98.57` on `LFI-Lite OS=16`):** `max_size=2048` + large close-up heads + `3000+` crowds cause severe negative bias (`-53.92` overall, `-108.0` on `>1k`, `-211.4` on `>3k`).
  4. **JHU-CROWD++ & NWPU-Crowd (missing for `S100`, tested on `99k OS=16`):** `99k OS=16` exhibits **Zero-crowd background fog** (`JHU Zero MAE = 70.45`, `NWPU Zero MAE = 9.72`) alongside **`3000+` dense undercounting** (`JHU -30.3%`, `NWPU -32.9%`).

## ADR-004: SHA MAE ~50 Capacity & Scaling-Law Reality Check
- **Status:** Verified Literature Audit
- **Evidence (`markdown/paper_results.csv`):**
  - **0% KD `<300k`:** No published model reaches SHA `<= 55` (`Zhao et al. 2025` `149k`: `63.4`; `STRmt` `240k`: `64.7`; our `S100 OS=8` `225k`: `60.03±2.17` / `57.53` s42).
  - **Same-framework scaling (`ZIP`, arXiv 2025):** `0.81M` (`71.1`) $\rightarrow$ `3.36M` (`58.8`) $\rightarrow$ `10.64M` (`56.3`) $\rightarrow$ `33.72M` (`55.1`) $\rightarrow$ `105.6M` (`47.8`).
  - **KD `<300k` (`HybridCount-S`, PR 2026, `220k`):** Reports `52.25` SHA with a `24M` ViT+GAT+Depth teacher, but its `0%-KD` ablation collapses to `74.80` (and its JHU `17.85` MAE indicates non-standard evaluation vs SOTA `49–54`). Classic KD (`SKT`, `ReviewKD`, `DKD`, `WKD`) is capped by teacher ceilings (`BL 62.8`, `CSRNet 68.2`).
- **Implication:** With `0% KD` and `<300k` params, **SHA `54–57`** (combined with non-regressing SHB/QNRF/NWPU/JHU) is a realistic, falsifiable target; reaching **`50–54`** under `<300k` almost certainly requires **High-Ceiling KD (`48.8–52.5` teacher)** in addition to fixing the architecture.

## ADR-005: Anti-Frankenstein Principle & Proposed Original Contribution (`CSF-MR`)
- **Status:** Proposed Design (Pending Gate-0 Baseline Control & Prior-Art Check)
- **Rejection of Frankensteining:** We explicitly reject bolting together borrowed blocks (`EBC + Window Attn + RepViT + Mamba`).
- **Core Architectural Problem:** Existing density heads (`DSIMR`) couple **total mass / zero-support estimation** (which requires wide perspective/background context `OS=16/32`, `TRF >= 450 px`, and sparse background suppression) with **fine spatial peak placement** (which requires Nyquist `OS=8 -> OS=2` resolution) inside a single local representation.
- **Proposed Original Mechanism — Conservative Scale-Factorized Measure Recovery (`CSF-MR`) via Measure Disintegration:**
  - Formalize crowd density $\mu$ on pixel grid $\Omega$ via exact measure disintegration over coarse blocks $B_k$ (stride $S_c = 16$ or $8$) and fine sub-cells $v \in B_k$ (stride $S_f = 2$):
    $$\hat{y}(v) = \underbrace{M_k(x_{\text{coarse}})}_{\text{Coarse Mass \& Zero-Support }(OS=16/32)} \cdot \underbrace{\frac{\exp(a_{\text{fine}}(v))}{\sum_{u \in B_k} \exp(a_{\text{fine}}(u))}}_{\text{Exact Mass-Conserving Fine Allocation }(OS=8 \to OS=2)}$$
  - **Why this is NOT Frankensteining and NOT `PGR`/`LER`:**
    1. **Exact Conservation:** $\sum_{v \in B_k} \hat{y}(v) \equiv M_k$ identically by construction (no uncalibrated residual drift).
    2. **Coarse Branch (`OS=16` / `OS=32`):** Sees wide receptive field (`TRF >= 450 px` via full `b2` + coarse stage) to separate zero-crowd background fog (`NWPU/JHU Zero`) and estimate large-head / `3000+` total mass without high-res `O(T^2)` cost.
    3. **Fine Branch (`OS=8 -> OS=2`):** Predicts strictly *relative* intra-block allocation logits $a_{\text{fine}}(v)$ — never burdened with absolute global count or background suppression.
- **Explicit Failure Modes to Monitor:**
  1. **Block-boundary seam artifacts:** Hard non-overlapping block Softmax can split a head straddling two blocks $B_k, B_{k'}$ (check `GAME2/GAME3` and visual density maps; mitigate if needed via overlapping/shifted window or strided sub-cell partition only if `GAME` degrades).
  2. **Coarse-branch capacity/RF confounder:** Must isolate `OS=16` RF gain (`Gate-0`) before attributing any gain to `CSF-MR`.
- **Prior-Art & Novelty Audit (Verified 2026-12-01):**
  - **Crowd/Object Counting Verdict (`NOVEL_IN_CROWD_COUNTING`):** 0 exact matches across 2017–2026 literature (`DualCount` 2026 uses soft L2 per-instance mass loss on detected points; `PMRL` TCSVT 2023 uses loss-only multi-res zero-sum residuals; `ZIP` 2025 / `CLIP-EBC` apply Softmax over scalar count bins at one coarse stride; `S-DCNet` uses non-conservative convex replacement; `HMoDE`/`STEERER` normalize across experts/channels; `CARAFE`/`FADE`/`SAPA` use gather-normalized feature upsampling vs CSF-MR scatter/block mass conservation).
  - **Cross-Domain Precedent (`PARTIAL_OVERLAP` — Mandatory Citation):** **Harder et al. (JMLR 2023 / arXiv:2208.05424)** introduced the Softmax Conservation Layer (`SmCL`) for climate downscaling (0 crowd counting citations), where coarse block totals $h_j(X)$ are *known observed low-res physical inputs*. CSF-MR differentiates explicitly by jointly learning both latent coarse mass/zero-support $M_k(x_{\text{coarse}})$ and fine Nyquist intra-block allocation $p_{\text{fine}}(v \mid B_k)$ from RGB imagery under opposing receptive-field biases (`<300k` params).

## ADR-006: Phased Falsifiable 5-Dataset Experimental Plan
- **Verified Architecture Code Audit (`2026-12-01`):**
  - Inspected `rmr_core/backbones.py`, `rmr_core/necks/{additive,hdc,blocks}.py`, `rmr_core/{heads,density_activation,count_loss}.py`, `rmr_v3/model/{architecture,builder}.py`, `rmr_v3/losses/{orchestration,allocation,point_supervision,bayesian_fast}.py`, and `rmr_v3/optim/builder.py`; `pytest -q tests/test_arch_v2_levers.py tests/test_pgr_ler_arch.py tests/test_canonical_architecture.py` passed (`41/41`).
  - **0 silent math bugs** in active canonical/S100 paths (`DSIMR` Step-0 parity `m0/4`, `PixelShuffle(2)` mass-preserving `4*softmax`, padding/crop alignment for `OS=8` vs `OS=16`, Bayesian loss float32 empty-scene `total_pred`, AdamW WD exemptions).
  - **Key structural findings:** (1) `S100 b2[:4]` `OS=16` (`STD_4`, `TRF=175 px` backbone / `207 px` w/ `PlainFPN`) vs `OS=8` (`OS8_4`, `175 px`) motivates adding `Gate-0B` (`Sequential HDC [1,2,3]` on `P16`, `TRF=399 px`, `229,302` p) across all 5 datasets (`Kill-Test K5`); (2) `FineMeasureHead(dsimr_mode=True)` already implements a `2×2` Stride-4→2 Softmax partition, so `CSF-MR` is a clean mathematical generalization to Stride-16/8→2.
- **Gate-0 & Gate-0B (5-Dataset RF Isolation Controls, no new code):**
  - **`Gate-0` (`S100 b2[:4] standard OS=16 + PlainFPN + DSIMR`, `225,318` p, `58.3 ms` CPU 1T `512×512`):** Exact 0-param-delta control across SHA, SHB, QNRF, JHU, NWPU (`configs/benchmarks/gate0_rf/gate0_*.yaml`).
  - **`Gate-0B` (`S100 b2[:4] standard OS=16 + Sequential HDC [1,2,3] + DSIMR`, `229,302` p, `TRF=399 px`, `55.1 ms` CPU 1T `512×512`):** Tests whether wide-RF `P16` context alone resolves SHB/QNRF/JHU/NWPU regressions (`configs/benchmarks/gate0_rf/gate0b_*.yaml`).
- **Gate-1 (`CSF-MR` Prototype & Ablations on SHA, SHB, QNRF — `<= 300k`, `0%` KD):**
  - Compare `Dual-RF Backbone + PlainFPN + DSIMR` (flat baseline, same params/RF) vs. `Dual-RF Backbone + CSF-MR` (measure disintegration) on SHA (3 seeds), SHB, QNRF.
  - **Kill criterion:** If `CSF-MR` does not beat the matched-RF flat `DSIMR` control on `Final EMA MAE` and `GAME2` across at least 2/3 datasets while keeping `CPU 1T 512x512 <= 85 ms`, discard `CSF-MR`.
- **Gate-2 (Full 5-Dataset Stress Test — JHU-CROWD++ & NWPU-Crowd):**
  - Evaluate the Gate-1 winner on **JHU-CROWD++** (val & test) and **NWPU-Crowd** (val & online test), explicitly auditing `Zero` MAE (background fog), `3000+` RelBias, `NAE`, `GAME0–3`, and `CPU 1T / ORT FPS`.
- **Gate-3 (Optional High-Ceiling KD for SHA `50–52` Target):**
  - Only after Gate-1/Gate-2 establish a strong `<300k` `0%-KD` student (`0%` architectural bloat), test **Measure-Factorized KD** from a `48.8–52.5` MAE teacher (`APGCC` / `PET` / `CLIP-EBC`) by distilling coarse block mass $M_k^{\text{teacher}}$ and fine intra-block distribution separately, reporting `0%-KD` vs `+KD` side by side with full transparency.
