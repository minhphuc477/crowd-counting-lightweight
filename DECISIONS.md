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

## ADR-007: Critical `S100` Normalization Bug Fix, Bayesian L1 Undercounting Bias & `CSF-MR` Pause
- **Status:** Accepted (`2026-12-02`)
- **Root Cause #1 — `2.2×` Input Normalization Covariate Shift on All Prior `S100` Runs:**
  - Verified via `timm.models.get_pretrained_cfg`: `mobilenetv4_conv_small_050.e3000_r224_in1k` (`99k`) was pretrained with `inception` `(0.5, 0.5, 0.5)` normalization, whereas `mobilenetv4_conv_small.e2400_r224_in1k` (`S100`, all `225k–238k` runs) was pretrained with `imagenet` `(0.485, 0.456, 0.406) / (0.229, 0.224, 0.225)`.
  - Previously `rmr_core/transforms.py` forced `"inception"` whenever `"mobilenetv4" in bname`, silently shrinking input variance by `~4.8×` (`2.2×` std mismatch) into frozen-ish (`0.25×` LR) pretrained `conv_stem`/`bn1` layers, while `train_transform` padded small images with `(128, 128, 128)` instead of ImageNet neutral `(124, 116, 104)`.
  - **Fix:** Query `timm.models.get_pretrained_cfg(backbone_name)` via cached `_resolve_timm_norm_mode` in `rmr_core/transforms.py`, align `pad_color` in `rmr_core/data.py`, and write `norm_mode: imagenet` explicitly into all `clean_s100` configs.
  - **Backward-Compatibility Caveat:** Pre-fix `S100` checkpoints (trained with `inception`) must pass `data.norm_mode: inception` via `--config` if ever re-evaluated with `eval.py`.
- **Root Cause #2 — Systematic `-4.5%` to `-5.8%` Undercounting Bias on SHB / QNRF / NWPU:**
  - Verified from `eval_val/predictions.csv`: `gate0b_shb` (`pred/gt = 0.9550`, `255/316` negative, raw MAE `9.36` vs global-recalibrated `7.72`), `gate0_shb` (`0.9521`, `9.54 -> 8.10`, bias drifting `-6.22 @380 -> -9.52 @1500`), `gate0b_qnrf` (`0.9425`, `239/334` negative), `gate0b_nwpu` (`342/500` negative, bias `-55.97`).
  - **Mechanism:** Canonical Bayesian Loss (`lambda_bayesian = 1.0`) penalizes background mass $\hat{c}_{\text{bg}}$ one-sidedly while applying L1 on foreground points, shifting the Bayes-optimal point estimator strictly below `1.0` ($P(\hat{c}_i < 1) = (1+\alpha)/2 > 0.5$); on medium-count scenes (SHB), Anscombe's gradient ($1/\sqrt{y+c} \approx 0.14$) + `lambda_count_l1 = 0.02` is too weak to cancel this drift.
  - **1-Variable Control:** Added `clean_shb_s100_os16_plainfpn_l1cal_225k.yaml` (`lambda_count_l1: 0.10`, identical to `clean_shb_s100_os16_plainfpn_225k.yaml` in every other field).
- **Decision — Pause `CSF-MR` & Defer NWPU Until `clean_s100` Baselines Complete:**
  - Do **not** build `CSF-MR` on top of corrupted `S100` baselines or waste `~20h+` GPU runs on NWPU during rapid iteration.
  - Run the 4 fast `configs/benchmarks/clean_s100/*.yaml` controls first (`SHA`, `SHB`, `SHB+L1cal`, `QNRF`). Only after measuring the exact post-fix baselines and bias behavior will we decide whether `CSF-MR` or another targeted lever is warranted.

## ADR-008: `Recipe v2` — Fixing the `S100` `ep 200–400` Plateau & Unregularized Head Inflation
- **Status:** Accepted (`2026-12-03`)
- **Empirical Diagnosis (`5eb496b6`, `clean_s100` + `gate0`/`gate0b`):**
  1. `clean_sha` (`norm_mode=imagenet`) reached **`57.31 / 90.82`** at **ep `245`** (`170` epochs faster than `gate0_sha` `57.64 @415`, `-5.01` MAE ahead at ep `245`), then degraded to `59.86 @765`.
  2. `clean_shb_l1cal` (`lambda_count_l1=0.10`) confirmed our bias fix: **`9.19 / 15.15`** (`Bias=-2.49`, `pred/gt=0.9799`) at **ep `215`** vs `clean_shb` `9.83` (`Bias=-5.85`, `-0.64` MAE), then degraded to `9.92 @645` (`Bias=-6.00`).
  3. **Why every `S100` run peaks at ep `215–445` and then degrades:**
     - `epochs = 1500` (inherited from `98k S050`, which peaked at `810–1420`) still holds `lr_main` at **`84%–96%` of peak (`2.52e-4–2.88e-4`)** at ep `215–415`, so `S100` never receives cosine annealing in its generalization valley and instead memorizes the 300–400 training images (`train_count_l1` drops `24%–34%`).
     - `weight_decay = 1e-4` under decoupled `AdamW` produces `~0.03%` total weight shrinkage over `500` SHA epochs (effectively zero), allowing `||W_head||_2` to inflate **`+11.7%` to `+14.0%`** while `||W_bb||_2` moves only `+1.6%–3.0%`.
     - As head weights grow under Bayesian `c_hat_bg` pressure, `sparse` MAE and `GAME2` keep improving (`clean_sha` `GAME2: 82.43→81.25`), while unseen **`dense`** crowds drop below the sharpened Softplus threshold (`dense` MAE `+6.8` to `+12.5`, strictly negative `val_bias` drift).
- **Decision (`configs/benchmarks/recipe_v2/`):**
  - Replace the `1500`-epoch / `wd=1e-4` schedule for `S100` with **`Recipe v2`**: `epochs: 500` (SHA/SHB) / `600` (QNRF), `min_lr_ratio: 0.01`, `weight_decay: 0.01`, `norm_mode: imagenet`, keeping `lr: 0.0003`, `backbone_lr_scale: 0.25`, `ema_decay: 0.999` invariant (and `lambda_count_l1: 0.10` on SHB).
  - Add 1-variable ablation `v2_shb_s100_os16_plainfpn_l1cal_bg15_225k.yaml` (`bayesian_background_ratio: 0.15`, Ma et al. ICCV 2019 `76.8 px` margin vs `25.6 px`) to test large-head outer-rim background over-penalization on SHB.

## ADR-009: Falsification of `wd=0.01` on SHA & Root-Cause Fix of Two Bayesian Loss Defects (`189/189` Runs)
- **Status:** Accepted (`2026-12-03`, `e6f819bf`)
- **Empirical Falsification & Breakthrough (`EXPERIMENTS.tsv`):**
  1. **`wd=0.01 + 500ep` alone did NOT cure collapse (`v2_shb_l1cal` `bg=0.05`):** Still peaked at ep `170` (`9.38`) and collapsed `+1.57` to `10.95`.
  2. **`bg_ratio: 0.05 → 0.15` alone cured SHB collapse (`v2_shb_l1cal_bg15`):** All-time repo best SHB **`8.49 / 13.02`** Best (`@375`, `-0.89` MAE, `-2.33` RMSE) and **`8.72 / 13.29`** Final EMA (**`-2.23` MAE**), zero late-epoch `dense` collapse (`14.77→14.78`).
  3. **`wd=0.01` regressed SHA `>1000` extremes (`v2_sha`):** Beat `clean_sha` on `0–500` (`136/182` images) by `-1.13` to `-3.82` MAE and `GAME2` (`81.51` vs `82.34`), but regressed `+26.54` MAE on the `18` `>=1000` images (`155.93 → 182.47`). Literature audit (`Ma 2019`, `DM-Count`, `ZIP`, `P2PNet`, `APGCC`, `Zhao 2025`) confirms all use **`wd = 1e-4`**, never `1e-2`.
- **Mathematical Audit of `rmr_v3/losses/bayesian_fast.py` vs Ma et al. (ICCV 2019):**
  1. **`bayesian_background_ratio = 0.05` (`171/189` historical runs):** Exact forward simulation on `SHB IMG_12 (N=65)` yielded `4.77%` background leak (`c_sparse = 0.952`), matching empirical `pred/gt = 0.9521` to 3 digits; `bg=0.15` yields `0.00%` leak (`c_sparse = 1.000`).
  2. **`bayesian_adaptive_sigma = True` (`189/189` historical runs):** Violates Ma et al.'s fixed-$\sigma$ isotropic Voronoi bisector and omits $-\log(\sigma_n^2)$, causing wider sparse heads ($\sigma=8$) to steal **`14%–32%`** of dense head mass (`c_dense = 0.680–0.861`) and injecting **`4.5×–9.1×` higher spurious loss** on a perfect GT density map (`0.255` vs `0.028` per head = `351.6` fake loss on `SHA IMG_120 N=1379`).
  3. **Gradient & Path Parity Verified:** `bayesian_loss(..., adaptive_sigma=False, sigma=8.0, background_ratio=0.15)` matches naive Ma et al. ICCV19 reference to `3.58e-07` max gradient diff across both fast GEMM (`N<=512`) and chunked (`N>512`) paths.
- **Decision (`configs/benchmarks/bayes_fix/` — Test 1):**
  - Revert `weight_decay` to canonical **`1e-4`** (`min_lr_ratio: 0.05`) and run exact Ma et al. Bayesian+ (`bayesian_adaptive_sigma: false`, `bayesian_sigma: 8.0`, `bayesian_background_ratio: 0.15`) on **SHA** (`1000` ep), **SHB** (`500` ep, `l1=0.10`), and **QNRF** (`1000` ep).
  - Defer SHA `crop_size` (`256` vs `512` padding audit: `31%` SHA train `<512 px`, `98.3%` `<512 px` at `0.6×`) to **Test 2** after Test 1 completes so loss vs data factors stay strictly separated.

## ADR-010: Closure of `fixed σ=8.0` & Implementation of Unified `CSF-MR` (`229,302` p)
- **Status:** Accepted (`2026-12-03`, `ede15f5d`)
- **Falsification of `fixed σ=8.0` on Stride-2 (`bfix_sha`, `bfix_shb`, `bfix_qnrf`):**
  - Turning off `bayesian_adaptive_sigma` smeared Stride-2 dense peaks (`bfix_sha`: `65.96`, `+8.65` MAE, `GAME2 88.63`, `Bias +11.07`; `bfix_shb`: `9.31`, `+0.82` MAE). Meanwhile `clean_qnrf` (`adaptive_sigma=True, norm_mode=imagenet`) reached **`96.25 / 163.34`** (`GAME2 127.63`). Permanently locked `bayesian_adaptive_sigma: true` for Stride-2.
- **Architectural Implementation (`rmr_core/csf_mr_head.py`, `tests/test_csf_mr_arch.py`):**
  - Implemented `CSFMRSubpixelHead` with exact `0`-param-delta vs `Gate-0B` (`229,302` params), isolating `HDC [1,2,3]` (`TRF=399 px`) strictly inside the coarse Stride-16 mass & zero-support branch while keeping `PlainFPN P4` completely unblurred for Stride-2 `8×8` intra-block allocation (`ONNX opset-17 max_diff = 4.66e-09`, `35.2 ms / 28.4 FPS` CPU 1T ORT `512×512`).
- **Gate-1 Kill-Test (`configs/benchmarks/csf_mr/`):**
  - Evaluate 1 single unified `CSF-MR` architecture (`229,302` p) on **SHA**, **SHB**, and **QNRF**, plus the `Standard Head (dw_subpixel)` SHA control (`225,220` p) to quantify `DSIMR` vs `CSF-MR` gains cleanly.

## ADR-011: `DSIMR` Breakthrough Proof, Closure of `CSF-MR (S16)`, Mechanistic Neck Forensics & `VBSRF-FPN`
- **Status:** Accepted (`2026-12-03`, `346f3be9`)
- **Gate-1 Outcomes (`EXPERIMENTS.tsv` = `86` rows):**
  1. **`DSIMR` Head Proven (`abl_sha_stdhead` vs `clean_sha`):** `+98` params delivered **`-4.38` Best MAE / `-4.78` EMA MAE / `-10.05` EMA RMSE** (`61.69/63.18 → 57.31/58.40`), halving dense undercounting (`[500,1000): -21.7`, `>1000: -25.5` MAE).
  2. **`CSF-MR (S16)` Closed:** Failed SHA (`62.99`) and SHB (`9.66`) kill-tests. Forensic autopsy proved `CSF-MR` actually beat `PlainFPN+DSIMR` on local `s16/s8/s4` block L1 (`387.3` vs `400.7`), but uniform `HDC` induced positive spatial error correlation (`err16_corr: +0.0095` vs `-0.0072`) while copying Stride-2 `Softplus(-4.83)*64` distorted Stride-16 mass scaling.
- **Mechanistic Neck Forensics (5 Trained Checkpoints):**
  - `PlainFPN`: `||up(P8)||/||L4|| = 2.43–2.72×` (`5.9–7.4×` energy drowning), `HF(P4) = 1.6%–2.5%`, `erank(P4) = 7.4–8.1 / 48`, narrow `R50 = 35–44 px`, weak QNRF `P16` FG/BG sep (`0.518`).
  - `HDC-Lite`: `||hdc||/||l16|| = 1.93×` collapses `erank(P16)` by `-29%` (`10.4 → 7.4`) and doubles SHA `R50` (`35 → 74 px`).
- **Decision (Direction B — `VBSRFFPNNeck`, `rmr_core/necks/vb_rf_fpn.py`):**
  - Keep proven `DSIMR` head (`S_c=4`) and address all 3 neck collapse modes directly with two orthogonal toggles: `vb_fpn` (Mechanism 1: parameter-free `GN` variance equalization + WD-exempt 1D $\gamma_i$, `225,414` p, `40.3 ms` ORT) and `vb_rf_fpn` (Mechanism 1 + Mechanism 2: spatially-adaptive convex 3-branch RF Softmax router at `L16`, `229,545` p, `44.1 ms` ORT, `max_diff=4.19e-09`).
  - Run isolated Test 1 (`vbfpn_sha`) and unified Test 2 (`vbrffpn_{sha,shb,qnrf}`) under `configs/benchmarks/vb_rf_fpn/`.

## ADR-012: Closure of `VBSRF-FPN`, Full Data-Pipeline Forensic Fixes & `DecoupledDLKConcatNeck` (`dlk_concat_fpn`, `221,814` p)
- **Status:** Accepted (`2026-12-03`, `0ec3f7d4`)
- **Closure of `VBSRF-FPN` (`EXPERIMENTS.tsv` = `91` rows):**
  - `vbfpn_sha` (`60.60`, `+3.29` MAE), `vbrffpn_sha` (`62.97`, `+5.66` MAE), `vbrffpn_shb` (`9.00`), `vbrffpn_qnrf` (`105.83`). Feature audit proved `GroupNorm(C,C)` (= per-channel `InstanceNorm2d`) erased scene-level DC amplitude (`P4` inter-image `std` crushed `2.6–3.6×`).
- **Empirical Data-Pipeline Forensic Audit (Real SHA / SHB / QNRF Transforms):**
  1. **SHA:** `31.0%` native images `< 512 px`; `pad_small_images=True` + `crop=512` injected synthetic gray padding into **`43.0%`** of training crops (`P90 = 36.7%`, max `85.5%` area) and shifted train vs val `kNN-4` scale by `1.33×`. Switching to `crop=384, pad_small_images=False, crowd_aware_crop=False, scale=[0.75, 1.35], erasing=0.0, bg=0.08` gives `0.0%` padding and `1.17×` scale alignment.
  2. **QNRF:** `crowd_aware_crop=True` oversampled dense tiny-head corners (`train kNN-4 P50 = 17.1 px` vs `val 30.1 px`, **`1.76×` shift**), while `bg_ratio=0.05` (`12.8 px` radius) suppressed `30–76 px` foreground heads, causing `-38.9` to `-53.9` negative bias. Switching to `pad_small_images=False, crowd_aware_crop=False, scale=[0.75, 1.35], erasing=0.0, bg_ratio=0.15` (`38.4 px`, exact Ma19 `d=15%`) cuts scale shift to `1.44×` with `0.0%` padding.
  3. **SHB:** Keeps `crop=512, pad_small_images=False, scale=[0.7, 1.3], crowd_aware_crop=True, erasing=0.0, bg_ratio=0.15, l1=0.10` (`0.0%` padding, `~1.0×` scale alignment).
  4. **Consistent Training Protocol:** All compared runs share `norm_mode=imagenet`, `AdamW`, `lr=3e-4`, `backbone_lr_scale=0.25`, `wd=1e-4`, `min_lr_ratio=0.05`, `ema_decay=0.999`, `epochs=1000` (SHA/SHB/QNRF) so slower seeds are never truncated.
- **Architectural Selection (`rmr_core/necks/dlk_concat_fpn.py` — `dlk_concat_fpn`):**
  - Literature-grounded fusion combining **FFNet (2024, Table V)** parallel `Concat` (`L4[24ch] || up(L8[12ch]) || up(P16[12ch])`, so wide context never overwrites sharp `L4`) with **Zhao (2025, Table 2) / RepLK** contiguous dense `DW7×7 + DW7×7` context at `P16` (`TRF ≈ 382 px`, `0%` dilation gridding), gated by WD-exempt 1D zero-init `ctx_alpha` and using `BatchNorm2d` (folds into `Conv2d` in ONNX, preserves DC amplitude).
  - Measured CPU 1T `512×512` ORT benchmark: **`221,814` params** (`-3.5k` vs `PlainFPN`, `-9.8k` vs `HDC-Lite`), **`871.9 KB` ONNX**, **`82.8 ms` (`22.5%` faster than `PlainFPN 106.9 ms`, `27.4%` faster than `HDC-Lite 114.0 ms`)**, `ERF R50 = 46.1 px / R90 = 102.2 px`, `max_diff = 1.5e-08`.
