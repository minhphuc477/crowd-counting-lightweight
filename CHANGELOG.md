# CHANGELOG.md — RMR Crowd Counting Engineering Ledger

All dates, commits, and metrics below are grounded in `git log`, `EXPERIMENTS.tsv`, and verified evaluation outputs (`eval_val/summary.json`, `train_log.csv`).

---

## [2026-12-12] — NWPU HDC-Lite P4 / Head / Count-Loss Diagnostic Factorial
- **Added opt-in HDC-Lite P4 fusion modes (`rmr_core/necks/hdc.py`):**
  - `add` remains the default and preserves the existing `L4 + up(P8)` graph, parameters, and checkpoint keys.
  - `learned_gate` uses `L4 + alpha * up(P8)`, with `alpha = 2 * sigmoid(logit)` and `logit=0`; it starts function-identical to additive fusion and adds one trainable scalar.
  - `concat_project` concatenates `L4` and `up(P8)`, then projects `2w -> w` with `1x1 Conv + GroupNorm + SiLU` before `ref4`.
  - Added validated `model.hdc_p4_fusion_mode` routing through `RMRv3Config`, config schema, and HDC-Lite builder. Non-additive modes are rejected for other neck types.
- **Added a fresh NWPU seed-42 3 x 2 x 2 controlled diagnostic matrix** in `configs/diagnostics/nwpu_hdc_p4_factorial/`:
  - P4 fusion: `add`, `learned_gate`, `concat_project`.
  - Head: `dsimr_subpixel`, `dsimr_no_gate` (support gate removed; allocation retained).
  - Count-L1: `0.02`, `0.10`; the latter is an exploratory 5x sensitivity arm without prior NWPU validation.
  - All 12 YAMLs retain the same NWPU data, backbone, augmentation, optimizer, 800-epoch schedule, EMA, and evaluation settings. Each has a unique `runs_fixed/diagnostics/nwpu_hdc_p4_factorial/<run_id>` output directory.
  - The additive / DSIMR / `0.02` cell is duplicated into this isolated output namespace; the official `m1_nwpu_hdc_dsimr_s42.yaml` and the locked benchmark matrix remain unchanged. The existing additive DW-head config remains a reference control.
- **Documentation and traceability:** Added the diagnostic README with exact factor semantics, run commands, comparator paths, and analysis rules. Updated the stage-probe tap description so the pre-`ref4` feature is documented as the configured fusion output rather than always an unweighted sum.
- **Interpretation boundary:** These are diagnostic configurations, not results. No training was run and no metrics are claimed. Keep loss fixed when attributing neck/head effects; interpret the `0.10` arm separately as count-loss sensitivity. A single seed does not measure seed variance.

## [2026-12-03] — `DSIMR` Proof (`-4.78` EMA), Neck Collapse Forensics & `VBSRF-FPN` (`229.5k`)
- **Logged `346f3be9` Gate-1 runs (`EXPERIMENTS.tsv` = `86` rows, `DEAD_ENDS.md`, `ADR-011`):**
  - `abl_sha_s100_os16_plainfpn_stdhead_225k` (`225,220` p): `61.69 / 95.53` Best, `63.18 / 101.54` EMA (`Bias=-14.05/-15.81`) — proves `DSIMR` (`+98` p) delivers **`-4.38` Best / `-4.78` EMA / `-10.05` RMSE**.
  - Closed `CSF-MR (S16)` (`csfmr_sha`: `62.99 / 63.59`, `csfmr_shb`: `9.66 / 10.03`); autopsy exposed positive `err16_corr (+0.0095)` from uniform `HDC`.
- **Mechanistic Neck Forensics (5 trained checkpoints) & `VBSRFFPNNeck` (`rmr_core/necks/vb_rf_fpn.py`, `147` lines):**
  - Measured `PlainFPN` top-down amplitude dominance (`||up8||/||l4|| = 2.43–2.72×`, `HF(P4) = 1.6%–2.5%`, `erank(P4) = 7.4–8.1`), `PlainFPN` narrow `R50` (`35–44 px`), and `HDC-Lite` `-29%` `P16` rank collapse (`10.4 → 7.4`, `||hdc||/||l16|| = 1.93×`).
  - Implemented `VBSRFFPNNeck` with isolated `vb_fpn` (`225,414` p, `40.3 ms` ORT) and unified `vb_rf_fpn` (`229,545` p, `44.1 ms` ORT, ONNX opset-17 `max_diff = 4.19e-09`, `19/19` tests passing).
  - Updated `RESEARCH_CONTRACT.md` (Direction B) and added Test 1 & Test 2 configs under `configs/benchmarks/vb_rf_fpn/`.

## [2026-12-03] — Thesis Pivot & `CSF-MR` (`229,302` p, `35.2 ms` ORT CPU 1T) Implementation
- **Closed `bayes_fix` (`fixed σ=8.0`) & Logged `ede15f5d` (`EXPERIMENTS.tsv` = `83` rows, `DEAD_ENDS.md`):**
  - Verified `fixed σ=8.0` smeared Stride-2 supervision (`bfix_sha`: `65.96`, `+8.65` MAE, `GAME2 88.63`; `bfix_shb`: `9.31`, `+0.82` MAE); deleted `configs/benchmarks/bayes_fix/` and permanently recorded `adaptive_sigma=False` and `wd=0.01` on dense SHA/QNRF in `DEAD_ENDS.md`.
  - Logged `clean_sha` (**`57.31 / 90.82`** Best, `58.40` EMA) and `clean_qnrf` (**`96.25 / 163.34`**, `GAME2 127.63`).
- **Locked Unified `<250k` Contribution (`RESEARCH_CONTRACT.md` & `DECISIONS.md` `ADR-010`):**
  - Replaced stale `LFI-99k` contract with the unified **`CSF-MR`** thesis addressing the verified `PlainFPN` vs. `HDC` conflict across 5 benchmarks.
- **Implemented `CSFMRSubpixelHead` (`rmr_core/csf_mr_head.py`, `212` lines):**
  - Exact two-scale measure disintegration (`block_stride=16` / `8×8` sub-cell Softmax, `HDC [1,2,3]` strictly isolated to coarse Stride-16 mass & zero-support branch, crisp `PlainFPN P4` for intra-block Stride-2 allocation).
  - Exact `0`-param-delta vs `Gate-0B` (`229,302` vs `229,302` params), ONNX opset-17 export verified (`1.12 MB`, `max_diff = 4.66e-09`, **`35.2 ms / 28.4 FPS` CPU 1T ORT `512×512`**), `21/21` tests passing (`tests/test_csf_mr_arch.py`).
  - Added 4 Gate-1 configs under `configs/benchmarks/csf_mr/` (`SHA`, `SHB`, `QNRF`, + `Standard Head dw_subpixel` SHA ablation).

## [2026-12-03] — Bayesian Loss Mathematical Audit, `SHB 8.49` Breakthrough & `bayes_fix` Suite
- **Logged `recipe_v2` runs (`e6f819bf`, `EXPERIMENTS.tsv` = `79` rows, `ADR-009`):**
  - `v2_shb_s100_os16_plainfpn_l1cal_bg15_225k` (`bg_ratio=0.15`): **All-time repo best SHB `8.49 / 13.02`** Best (`@375`) and **`8.72 / 13.29`** Final EMA (`-0.89` Best MAE, `-2.33` RMSE, **`-2.23` Final EMA** vs `v2_shb_l1cal` `bg=0.05` `9.38 / 10.95`), completely eliminating late-epoch collapse.
  - `v2_sha_s100_os16_plainfpn_225k` (`wd=0.01`, `500ep`, `bg=0.05`): `58.38 / 93.08` Best, `59.62` EMA (`+1.07` vs `clean_sha` `57.31`), proving `wd=0.01` over-regularized `>=1000` dense crowds (`+26.54` MAE on `18` images despite `-1.1` to `-3.8` gains on `0–500`).
- **Mathematical Audit of `bayesian_fast.py` vs Ma et al. (ICCV 2019):**
  - Identified that `189/189` historical benchmark configs used unnormalized `bayesian_adaptive_sigma: true` (stealing `14%–32%` dense head mass & adding `4.5×–9.1×` fake loss on perfect density maps) and `171/189` used `bg_ratio: 0.05` (`4.77%` leak matching empirical `0.9521`).
  - Verified exact gradient & fast/chunked path parity (`max_grad_diff = 3.58e-07`) for `adaptive_sigma=False, sigma=8.0, bg_ratio=0.15`.
- **Added `configs/benchmarks/bayes_fix/` (`Test 1`, canonical `wd=1e-4`, exact Ma et al. Bayesian+):**
  - `bfix_sha_s100_os16_plainfpn_225k.yaml` (`1000` ep), `bfix_shb_s100_os16_plainfpn_l1cal_225k.yaml` (`500` ep, `l1=0.10`), `bfix_qnrf_s100_os16_hdc_229k.yaml` (`1000` ep).

## [2026-12-03] — `clean_s100` Plateau Diagnosis & `Recipe v2` (`500/600` ep + `wd=0.01`)
- **Diagnosed `S100` `ep 200–400` plateau & dense negative-bias drift (`5eb496b6`, `ADR-008`):**
  - `clean_sha` hit **`57.31 / 90.82`** (`@245`, `170` ep faster than `gate0_sha` `57.64 @415`) and `clean_shb_l1cal` hit **`9.19 / 15.15`** (`@215`, `-0.64` MAE vs `clean_shb` `9.83`, bias `-5.85 → -2.49`).
  - Checkpoint weight-norm + per-bin analysis proved `epochs=1500` held LR at `84%–96%` of peak at the generalization minimum while `wd=1e-4` allowed `||W_head||_2` to inflate `+11.7%–14.0%`, sharpening Softplus thresholds (improving `sparse`/`GAME2` while degrading unseen `dense` crowds `+6.8–12.5` and driving negative bias).
- **Added `configs/benchmarks/recipe_v2/` (`4` fast configs):**
  - `v2_sha_s100_os16_plainfpn_225k.yaml` (`500` ep, `wd=0.01`, `min_lr_ratio=0.01`).
  - `v2_shb_s100_os16_plainfpn_l1cal_225k.yaml` (`500` ep, `wd=0.01`, `min_lr_ratio=0.01`, `l1=0.10`).
  - `v2_shb_s100_os16_plainfpn_l1cal_bg15_225k.yaml` (1-var `bayesian_background_ratio=0.15` ablation).
  - `v2_qnrf_s100_os16_hdc_229k.yaml` (`600` ep, `wd=0.01`, `min_lr_ratio=0.01`).

## [2026-12-02] — Gate-0 / Gate-0B 10-Run Audit & Critical `S100` ImageNet Normalization Fix
- **Logged all 10 `Gate-0` (`OS=16 PlainFPN`, `225,318` p) and `Gate-0B` (`OS=16 HDC [1,2,3]`, `229,302` p) runs (`47e28756`, `EXPERIMENTS.tsv` = `76` rows):**
  - `gate0_sha`: **`57.64 / 91.21`** Best, `59.38 / 95.79` EMA (`bias=+0.12`, `58.3 ms` CPU 1T `512×512`) — beats `OS=8` `S100` (`60.03±2.17 / 60.91±1.43`, `72.2 ms`) at `0` extra params and `19%` lower latency.
  - `gate0b_nwpu`: **`73.05 / 428.29`** Best, **`73.51 / 418.21`** EMA (`zero(35)=12.37`) — `-8.73` Best / `-8.74` EMA MAE vs `gate0_nwpu` (`81.78 / 82.25`).
  - `gate0b_qnrf`: `97.25 / 167.91` Best, `102.72 / 174.64` EMA (`GAME2 128.66 / 128.12`), still behind `LFI-Lite 99k` (`94.67 / 98.57`).
  - `gate0_shb` / `gate0b_shb`: `9.54 / 11.58` EMA and `9.36 / 10.93` EMA — diagnosed systematic `-4.5%` to `-4.8%` negative count bias (`ratio=0.952–0.955`, `81%` negative predictions; global scalar recalibration alone drops `9.36 -> 7.72` and `9.54 -> 8.10`).
- **Critical Pretraining Normalization Bug Fixed (`rmr_core/transforms.py`, `rmr_core/data.py`):**
  - `timm.models.get_pretrained_cfg` revealed `mobilenetv4_conv_small_050.e3000_r224_in1k` uses `inception` (`0.5/0.5`), whereas `mobilenetv4_conv_small.e2400_r224_in1k` (`S100`) and `mobilenetv4_conv_medium.e500_r256_in1k` use `imagenet` (`mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)` — `2.2×` smaller std).
  - Replaced substring heuristic `"mobilenetv4" in bname` in `resolve_backbone_norm_mode` with cached `_resolve_timm_norm_mode` querying `timm` pretrained cfg directly, and aligned `train_transform` small-image padding color (`(124, 116, 104)` for ImageNet vs `(128, 128, 128)` for Inception).
  - Added regression assertions in `tests/core/test_audit_fixes_p0_p1_p3.py` (`23/23` passed).
- **Clean Controlled Re-Baseline Configs (`configs/benchmarks/clean_s100/`):**
  - Added 4 fast 1-variable configs (`SHA`, `SHB`, `SHB + lambda_count_l1=0.10`, `QNRF`; no NWPU during iteration) with explicit `data.norm_mode: imagenet`.

## [2026-12-01] — Knowledge Graph, Literature Mirror & 5-Dataset Diagnosis (`7503e7fb` → `4a2b2d48`)
- **Graphify & Token-Economy Governance (`4a2b2d48`):**
  - Updated `.graphifyignore` (`Paper/`, `paper/`, `markdown/`, `figures/`) and rebuilt `graphify-out/` (`115,930` nodes, `124,338` edges, `4,463` communities across `1,448` code/config/doc files).
  - Added **Graphify-First Navigation** rule to `AGENTS.md`.
- **Paper Corpus & Benchmark Table (`27d923fe`):**
  - Consolidated and deduplicated sandbox PDFs (`+7` added, `16` duplicates removed), achieving strict 1-to-1 symmetry across all 6 mirrored categories (`48/48` PDFs ↔ Markdowns, `1,183` extracted figures) in `Paper/` and `markdown/`.
  - Expanded `markdown/paper_results.csv` to `68` rows (`25` columns, `0` schema errors).
- **QNRF S100 Baseline Logged (`7373c757` → `7503e7fb`):**
  - `baseline_qnrf_s100_os8_plainfpn_224k` (`225,318` params): `102.35 / 170.39` Best (`@470/1000`), `107.27 / 188.74` Final EMA (`@1000`), `GAME2 129.18 / 131.29`, `Bias = -53.92`, `>1k` MAE `253.3 (-108.0)`, `>3k` MAE `334.4 (-211.4)`. Confirmed `S100 b2[:4] dilated_os8` regresses on QNRF and SHB relative to `OS=16` (`94.67 / 98.57` on `exp_qnrf_lfi_dsimr_99k`).

## [2026-11-29] — S100 Multi-Seed Benchmarks & `PGR-Neck` Falsification (`32277457` → `5ef8c17f`)
- **S100 (`MobileNetV4-S100 b2[:4] + dilated_os8 + PlainFPN + DSIMR`, `225,318` params, `0%` KD):**
  - **SHA (3 seeds: 42, 123, 2025):** Best **`60.03 ± 2.17 / 96.36 ± 1.85`**, Final EMA **`60.91 ± 1.43 / 96.92 ± 2.24`**, `GAME2 80.87 / 80.51`, `CPU 1T 512×512 = 72.2 ms`.
  - **SHB (3 seeds: 42, 123, 2025):** Best `10.09 ± 1.02 / 15.20 ± 1.47`, Final EMA `11.75 ± 0.97 / 17.20 ± 1.61` — early overfitting (`@350`, `@90`, `@880`) and negative bias (`-5.77` to `-8.22`).
- **`PGR-Neck` Isolations (`Test D`, SHA):**
  - `testD_sha_s100_os8_pgrmean_dsimr_235k`: `60.52 / 93.86` Best, `64.92 / 106.90` EMA (`+5.65` EMA regression vs `Baseline S100`).
  - `testD_sha_s100_os8_pgrfull_dsimr_237k`: `59.30 / 96.52` Best, `61.29 / 98.77` EMA (`bias = -19.04`). Both discarded.
- **`PlainFPN-Lite` (`97,814` params, `OS=16`, SHA 3-seed completion):**
  - Resumed `s123` to `1500/1500` (`63.83 / 99.22` Best, `64.45 / 99.97` EMA), yielding 3-seed `66.15 ± 2.85` Best / `67.14 ± 2.59` EMA.

## [2026-11-28] — `PGR-Neck` & `LER-Head` Suite (`5fc1c8c7`)
- **Falsified `LER-Head` & `PGR-LER` (`Test A`, `Test C1`, `Test C2`):**
  - `Test A` (`98k`): `66.94` Best / `67.45` EMA (`+4.75` MAE regression vs `Exp1B`).
  - `Test C1` (`104k`, 3-seed SHA): `65.33 ± 0.72` Best / `66.17 ± 1.17` EMA, `Bias = -17.38` to `-22.58`; SHB `11.15 / 11.82` EMA; QNRF `96.95 / 98.50` EMA (`Bias = -42.75`, `>1k bias = -80.6`).
  - `Test C2` (`238k`, SHA): improved `GAME2` to `77.47 / 77.90`, but `>1k` bias collapsed to `-118.3`.
- **Falsified `os8_hdc(1,2,3)` (`Test B0`, `98k`):** `64.52` Best / `67.37` EMA (worse than uniform `d=2` in `Exp1B`).

## [2026-11-25 – 2026-11-27] — Sub-100k Architecture v2 & Fair Controls (`c12cb699`, `fb91e802`, `261020c7`)
- **`Exp1B` (`dilated_os8 + PlainFPN + DSIMR`, `97,814` params, `43.9 ms` CPU 1T `512×512`):**
  - Best sub-100k SHA architecture (`3-seed`: **`63.61 ± 1.33`** Best / **`65.30 ± 1.22`** EMA, `GAME2 88.04 / 88.66`).
- **Falsified Architecture v2 Levers:**
  - `split_s8_s16` (`exp1a`: `66.43 / 67.57`), `S2D C2 phase` (`exp2`: `65.44 / 68.17`), `Support-BCE` (`exp3`: `69.07 / 71.75`), `SC-LFI` (`98.5k`, 3-seed `67.10 ± 0.85 / 68.53 ± 1.97`), and `dilated_os8 + LFI-Lite` (`exp6`, 3-seed `64.58 ± 0.76 / 65.65 ± 1.41`).

## [2026-11-18 – 2026-11-24] — Canonical Loss, Fair Baselines & Multi-Dataset Baselines (`7596b2a1`, `5418c31`)
- **Dropped `Radon-OT` (`7596b2a1`):** `Radon-OT(0.85)` regressed SHA to `70.20 / 70.92` EMA (`+7.12` MAE vs Pure Bayesian `1.0` + Anscombe `1.0` + L1 `0.02`: `63.08 / 63.52`).
- **Baseline `LFI-Lite + DSIMR` (`99,766` params, `OS=16`) across 5 datasets:**
  - SHA (3-seed): `64.78 ± 2.32` Best / `66.18 ± 4.15` EMA.
  - SHB: `9.32 / 13.97` Best, `9.62 / 14.64` EMA.
  - UCF-QNRF (`ep 844/1000`): `94.67 / 164.51` Best, `98.57 / 175.47` EMA.
  - JHU-CROWD++ (val): `58.44 / 227.48` Best, `64.44 / 262.23` EMA (legacy test: `79.15 / 309.18`, `3000+` `-30.3%`, `Zero MAE = 70.45`).
  - NWPU-Crowd (val `ep 454`): `82.54 / 523.20` Best, `86.36 / 566.24` EMA (legacy test/val: `3000+ RelBias = -32.9%`, `Zero MAE = 9.72`).
