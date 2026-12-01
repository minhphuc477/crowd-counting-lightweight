# CHANGELOG.md — RMR Crowd Counting Engineering Ledger

All dates, commits, and metrics below are grounded in `git log`, `EXPERIMENTS.tsv`, and verified evaluation outputs (`eval_val/summary.json`, `train_log.csv`).

---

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
