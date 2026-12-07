# Complete DSIMR Experimental Results (`41 / 41` Runs + Diagnostics + Efficiency)

Machine-readable master table: [DSIMR_EXPERIMENTAL_RESULTS.csv](DSIMR_EXPERIMENTAL_RESULTS.csv).  
All runs use one unified protocol (`eval_every=5`, `AdamW lr=3e-4`, `backbone_lr_scale=0.25`, `wd=1e-4`, `ema=0.999`, `amp=true`, no TTA).

---

## 1. M1 — Controlled 1-Variable Benchmark Across 5 Datasets (`seed=42`)

| Dataset (Eval Split) | Backbone + Neck (`Params`) | `Std` (`dw_subpixel`) MAE / RMSE / GAME2 | **`DSIMR` (`+98`p)** MAE / RMSE / GAME2 | Δ MAE / Δ RMSE / Δ GAME2 |
|---|---|---:|---:|---:|
| **ShanghaiTech A** (`test`, 182) | `MNV4-S + PlainFPN` (`225k`) | 61.59 / 99.23 / 81.15 | **59.98 / 94.19 / 80.73** | **`-1.61` / `-5.04` / `-0.42`** |
| **ShanghaiTech B** (`test`, 316) | `MNV4-S + PlainFPN` (`225k`) | 8.07 / 12.68 / 15.59 | **7.94 / 12.48 / 15.43** | **`-0.13` / `-0.20` / `-0.16`** |
| **UCF-QNRF** (`test`, 334) | `MNV4-S + HDC-Lite` (`229k`) | 94.91 / 168.55 / 124.99 | **93.80 / 158.79 / 124.31** | **`-1.11` / `-9.76` / `-0.68`** |
| **JHU-Crowd++** (`test`, 1,600) | `MNV4-S + PlainFPN` (`225k`) | 71.95 / 307.75 / 95.78 | **69.90 / 287.22 / 94.82** | **`-2.05` / `-20.53` / `-0.96`** |
| **JHU-Crowd++** (`val`, 500) | `MNV4-S + PlainFPN` (`225k`) | 61.10 / **225.38** / 82.49 | **58.06** / 242.30 / **80.64** | **`-3.04`** / +16.92 / **`-1.85`** |
| **NWPU-Crowd** (`val`, 500) | `MNV4-S + HDC-Lite` (`229k`) | **79.89 / 590.39 / 94.49** | 80.61 / 605.17 / 95.73 | +0.72 / +14.78 / +1.24 *(Zero-scene: **`8.34`** vs `9.88`)* |

---

## 2. M2 — Multi-Seed Statistical Rigor (`seeds = 42, 123, 2025`, `MNV4-S + PlainFPN`)

| Dataset (Split) | Metric | `Std` (`mean ± std`) | **`DSIMR`** (`mean ± std`) | Paired Δ (`t`-stat) | Win Rate (Seeds) |
|---|---|---|---|---|---:|
| **SHA** (`test`) | MAE | `60.22 ± 1.72` | **`59.69 ± 2.26`** *(best `57.31`)* | `-0.53` (`-0.67`) | 2 / 3 |
| **SHA** (`test`) | RMSE | `96.41 ± 4.45` | **`95.75 ± 4.90`** *(best `91.82`)* | `-0.66` (`-0.29`) | 1 / 3 |
| **SHB** (`test`) | MAE | `8.59 ± 0.46` | **`8.50 ± 0.50`** *(best `7.94`)* | `-0.09` (`-0.69`) | 2 / 3 |
| **SHB** (`test`) | RMSE | `13.70 ± 0.94` | **`13.02 ± 0.50`** *(best `12.48`)* | **`-0.68`** (`-1.81`) | **3 / 3** |
| **JHU** (`test`) | MAE | `72.82 ± 1.14` | **`71.16 ± 1.25`** *(best `69.90`)* | **`-1.66`** (`-1.90`) | 2 / 3 *(tie `72.40` vs `72.39`)* |
| **JHU** (`test`) | RMSE | `307.20 ± 6.43` | **`293.18 ± 5.29`** *(best `287.22`)* | **`-14.02`** (**`-3.14`**) | **3 / 3** |
| **JHU** (`val`) | MAE | `60.40 ± 2.32` | **`58.90 ± 0.74`** *(best `58.06`)* | `-1.50` (`-0.97`) | 2 / 3 *(3.1× lower std)* |

---

## 3. M3 — Plug-and-Play Scaling Across Architectures (`0.098M → 20.11M`)

| Benchmark | Architecture (`Params`) | `Std` MAE / RMSE / G2 | **`DSIMR`** MAE / RMSE / G2 | Δ MAE / Δ RMSE |
|---|---|---:|---:|---:|
| **JHU-test** (`1,600`) | `MNV4-S + PlainFPN` (`0.225M`) | 71.95 / 307.75 / 95.78 | **69.90 / 287.22 / 94.82** | **`-2.05` / `-20.53`** |
| **JHU-test** (`1,600`) | `MNV4-S + HDC-Lite` (`0.229M`) | 71.48 / **282.85** / 96.00 | **69.46** / 298.83 / **94.65** | **`-2.02`** / +15.98 |
| **JHU-test** (`1,600`) | `ResNet-18 + PlainFPN` (`2.82M`) | 75.79 / 320.33 / 97.59 | **70.88 / 291.79 / 94.38** | **`-4.91` / `-28.54`** |
| **JHU-test** (`1,600`) | `VGG-19-BN + PlainFPN` (`20.11M`) | **63.32 / 279.23 / 85.41** | 64.38 / 280.11 / 86.64 | +1.06 / +0.88 *(Val: **51.21** vs 51.30)* |
| **SHA-test** (`182`) | `MNV4-S-0.5x + PlainFPN` (`0.098M`) | **63.94** / 104.66 / **88.74** | 65.29 / **102.53** / 91.00 | +1.35 / **`-2.13`** |
| **SHA-test** (`182`) | `MNV4-S + HDC-Lite` (`0.229M`) | **60.24 / 91.74** / 82.04 | 60.76 / 97.77 / **81.94** | +0.52 / +6.03 |

---

## 4. M4 & M5 — Component, Granularity & Capacity-Control Ablations on `JHU-Crowd++`

| Variant (`MNV4-S + PlainFPN`, `seed=42`) | Params | `jhu_val` MAE | **`jhu_test` MAE** | **`jhu_test` RMSE** | **`jhu_test` GAME2** | `jhu_test` Bias |
|---|---:|---:|---:|---:|---:|---:|
| **`DSIMR` Full ($S_c=4$)** | **225,318** | **58.06** | **69.90** | **287.22** | **94.82** | -30.74 |
| `w/o Gate` ($\sigma(z_s)\equiv 1$) | 225,270 | 60.39 | 70.21 | 291.26 | 96.08 | **-27.63** |
| `w/o Softmax₄` *(coupled $\sigma \times \phi$, ZIP-like)* | 225,270 | 59.07 | 71.05 | 305.84 | 96.00 | -32.08 |
| `w/o Adapt Scale` (`density_adaptive_scale=false`) | 225,318 | 59.73 | 71.39 | 300.92 | 96.89 | -33.12 |
| `Std` (`dw_subpixel`, $S_c=2$) | 225,220 | 61.10 | 71.95 | 307.75 | 95.78 | -35.33 |
| **`Std-k5` (`kernel=5` capacity control)** | **228,292** | 63.02 | 72.98 | 310.77 | 97.30 | -40.96 |
| `CSF-MR` ($S_c=16$) | 229,302 | 62.66 | 75.42 | 307.21 | 99.10 | -38.14 |

*(SHA M4 granularity check: $S_c=4$ `59.98` vs $S_c=2$ `61.59` vs $S_c=16$ `62.90`.)*

---

## 5. Mechanism Diagnostics & Zero-Shot Cross-Dataset Transfer

### A. Unsupervised Gate $\sigma(z_s)$ Quality (Stride-16, No Mask Labels)
- **NWPU-val (`500`):** `AUROC = 0.9443`, `AP = 0.3184`, `mean σ (FG/BG) = 0.887 / 0.109`, `false_suppress(<0.10) = 5.88%`, `zero-scene (n=35) mean σ = 0.0080`, `zero-scene MAE = 8.34` vs `Std 9.88` (**`-15.6%`**).
- **JHU-test (`1,600`):** `AUROC = 0.9278`, `AP = 0.4425`, `mean σ (FG/BG) = 0.875 / 0.187`, `false_suppress(<0.10) = 3.75%`.
- **QNRF-test (`334`):** `AUROC = 0.9157`, `AP = 0.4500`, `mean σ (FG/BG) = 0.849 / 0.206`, `false_suppress(<0.10) = 3.71%`.

### B. Zero-Shot Cross-Dataset Transfer (`Std` → `DSIMR`)
- **`QNRF → SHA`:** `73.83/126.04` → **`69.31/116.08`** (**`-4.52` MAE / `-9.96` RMSE**)
- **`QNRF → SHB`:** `16.06/27.15` → **`15.58/25.89`** (**`-0.48` MAE / `-1.26` RMSE**)
- **`JHU → SHA`:** `92.88/165.15` → **`88.19/158.88`** (**`-4.69` MAE / `-6.27` RMSE**)
- **`JHU → SHB`:** `27.69/45.14` → **`27.45/45.10`** (**`-0.24` MAE / `-0.04` RMSE**)
- `SHA → SHB`: **`19.47`** vs `21.60` (`+2.13`); `SHB → SHA`: **`212.66`** vs `213.02` (`+0.37`) *(small-source regime)*.

---

## 6. JHU-Crowd++ Test (`N=1,600`) Stratified by Official Density Bins (`MAE / RMSE`)

| Variant (`seed=42`) | Low (`0–50`, `n=436`) | Medium (`51–500`, `n=926`) | High (`>500`, `n=238`) | Ultra-Dense (`>=1000`, `n=111`) |
|---|---:|---:|---:|---:|
| `MNV4-PlainFPN + Std` (`225k`) | **7.0 / 14.6** | **32.8** / 65.4 | 343.1 / 787.2 | 576.1 / 1127.1 |
| **`MNV4-PlainFPN + DSIMR`** (`225k`) | 7.6 / 17.2 | 33.2 / **59.4** | **326.7 / 735.1** | **531.2 / 1042.6** |
| `Std-k5` (`228k`, capacity control) | 7.8 / 20.4 | 33.3 / 65.0 | 346.7 / 795.0 | 571.8 / 1137.3 |
| `w/o Gate` | 8.1 / 20.5 | 33.2 / 57.8 | 328.0 / 746.0 | 547.2 / 1069.1 |
| `w/o Softmax₄` | 8.2 / 22.9 | 32.5 / **51.8** | 336.3 / 785.8 | 546.5 / 1118.2 |
| `MNV4-HDC + Std` (`229k`) | 11.5 / 82.1 | 34.0 / 60.9 | 327.1 / **714.9** | 548.6 / **1024.6** |
| **`MNV4-HDC + DSIMR`** (`229k`) | **7.6 / 18.1** | **32.8 / 58.1** | **325.3** / 765.9 | **541.1** / 1097.7 |
| `ResNet-18 + Std` (`2.82M`) | 10.2 / 69.3 | 34.2 / 87.0 | 357.8 / 807.2 | 615.9 / 1158.9 |
| **`ResNet-18 + DSIMR`** (`2.82M`) | **8.0 / 34.6** | **33.9 / 76.2** | **329.8 / 740.0** | **544.9 / 1042.1** |
| `VGG-19-BN + Std` (`20.11M`) | 5.6 / 13.7 | **27.7 / 50.4** | **307.9 / 716.9** | **513.2** / 1025.1 |
| `VGG-19-BN + DSIMR` (`20.11M`) | **5.6 / 12.9** | 28.5 / 56.1 | 311.5 / 717.6 | 521.5 / **1023.6** |
