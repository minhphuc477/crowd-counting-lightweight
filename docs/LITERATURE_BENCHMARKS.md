# Literature Benchmark Synthesis (`markdown/` Primary-Source Tables)

All numbers below are extracted directly from the comparison tables of the converted papers in `markdown/` (`Ma_2025_ZIP`, `Zhao_2025`, `1-s2.0-S0031320326000063-main` [PR 2026], `Raza_2026_LSKD`, `Shang_2026_CPMS_Net`, `FFNet_2024`, `DHMoE_2025`, `Han_2023_STEERER`, `Chen_2024_APGCC`). Machine-readable CSV: [LITERATURE_BENCHMARKS.csv](LITERATURE_BENCHMARKS.csv).

> [!IMPORTANT]
> - **FLOPs resolution caveat:** `Ma_2025_ZIP` measures FLOPs at `1920×1080` (`~7.9×` more pixels than `512×512`). Our `1.48 GFLOPs` is measured at `512×512` (scaling to `~11.7 GFLOPs` at `1920×1080`). Never compare FLOPs across different resolutions without noting the resolution.
> - **Val vs. Test caveat:** Never place `NWPU (Val)` (`80.61`) or `JHU (Val)` (`58.06`) into `Test` columns.
> - **KD caveat:** Separate standalone models from Knowledge Distillation (KD) students (e.g., `HybridCount-S 0.22M` uses a `24.0M` teacher).
> - **`HybridCount-S` Table 9 caveat:** Table 9 in `1-s2.0-S0031320326000063-main.md` lists `CSRNet = 19.80` on "JHU", which is incompatible with standard `JHU-Crowd++ Overall` (`CSRNet = 85.9 / 309.2`) and is therefore excluded from the JHU-test column.

---

## 1. Ultra-Lightweight Standalone (`< 1M` Params, No Heavy Teacher KD)

| Method | Venue | Params (M) | FLOPs (G @ res) | SHA (MAE/RMSE) | SHB (MAE/RMSE) | QNRF (MAE/RMSE) | JHU-test (MAE/RMSE) | NWPU-val / test |
|---|---|---:|---|---:|---:|---:|---:|---:|
| C-CNN | TMM 2020 | 0.07 | — | 88.1 / 141.7 | 14.9 / 22.1 | — | — | — |
| Lw-Count | 2022 | 0.07 | — | 69.7 / 100.5 | 10.1 / 12.4 | 149.7 / 238.4 | — | — |
| CPMS-Net | JKSUCIS 2026 | 0.12 | 2.40 @ 512² | 72.3 / 115.2 | 10.8 / 17.0 | 126.7 / 201.0 | — | — |
| MCNN | CVPR 2016 | 0.13 | — | 110.2 / 173.2 | 26.4 / 41.3 | 277.0 / 426.0 | 188.9 / 483.4 | 232.5 / 714.6 (test) |
| Zhao et al. | arXiv 2025 | 0.149 | 1.32 | 63.4 / 106.3 | **7.3 / 11.2** | 104.1 / 172.2 | — | 102.5 / 388.6 |
| LSANet | 2022 | 0.20 | 14.4 @ 1080p | 66.1 / 110.2 | 8.6 / 13.9 | 112.3 / 186.9 | — | — |
| **`Ours` (`PlainFPN + DSIMR`)** | **2026** | **0.225** | **1.48 @ 512²** | **57.31 / 90.82** *(3-seed 59.69)* | 7.94 / 12.48 *(3-seed 8.50)* | — | 69.90 / **287.22** | — |
| **`Ours` (`HDC-Lite + DSIMR`)** | **2026** | **0.229** | **1.50 @ 512²** | 60.76 / 97.77 | — | **93.80 / 158.79** | **69.46** / 298.83 | 80.61 / 605.17 (val) |
| PCC-Net-light | TCSVT 2020 | 0.55 | — | 73.5 / 102.7 | 11.0 / 19.0 | 148.7 / 247.3 | — | 167.4 / 566.2 |
| ZIP-P (`MobileNetV4`) | TIP 2026 | 0.80 | 6.4 @ 1080p | 71.1 / 109.6 | 8.2 / 12.6 | 96.2 / 161.8 | — | — |
| SANet | ECCV 2018 | 0.91 | — | 75.3 / 122.2 | 10.5 / 17.9 | 152.6 / 247.3 | — | — |

---

## 2. Lightweight (`1M–10M`) & Knowledge-Distilled Students

| Method | Venue | KD? | Params (M) | SHA (MAE/RMSE) | SHB (MAE/RMSE) | QNRF (MAE/RMSE) | JHU-test (MAE/RMSE) |
|---|---|---|---:|---:|---:|---:|---:|
| EdgeCount-S | 2024 | Yes | 0.12 | 74.04 / 119.35 | 8.58 / 13.38 | 107.30 / 183.34 | — |
| HybridCount-S | PR 2026 | Yes (24M) | 0.22 | **52.25 / 85.64** | **7.25 / 10.43** | 93.45 / 150.31 | — |
| LSKD | 2026 | Self-KD | 2.65 | 63.17 / 102.95 | 8.94 / 11.51 | 143.7 / 239.2 | — |
| **`Ours` (`ResNet-18 + DSIMR`)** | **2026** | **No** | **2.82** | — | — | — | **70.88 / 291.79** |
| FFNet (`MobileNet-v3`) | 2024 | No | 3.05 | 64.3 / 109.3 | — | — | — |
| ZIP-N | TIP 2026 | No | 3.30 | 58.8 / 94.6 | 7.7 / 12.1 | **86.4 / 147.6** | — |
| MobileCount | PRL 2020 | No | 3.40 | 89.4 / 146.0 | 9.0 / 15.4 | 131.1 / 222.6 | — |
| DHMoE | Cluster 2025 | Yes | 3.68 | 59.2 / 96.1 | 11.0 / 19.6 | 132.1 / 253.6 | — |
| LMSFFNet-XS | 2022 | No | 4.58 | 85.85 / 139.90 | 9.20 / 15.10 | 112.80 / 201.60 | — |

---

## 3. Classic (`10M–45M`) & Heavy SOTA (`2022–2026`) Reference Ceiling

| Method | Venue | Params (M) | SHA (MAE/RMSE) | SHB (MAE/RMSE) | QNRF (MAE/RMSE) | JHU-test (MAE/RMSE) | NWPU-test (MAE/RMSE) |
|---|---|---:|---:|---:|---:|---:|---:|
| CSRNet | CVPR 2018 | 16.26 | 68.2 / 115.0 | 10.6 / 16.0 | 135.4 / 207.4 | 85.9 / 309.2 | 121.3 / 387.8 |
| P2PNet | ICCV 2021 | 18.34 | 52.7 / 85.1 | 6.3 / 9.9 | 85.3 / 154.5 | — | 72.6 / 331.6 |
| BL (`VGG-19`) | ICCV 2019 | 21.50 | 62.8 / 101.8 | 7.7 / 12.7 | 88.7 / 154.8 | 75.0 / 299.9 | 105.4 / 454.2 |
| DM-Count | NeurIPS 2020 | 21.50 | 59.7 / 95.7 | 7.4 / 11.8 | 85.6 / 148.3 | — | 88.4 / 388.6 |
| SFCN | CVPR 2019 | 38.60 | 64.8 / 107.5 | 7.6 / 13.0 | 102.0 / 171.4 | 77.5 / 297.6 | 105.7 / 424.1 |
| APGCC | ECCV 2024 | 19.6 | 48.8 / 76.7 | 5.6 / 8.7 | 80.1 / 133.6 | 54.3 / 225.9 | 71.7 / 284.4 |
| MAN | CVPR 2022 | 40.4 | 56.8 / 90.3 | — | 77.3 / 131.5 | **53.4 / 209.9** | 76.5 / 323.0 |
| CLTR | ECCV 2022 | 43.5 | 56.9 / 95.2 | 6.5 / 10.6 | 85.8 / 141.3 | 59.5 / 240.6 | 74.4 / 333.8 |
| PET | ICCV 2023 | 57.9 | 49.3 / 78.8 | 6.2 / 9.7 | 79.5 / 144.3 | — | 74.4 / 328.5 |
| STEERER (`HRNet`) | ICCV 2023 | 65.5 | 54.5 / 86.9 | 5.8 / **8.5** | 74.3 / 128.3 | 54.3 / 238.3 | 63.7 / 309.8 |
| CLIP-EBC | 2024 | 97.1 | 52.5 / 85.9 | 6.6 / 10.5 | 80.3 / 139.3 | — | 61.3 / **278.4** |
| ZIP-B | TIP 2026 | 105.6 | **47.8 / 75.0** | **5.5** / 8.6 | **69.4 / 121.8** | — | **60.1** / 299.0 |
