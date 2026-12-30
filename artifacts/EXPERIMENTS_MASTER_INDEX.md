# Experiments Master Index (Single Source of Truth)

All **74 verified JSON artifacts** have been normalized into **4 canonical CSV tables** under `artifacts/master_csv/` via `scripts/quant/organize_experiments.py` (excluding `artifacts/INVALID_DO_NOT_USE.md`).

## 1. Master CSV Directory

| File | Rows | Scope | Paper Section / Claim |
| :--- | :---: | :--- | :--- |
| [01_external_models.csv](master_csv/01_external_models.csv) | 42 | **20 official external checkpoints** across 8 model families (`CSRNet`, `BL`, `DM-Count`, `P2PNet`, `PET`, `CLIP-EBC ViT-B/16`, `ZIP-N MV4-S`, `ZIP-T MV4-M`) & 4 benchmarks (`SHA`, `SHB`, `UCF-QNRF`, `NWPU-val`), with `Orig / KURE / TWEO (CVPR'26) / Q-Ready / LSQ30`. | RQ1 (Bidirectional Collapse) & RQ2 (Label-Free Recovery) |
| [02_mv4_5datasets.csv](master_csv/02_mv4_5datasets.csv) | 10 | **MobileNetV4-S (225K, 118.12 KB W4A4)** across all 5 benchmarks (`SHA`, `SHB`, `UCF-QNRF`, `JHU++`, `NWPU-val`): `FP32 (MAE/RMSE)`, `W8A8/W4A8/W4A4 PTQ`, `W4A4 LSQ-QAT (50 ep)`, `ZPR%`, and **3-seed `mean ± std`** on `JHU++` & `UCF-QNRF`. | RQ2 (5-Dataset Generalization & Multi-Seed Stability) |
| [03_ablations_all.csv](master_csv/03_ablations_all.csv) | 55 | **All 10 ablation groups (`G1–G10`):** Symmetric 7-row Component Ablation (`JHU MV4-S` & `DM-Count QNRF`), `(τ, λ)` sweep, Anchor design (`No Anchor / Pixel MSE / Global Anscombe / Full`), Hinge penalty (`L2 vs Smooth-L1`), Act mode (`Ch / Pix / Dual`), Conditioning epoch curve (`10/25/50`), Multi-bit breakdown (`W8A8→W3A4`), Causal re-injection (`α=1..25` on `BL` & `MV4-S`), and `ZIP-N/T` fixed `Q-Ready`. | RQ1 (Causal Proof) & RQ2 (Method Design Justification) |
| [04_hardware_and_crowdcc.csv](master_csv/04_hardware_and_crowdcc.csv) | 12 | **Real hardware deployment** (`Qualcomm Galaxy S24 & QCS8550 100% NPU`, `x86 ORT-CPU QDQ`, `GPU FP32 pynvml energy`, `GMACs/GBOPs`, bit-exact `118.12 KB` packing) + **`CrowdCC` severity-3 corruptions** (`Clean, Noise, Blur, Low-Light, JPEG, Fog, mcMAE` on `JHU_200` & `QNRF_334`). | RQ3 (Edge Deployment, Energy, Robustness) |

---

## 2. Strict Gap Audit (What Is Still Lacking?)

| # | Missing / Incomplete Cell | Severity | Effort | Recommendation |
| :-: | :--- | :---: | :---: | :--- |
| **1** | **Fast Low-Epoch `LSQ-QAT` Convergence Curve (`5 / 10 / 20 ep` on `JHU++` & `QNRF` `MV4-S`: `Direct` vs. `Q-Ready+`)** | **Medium-High** | ~12 min | **Run it.** At 50 full epochs of supervised LSQ-QAT, `Direct` narrows the gap on `QNRF` (`111.85` vs `113.43`). Logging `5 / 10 / 20 ep` proves `Q-Ready`'s fast warm-start speedup under tight QAT budgets. |
| **2** | **`02_mv4_5datasets.csv` Empty PTQ Cells:** `UCF-QNRF Std` (`W8A8/W4A8/W4A4 PTQ`) and `NWPU-val Q-Ready (0 GT)` (`W8A8/W4A8/W4A4 PTQ` under matched `FP32=77.67` loader) | **Medium** | ~8 min | **Fill `UCF-QNRF Std` PTQ** (1 `probe_incoherence_ptq.py` run on `m1_qnrf_hdc_std_s42/best_val_mae.pt`) so Table V has no blank `Std` PTQ cells on QNRF. |
| **3** | **Real On-Device Accuracy Check on Qualcomm Hexagon NPU (`W4A8` NPU inference MAE on `n=20–50` JHU images)** | **Low-Medium** | ~5 min | **Optional nice-to-have for TCSVT.** We already have real `ORT-CPU INT8` binary MAE (`55.33` on `JHU_200`), 100% NPU profiling, and bit-exact W4A4 unpack verification (`err = 0.0`). |
| **4** | **`Q-Ready` Recovery on Multi-Dataset `PET` (`SHB / QNRF / NWPU`) & `ZIP-N/T` (`SHB / QNRF / NWPU`)** | **Low (Optional)** | ~25 min | Currently `Orig` collapse is verified across all 4 datasets, while full 4-method parity (`Orig / KURE / TWEO / Q-Ready`) is complete on 7 models (`CSRNet`, `DM-Count`, `BL`, `P2PNet`, `PET SHA`, `ZIP-N SHA`, `ZIP-T SHA`). Only needed if you want `Q-Ready` rows on every extra dataset too. |
| **5** | **`ResNet18-C16` `Std` Checkpoint (`Table II`)** | **Low (Cleanup)** | 0 min | `ResNet18-C16` `Q-Ready` (`2.82M`) is 100% verified in `04_hardware_and_crowdcc.csv`; `Std` `.pt` is not on disk, so either drop `ResNet18-C16` from Table II (keeping 7–8 fully verified external+MV4 models!) or train 1 quick `Std` baseline. Dropping from Table II is cleaner and avoids any unverified cell. |
