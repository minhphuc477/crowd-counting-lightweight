# Experiments Master Index (Single Source of Truth)

All **80 verified JSON artifacts** have been normalized into **4 canonical CSV tables** under `artifacts/master_csv/` via `scripts/quant/organize_experiments.py` (excluding `artifacts/INVALID_DO_NOT_USE.md`). See [RESEARCH_FLOW_PLAN.md](RESEARCH_FLOW_PLAN.md) for the complete `Gaps -> Method (What/Why/How) -> Experiments -> Paper Asset` blueprint.

## 1. Master CSV Directory

| File | Rows | Scope | Paper Section / Claim |
| :--- | :---: | :--- | :--- |
| [01_external_models.csv](master_csv/01_external_models.csv) | 42 | **20 official external checkpoints** across 8 model families (`CSRNet`, `BL`, `DM-Count`, `P2PNet`, `PET`, `CLIP-EBC ViT-B/16`, `ZIP-N MV4-S`, `ZIP-T MV4-M`) & 4 benchmarks (`SHA`, `SHB`, `UCF-QNRF`, `NWPU-val`), with `Orig / KURE / TWEO (CVPR'26) / Q-Ready / LSQ30`. | RQ1 (Bidirectional Collapse) & RQ2 (Label-Free Recovery) |
| [02_mv4_5datasets.csv](master_csv/02_mv4_5datasets.csv) | 10 | **MobileNetV4-S (225K, 118.12 KB W4A4)** across all 5 benchmarks (`SHA`, `SHB`, `UCF-QNRF`, `JHU++`, `NWPU-val`): `FP32 (MAE/RMSE)`, complete `Std` & `Q-Ready+` `W8A8/W4A8/W4A4 PTQ` (now including verified `UCF-QNRF Std PTQ`), `W4A4 LSQ-QAT (50 ep)`, `ZPR%`, and **3-seed `mean ± std`** on `JHU++` & `UCF-QNRF`. | RQ2 (5-Dataset Generalization & Multi-Seed Stability) |
| [03_ablations_all.csv](master_csv/03_ablations_all.csv) | 75 | **All 11 ablation groups (`G1–G11`):** Symmetric 7-row Component Ablation (`JHU MV4-S` & `DM-Count QNRF`), `(τ, λ)` sweep, Anchor design (`No Anchor / Pixel MSE / Global Anscombe / Full`), Hinge penalty (`L2 vs Smooth-L1`), Act mode (`Ch / Pix / Dual`), Conditioning epoch curve (`10/25/50`), Multi-bit breakdown (`W8A8→W3A4`), Causal re-injection (`α=1..25` on `BL` & `MV4-S`), `ZIP-N/T` fixed `Q-Ready`, and **Fast Low-Epoch `LSQ-QAT` Convergence Curves (`Ep 0/5/10/15/20` on `JHU++` & `UCF-QNRF`)**. | RQ1 (Causal Proof) & RQ2 (Method Design & Fast QAT Speedup) |
| [04_hardware_and_crowdcc.csv](master_csv/04_hardware_and_crowdcc.csv) | 18 | **Real hardware deployment** (`Qualcomm Galaxy S24 & QCS8550 100% NPU`, **On-device Galaxy S24 accuracy check across `FP16/W8A8/W4A8/W8A16/W4A16`**, `x86 ORT-CPU QDQ`, `GPU FP32 pynvml energy`, `GMACs/GBOPs`, bit-exact `118.12 KB` packing) + **`CrowdCC` severity-3 corruptions** (`Clean, Noise, Blur, Low-Light, JPEG, Fog, mcMAE` on `JHU_200` & `QNRF_334`). | RQ3 (Edge Deployment, Energy, Robustness) |

---

## 2. Gap Resolution Status

| # | Item | Status | Verified Result |
| :-: | :--- | :---: | :--- |
| **1** | **Fast Low-Epoch `LSQ-QAT` Convergence Curve (`5 / 10 / 15 / 20 ep` on `JHU++` & `UCF-QNRF`)** | **DONE** | `UCF-QNRF`: `Q-Ready+` beats `Direct` by **`-20.24` MAE at Ep 5** (`158.35 vs 178.59`), **`-48.93` MAE at Ep 10** (`152.60 vs 201.53`), and **`-10.98` MAE at Ep 20** (`117.80 vs 128.78`). `JHU++`: `Q-Ready+` hits **`83.49` at Ep 20** (`ZPR 0.0%`), matching `Direct`'s 50-ep result (`83.47`) in **2.5× fewer epochs**. |
| **2** | **`UCF-QNRF Std` PTQ Cells (`02_mv4_5datasets.csv`)** | **DONE** | `m1_qnrf_hdc_std_s42`: `W8A8 = 99.43`, `W4A8 = 158.95` (vs `Q-Ready+ 106.98`, **`-51.97`**), `W4A4 = 297.39` (vs `Q-Ready+ 112.42`, **`-184.97`**). |
| **3** | **Real On-Device Qualcomm Galaxy S24 Hexagon NPU Accuracy Check (`n=20` JHU++)** | **DONE** | `FP16 NPU = 30.88` (`MRR 1.006`), `W8A8/W4A8` naive `INT8` density output underflows (`ZPR 100%`), **`W8A16 NPU = 33.79` (`MRR 0.9465`, `ZPR 0.0%`, `100% NPU`)**, and naive all-layer `W4A16` RTN reproduces mass annihilation (`MRR 0.078`, `ZPR 50%`) directly on Hexagon silicon. |
| **4** | **`ResNet18-C16` Table II Cleanup** | **READY** | Drop `ResNet18-C16` from Table II (keep in Table VII where `resnet18_jhu_qready` is 100% verified) and replace with verified `P2PNet`, `PET`, and `ZIP-N/T` from `01_external_models.csv` during Manuscript Integration. |
