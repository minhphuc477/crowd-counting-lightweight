# RESEARCH_CONTRACT.md — DSIMR Publication Matrix Contract (Fresh Zero-Confounder Protocol)

## 1. Core Contribution (Locked)
- **Decoupled Support-and-Intensity Measure Recovery (`DSIMR`, $S_c = 4$, `+98` params at `w=48`, `+66` params at `w=32`):**
  $$y_{\text{sub}}(u, v) = \sigma(z_s) \cdot \phi(z_\lambda) \cdot \left(4\,\text{Softmax}_4(z_{\text{sub}})\right)$$
  Implemented in `rmr_core/heads.py` (`dsimr_subpixel`), decoupling zero-inflation support gating ($\sigma(z_s)$), Stride-4 cell mass rate ($\phi(z_\lambda)$), and exact mass-conserving $2\times 2$ subpixel allocation ($4\,\text{Softmax}_4$).
- **Policy:** No reuse of legacy/mixed-setting runs. Every result in the paper matrix is trained fresh from scratch under `configs/benchmarks/dsimr_matrix/` $\to$ `runs_fixed/benchmarks/dsimr_matrix/` on a single locked protocol.

## 2. Locked Unified Training Protocol
- **Evaluation cadence:** `eval_every: 5` across ALL 26 configs (non-negotiable).
- **Optimizer & schedule:** `AdamW`, `lr=3e-4`, `backbone_lr_scale=0.25`, `weight_decay=1e-4`, `warmup_epochs=15`, `min_lr_ratio=0.05`, `grad_clip=1.0`, `amp=true`, `ema_decay=0.999`, `early_stopping=false`.
- **Epochs:** `1500` (SHA `55.5k` steps, SHB `75k` steps), `1000` (QNRF `150k` steps), `800` (JHU `227k` steps, NWPU `310k` steps).
- **Normalization:** `imagenet` for `MobileNetV4-Conv-S` (`225k–229k`); `inception` for `MobileNetV4-Conv-S-0.5x` (`98k`), matching exact `timm` pretrained statistics.
- **Data I/O:** Shared transparent disk cap-cache (`data/.cap_cache_2048/`) in `rmr_core/data.py` (`workers=4` SHA/SHB, `workers=8` QNRF/NWPU/JHU).

## 3. Complete 26-Run Experimental Matrix (`configs/benchmarks/dsimr_matrix/`)
1. **`m1_datasets/` (10 runs, `seed=42`):** Exact 1-variable `dw_subpixel` vs `dsimr_subpixel` across all 5 benchmarks (SHA `PlainFPN`, SHB `PlainFPN`, QNRF `HDC-Lite`, NWPU `HDC-Lite`, JHU `PlainFPN`).
2. **`m2_multiseed/` (8 runs, `seeds=123, 2025`):** Multi-seed rigor on SHA & SHB paired with `m1_datasets/` `seed=42` (`3` seeds $\times$ `2` heads $\times$ `2` datasets $\to$ `mean ± std` + paired t-test).
3. **`m3_plug_and_play/` (4 runs, `seed=42`):** Architecture-agnostic drop-in proof on SHA across `HDC-Lite (229k)` and `MobileNetV4-S-0.5x + PlainFPN (98k)`.
4. **`m4_m5_ablations/` (4 runs, `seed=42`):** Granularity study $S_c=16$ (`csf_mr_subpixel`, paired with M1 $S_c=2$ `dw_subpixel` and $S_c=4$ `dsimr_subpixel`) + internal 3-factor ablations (`density_adaptive_scale=false`, `dsimr_no_gate`, `dsimr_no_alloc`).

## 4. Mandatory Failure-Mode Reporting
- Report dense bin (`>=1000`, `>=3000`) undercounting, zero-scene background fog (NWPU/JHU), multi-seed spread on SHA/SHB, and exact ONNX opset-17 CPU 1-thread `512×512` latency for every variant.
