# Research Architecture & Experimental Flow Plan (IEEE TCSVT)

**Working Title:** *Why Crowd Counters Collapse at 4-Bit: Diagnosing and Eliminating Outlier-Induced Mass Annihilation for Edge Deployment*

This document is the canonical end-to-end logical blueprint linking **Literature Gaps → Diagnostic Physics → Method Design (`Q-Ready`) → Experimental Verification → Paper Assets**, with zero unverified claims and 1-to-1 traceability to `artifacts/master_csv/`.

---

## Stage 1: Literature Gaps & Limitations (Why Existing Work Is Insufficient)

| Gap ID | Prior Art & Limitation | Concrete Failure in 4-Bit Crowd Counting | Research Question Addressed |
| :--- | :--- | :--- | :--- |
| **G1. No 4-Bit Crowd Counting Diagnosis** | Existing edge crowd-counting studies stop at **FP32 lightweight models** (`Lw-Count`, `EdgeCount`, `TinyCount`, `CPMS-Net`) or **8-bit INT8** (`CrowdCC` WACV'27 TensorRT INT8, `MiCrowd` Sensors'23, `Abdalla/LFQA` ECCV'26W). | `W8A8` preserves FP32 accuracy (`±0.5` MAE across all 20 official checkpoints), creating a false sense of robustness. Dropping to `W4A8 / W4A4` causes catastrophic failure (`+100%` to `+780%` MAE). | **RQ1:** Does 4-bit collapse occur universally across crowd-counting paradigms, and what is its causal mechanism? |
| **G2. Bidirectional Failure Modes Ignored by Generic PTQ** | Dense-prediction 4-bit PTQ methods (`COD-TDQ` ECCV'26 for object detection, `QuartDepth` CVPR'25 for depth) target bounded/per-pixel classification or relative depth—not **unbounded spatial count integrals** ($\hat{C} = \sum_{h,w}\hat{Y}_{h,w}$). | Under 4-bit quantization, crowd counters fail in **two opposite directions**: (a) **Mass Annihilation** (`MRR ≪ 1`, `ZPR up to 88%`) in `BN+Softplus` (`MV4-S`, `ZIP-N/T`) and discrete-bin/quadtree Transformers (`CLIP-EBC`, `PET`); (b) **Mass Explosion** (`MRR > 1.1–1.4`) in unnormalized `VGG+ReLU` (`CSRNet`, `BL`, `DM-Count`, `P2PNet`). | **RQ1:** How do weight crests and activation outliers interact with non-negative heads to drive annihilation vs. explosion? |
| **G3. Generic Outlier Regularizers Break Crowd Integrals** | `KURE` (NeurIPS'20) targets weight kurtosis (`1.8`) without controlling activation outliers; `TWEO` (CVPR'26) clips activation magnitude (`p=4`) without controlling BN-folded weight crests or density integrals; naive self-distillation without variance stabilization collapses sparse maps. | On `JHU++ MV4-S` `W4A4`, `TWEO` collapses to `227.85` MAE (`MRR=0.36`); on `BL QNRF`, `KURE` worsens `W4A4` to `314.52` MAE (`MRR=1.41`); removing the Anscombe anchor collapses `DM-Count` to `4726.8` MAE. | **RQ2:** Can a zero-inference-overhead conditioning method suppress both weight crests and activation outliers while preserving count integrals? |
| **G4. Hardware & Robustness Disconnect** | Most quantization papers report only simulated fake-quantized PyTorch accuracy, ignoring real INT4/W4A8 NPU execution, x86 CPU QDQ overhead, packed binary footprint, energy, and real-world weather/sensor corruptions. | Real `x86 ORT-CPU QDQ INT8` is **2.57× slower** than FP32 on `225K` `MV4-S` (`11.41 ms` vs `4.44 ms`), whereas real **Qualcomm Hexagon NPU** achieves **2.56× speedup** (`1.32 ms`, `758 FPS`, `100% NPU`). | **RQ3:** Does 4-bit `Q-Ready` translate to real edge NPU speedup, bit-exact `~118 KB` storage, and predictable robustness under `CrowdCC` corruptions? |

---

## Stage 2: Diagnostic Physics — What → Why → How (Proving Collapse Is Real & Causal)

```mermaid
flowchart LR
    A["W8A8 Sanity Invariant<br/>(±0.5 MAE across 20 ckpts)"] --> B["Outlier X-Ray<br/>(BN-Folded CrestMax & Act Max/Med)"]
    B --> C["Bidirectional Collapse Metrics<br/>(MRR & ZPR% across W8→W3)"]
    C --> D["Internal Mechanism Audit<br/>(% Zeroed W4 & Bg Pixel Bias)"]
    D --> E["FP32-Invariant Causal Proof<br/>(Re-inject α∈[1,25], ΔFP32=0.000)"]
```

1. **What we prove:** 4-bit collapse is an intrinsic numerical pathology of crowd-counting networks—not an inference bug, not dataset-specific, and **causally driven** by extreme weight crests and activation outliers.
2. **Why each diagnostic test is necessary:**
   - **`W8A8` Invariant Check:** Rules out preprocessing, normalization, or BN-folding bugs before claiming 4-bit collapse.
   - **Outlier X-Ray (`CrestMax`, `Act Max/Med`):** Quantifies exact per-channel folded weight spikes (`20×–256×`) and activation spikes (`4×–50×+`) on 64 stratified training crops.
   - **`MRR` & `ZPR%` across 20 Official External Checkpoints (8 Model Families, 4 Datasets):** Proves universality across density maps (`CSRNet`, `BL`, `DM-Count`), point localization (`P2PNet`), quadtree Transformers (`PET`), ViT count-bins (`CLIP-EBC`), and external `MobileNetV4` (`ZIP-N/T`).
   - **FP32-Invariant Causal Re-Injection (`α ∈ {1, 3, 5, 10, 15, 25}` across `ConvA → ReLU → ConvB`):** Scaling `ConvA[c] *= α` and `ConvB[:, c] /= α` holds `FP32` output mathematically identical (`ΔFP32 = 0.000`). If `W4A4` MAE and `MRR` still explode monotonically with `α`, causality is proven beyond correlation.

---

## Stage 3: Proposed Method (`Q-Ready`) — What → Why → How

**Core Idea:** Produce a **single bit-width-agnostic conditioned FP32 checkpoint** $\theta^*$ (adding **0 extra inference parameters, 0 extra FLOPs, and 0 custom runtime ops**) that directly repairs the two numerical pathologies before quantization.

| Method Component | What It Does | Why It Is Needed (Failure Mode Targeted) | How It Is Implemented (Exact Math) |
| :--- | :--- | :--- | :--- |
| **1. BN-Folded Weight Crest Hinge ($\mathcal{L}_W$)** | Penalizes folded per-channel weight crest ratios exceeding $\tau_w$. | High folded crest ($r_c > 14$) forces 4-bit step $s_w$ to grow, rounding small weights to 0 $\to$ negative pre-`Softplus` logit shift $\to$ **Mass Annihilation**. | Fold $W_{\text{eff}} = \frac{\gamma}{\sqrt{\sigma^2+\epsilon}} W$ during forward; compute $r_c = \max|W_{\text{eff},c}| / \text{RMS}(W_{\text{eff},c})$; apply `SmoothL1` ($\beta=1$) on $\text{ReLU}(r_c - \tau_w)$ over body layers (skip first/last 8-bit). |
| **2. Dual Channel+Pixel Activation Hinge ($\mathcal{L}_A$)** | Penalizes both channel-max spikes and spatial pixel spikes relative to layer median $m_l$. | Extreme channel/pixel activation outliers inflate per-tensor step $s_a$, creating asymmetric positive rounding bias on sparse `ReLU` maps $\to$ **Mass Explosion**. | Hook all Conv/Linear inputs **including `last_conv` input** (skip only 3-ch RGB input); `SmoothL1` on $\text{ReLU}(c_{\max}/(\tau_a m_l) - 1) + \text{ReLU}(|A_l|/(\tau_a m_l) - 1)$. `SmoothL1` prevents gradient explosion on unnormalized VGG19 (`-72.87` MAE vs `L2` on `BL`). |
| **3. 3-Term Variance-Stabilized Anscombe Anchor ($\mathcal{L}_{\text{anc}}$)** | Anchors conditioned predictions $\hat{Y}$ to frozen teacher $\hat{Y}_0$ at global, $16\times 16$ regional, and variance-normalized pixel scales. | Without a variance-stabilized integral anchor, outlier suppression collapses density integrals (`No Anchor = 4726.8` MAE; `Pixel MSE = 1539.6` MAE). | $\mathcal{L}_{\text{distill}} = 0.5\,\mathcal{L}_{\text{Ans}}(\sum\hat{Y},\sum\hat{Y}_0) + 1.0\,\mathcal{L}_{\text{Ans}}(M_{16},M_{16,0}) + \text{MSE}(\hat{Y},\hat{Y}_0)/(\text{Var}(\hat{Y}_0)+\epsilon)$. Runs **100% label-free (0 GT)** on VGG/Point/Quadtree counters; paired with task supervision (`Q-Ready+`) for tiny `225K` `BN+Softplus` edge models. |
| **4. Stage-2 Quantization Deployment** | Deploys $\theta^*$ via either **Mode A (0-retrain PTQ)** or **Mode B (Fast `LSQ-QAT` warm-start)** with `EMA=0.995` and `verify_all_hard()`. | Standard `BRECQ+QDrop` clips too narrowly (`α≥0.65`) and destabilizes unnormalized VGG19; direct `LSQ-QAT` converges slowly and suffers higher seed variance from outlier-heavy init. | Mode A: `Wide-MSE` + `ReLU-CLE` / `BRECQ`. Mode B: `FixedLSQ` (`W4A4`, first/last 8-bit) with per-channel weight scales and unsigned/signed activation scales, bit-packed to `118.12 KB` (`2×INT4/uint8`) or compiled to Qualcomm `QNN DLC (W4A8)`. |

---

## Stage 4: Experimental Verification Matrix (What → Why → How → Verified Source → Paper Asset)

| Exp Group | What It Proves | Why This Specific Test | How It Is Run & Verified | Master CSV Source | Paper Asset |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **E1. Universal 4-Bit Collapse (20 External Ckpts)** | Collapse spans all 8 model families & 4 datasets while `W8A8` stays intact. | Eliminates "toy model" or "bad code" critiques; maps both Annihilation & Explosion regimes. | Strict `strict=True` official weights, full test splits (`SHA=182, SHB=316, QNRF=334, NWPU=500`), `CrestMax`, `Act Max/Med`, `W8A8/W4A8/W4A4`, `MRR`, `ZPR%`. *(Drop `ResNet18-C16` from Table II; keep in Table VII.)* | `01_external_models.csv` | **Table II**, **Fig. 1** |
| **E2. Internal Physics & Causal Intervention** | Outliers *causally* trigger 4-bit collapse (not mere correlation). | Proves `ΔFP32 = 0.000` while `W4A4` MAE & `MRR` degrade monotonically across `α ∈ [1, 25]`. | Measure `% zeroed W4` + `GT=0` background bias; re-inject `α` on clean `BL QNRF` (`reg_layer.0→2`) and `MV4-S JHU++` (`blocks.2.2`). | `03_ablations_all.csv` (`G8`) | **Table III**, **Fig. 2** |
| **E3. 0-GT Label-Free External Recovery** | `Q-Ready` beats `Orig`, `KURE`, and exact `TWEO (CVPR'26)` with 0 GT labels across VGG, Point, and Hybrid models. | Fair 1-to-1 same-teacher, same-crop comparison on `CSRNet`, `DM-Count`, `BL`, `P2PNet`, `PET`, `ZIP-N/T`, `CLIP-EBC`. | 50-ep label-free conditioning + `RTN` & `30-ep LSQ-QAT`; explicitly report `PET` & `CLIP-EBC` boundaries. | `01_external_models.csv` | **Table IV** |
| **E4. 5-Dataset `MV4-S` + 3-Seed + Fast QAT Curve** | `225K` `MV4-S` (`118.12 KB`) generalizes across all 5 benchmarks, cuts seed variance, and converges faster under tight QAT budgets. | Tests full benchmark breadth (`SHA, SHB, QNRF, JHU++, NWPU-val`), statistical stability (`s42/s123/s2024`), and **5/10/20-ep** warm-start speedup. | Full-split `PTQ` (`W8A8/W4A8/W4A4`) + `5/10/20/50-ep LSQ-QAT` (`Direct` vs `Q-Ready+`), plus Two-Track external FP32/INT8 comparison. | `02_mv4_5datasets.csv` + `03_ablations_all.csv` (`G11`) | **Table V**, **Table VIII**, **Fig. 3** |
| **E5. Comprehensive Design Ablations (`G1–G7`)** | Every single term in `Q-Ready` is necessary and optimal at the Goldilocks point. | Isolates (a) 7-row components on *both* regimes (`JHU MV4-S` & `DM-Count QNRF`), (b) `(τ, λ)` sweep, (c) Anchor design, (d) `L2 vs Smooth-L1`, (e) Ch vs Pix hinge, (f) Conditioning epochs, (g) Multi-bit `W8→W3`. | Controlled single-variable ablations under identical loader/seed/eval protocols. | `03_ablations_all.csv` (`G1–G7`) | **Table VI**, **Fig. 4** |
| **E6. Real Edge Hardware, Energy & `CrowdCC`** | Verified real-device NPU speedup, bit-exact storage, x86 CPU QDQ paradox, and corruption robustness. | Satisfies IEEE TCSVT circuits-and-systems hardware rigor without fake PyTorch latency. | Qualcomm `Galaxy S24` & `QCS8550` (`100% NPU`, `W4A8` latency + on-device accuracy check), `ORT-CPU QDQ`, `pynvml` energy, bit-exact `118.12 KB` packing (`err=0.0`), `CrowdCC` severity-3 `mcMAE`. | `04_hardware_and_crowdcc.csv` | **Table VII**, **Fig. 5** |
| **E7. Same-Protocol Qualitative Visuals** | Visually confirms Annihilation vs. Explosion and fair same-protocol recovery. | Prevents cherry-picking or PTQ-vs-QAT mismatch in density maps. | Side-by-side `GT | FP32 | Orig W4A4 | Ours W4A4` on both Annihilation (`MV4-S`) and Explosion (`DM-Count`/`BL`) samples + before/after outlier histograms. | `artifacts/milestone_e_proofs/` | **Fig. 6** |

---

## Stage 5: Mandatory Failure Modes & Honest Scope Boundaries (Disclosed Transparently)

1. **Discrete-Bin ViTs (`CLIP-EBC ViT-B/16`):** `Q-Ready-KL` recovers `W4A8` (`97.86 → 80.92`), but `W4A4` remains collapsed (`MRR = 0.030`) due to post-`LayerNorm` MLP outliers collapsing softmax mass into bin 0; full `W4A4` ViT recovery requires rotation-based (`QuaRot`/`SpinQuant`) or QAT bin calibration.
2. **External `MobileNetV4` ZIP-Bins (`ZIP-N / ZIP-T`):** Fixed `Q-Ready` removes FP32 drift (`67.20 → 64.60`, `65.35 → 64.70`), but extreme pretrained `CrestMax = 239.38` and `10^8+` activation spikes in `ZIP-T` require supervised `LSQ-QAT` rather than 0-GT PTQ alone.
3. **Quadtree Hybrid (`PET`):** `Q-Ready` restores count mass (`MRR: 0.730 → 1.015`, `ZPR: 13.7% → 3.3%`, `W4A4: 162.37 → 140.53`), while `KURE` achieves lower `W4A4` MAE (`104.62`) on `PET`'s balanced VGG16-BN+Transformer split—disclosed honestly without cherry-picking.
4. **3-Bit Breakdown (`W3A8 / W3A4`):** Both `Std` and `Q-Ready+` break down at 3-bit PTQ (`MAE > 280`, `ZPR` up to `94%`), confirming 4-bit as the practical PTQ cliff without mixed precision or QAT.
5. **x86 CPU QDQ vs. Dedicated NPU:** On tiny `225K` `MV4-S`, x86 `ORT-CPU QDQ INT8` suffers dequantize/quantize overhead (`2.57×` slower than FP32), proving that 4-bit/8-bit deployment targets **dedicated integer NPUs/DSPs** (e.g., Hexagon NPU `2.56×` speedup, `758 FPS`).
6. **`CrowdCC` Severe Corruptions:** Under severity-3 `Low-Light`, `W4A4 LSQ-QAT` degrades more than `FP32` (`+42` to `+64` MAE), highlighting that low-bit edge counters benefit from corruption-aware QAT in night-time surveillance.
