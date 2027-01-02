# RESEARCH_CONTRACT.md — Q-Ready 4-Bit Crowd Counting (IEEE TCSVT SSOT)

## 1. Manuscript Identity & Target Venue
- **Title:** *Why Crowd Counters Fail at 4-Bit: Diagnosing and Fixing Outlier-Driven Count Collapse for Edge Deployment*
- **Author:** Minh Phuc Le Tran (Independent Researcher, `letranminhphuc6@gmail.com`, ORCID `0009-0009-3780-1761`)
- **Target Venue:** IEEE Transactions on Circuits and Systems for Video Technology (TCSVT) — keep `<= 11.0` pages (`$0` free limit); arXiv `cs.CV` preprint synced from the same source.
- **Canonical Build Pipeline:** `python scripts/paper/build_paper_assets.py` (reads verified JSONs/CSVs only, excludes `artifacts/INVALID_DO_NOT_USE.md`) -> `pdflatex` + `bibtex` in `paper/`.

## 2. Core Scientific Claims (All JSON-Verified)
1. **Bidirectional 4-Bit Count Collapse:** Across 9 architectures / 8 families (20 official external checkpoints + MobileNetV4-S), BN+Softplus (`MV4-S`), `ZIP-N/T`, `PET`, and `CLIP-EBC ViT-B/16` suffer count annihilation (`MRR << 1`, `ZPR%` up to `87.9%`), whereas unnormalized `VGG+ReLU` (`CSRNet`, `DM-Count`, `BL`) and `P2PNet` suffer background over-counting (`MRR = 1.115–1.379`).
2. **Causal Proof:** Exact FP32-invariant channel rescaling across ReLU (`Delta FP32 = +0.000`) proves a single channel outlier causally triggers 4-bit collapse on both `BL QNRF` (`154.51 -> 345.29`) and `MV4-S JHU++` (`244.68 -> 513.93`).
3. **Zero-Overhead Q-Ready Conditioning + FixedLSQ:** Offline FP32 Dual-Hinge (BN-folded Weight Crest Smooth-L1 Hinge + Median-Normalized Activation Smooth-L1 Hinge + Anscombe Measure Anchor) produces one bit-agnostic FP32 checkpoint with zero extra inference ops, outperforms `KURE` and exact `TWEO (CVPR'26)` across both failure regimes, works 0-GT label-free on external CNN/point models, and accelerates 4-bit LSQ-QAT `2.5x` on compact `MV4-S`.
4. **Physical Edge Hardware:** 100% Qualcomm Hexagon NPU coverage (`757.6 FPS` W4A8 on Galaxy S24), bit-exact `118.12 KB` W4A4 packing, `61–64x` GPU energy savings vs VGG19, x86 CPU depthwise QDQ slowdown contrast, and on-silicon QNN INT8 Softplus density underflow (`ZPR 100%` -> `W8A16` / mixed-precision recovery).

## 3. Canonical Asset & Script Map (Zero-Scan Quick Lookup)
| Need | Exact Path |
| :--- | :--- |
| Audited master tables (CSV) | `artifacts/master_csv/{01_external_models,02_mv4_5datasets,03_ablations_all,04_hardware_and_crowdcc}.csv` |
| Invalid/deprecated runs (exclude) | `artifacts/INVALID_DO_NOT_USE.md` |
| Programmatic table & plot builder | `scripts/paper/build_paper_assets.py` |
| Universal 0-GT conditioning & baselines | `scripts/quant/convert_qready_universal.py`, `rmr_v3/losses/quant_ablation_losses.py` |
| LSQ-QAT (FixedLSQ) training | `scripts/quant/train_lsq_qat.py`, `scripts/quant/run_table4_lsq30_complete.py` |
| Causal intervention & internal probe | `scripts/quant/probe_causal_intervention.py`, `scripts/quant/run_e1_internal_mechanism.py` |
| Hardware & Qualcomm AI Hub | `scripts/quant/benchmark_edge_hardware.py`, `scripts/quant/eval_qai_hub_w4a8_accuracy.py` |
| CrowdCC corruption evaluation | `scripts/quant/eval_crowdcc_robustness.py` |
| Remote GPU server | `tan@10.211.68.154` (`~/crowd-counting-lightweight`, `.venv`, RTX 5070 Ti 16 GB) |
