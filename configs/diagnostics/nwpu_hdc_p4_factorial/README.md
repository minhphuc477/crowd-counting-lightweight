# NWPU HDC-Lite P4 / Head / Count-Loss Diagnostic Matrix

This is a diagnostic retraining matrix, separate from the locked publication
matrix under `configs/benchmarks/dsimr_matrix/`. It does not change or replace
the canonical NWPU run.

## Question and factors

The matrix tests three controlled factors on NWPU with seed 42:

| Factor | Levels | Isolated change |
|---|---|---|
| P4 neck fusion | `add`, `learned_gate`, `concat_project` | How `L4` and upsampled `P8` are combined immediately before `ref4`. |
| Fine head | `dsimr_subpixel`, `dsimr_no_gate` | The latter removes only DSIMR's support sigmoid; intensity and allocation remain. |
| Count calibration | `lambda_count_l1=0.02`, `0.10` | The latter is a 5x count-L1 sensitivity arm; it is exploratory on NWPU, not a canonical loss setting. |

This is a complete 3 x 2 x 2 factorial: 12 configurations, each trained from
scratch. The additive / DSIMR / 0.02 cell reproduces the existing canonical
setting in an isolated output directory. All other data, augmentation,
backbone, width, Bayesian loss, optimizer, schedule, EMA, evaluation cadence,
and seed settings are copied from
`configs/benchmarks/dsimr_matrix/m1_datasets/m1_nwpu_hdc_dsimr_s42.yaml`.

## Implementation semantics

- `add`: the existing `P4 = ref4(L4 + upsample(P8))` path. No new parameter or
  operation is added; the canonical config omits the option and defaults here.
- `learned_gate`: `P4 = ref4(L4 + alpha * upsample(P8))`, where
  `alpha = 2 * sigmoid(logit)` and `logit` starts at zero. Thus alpha starts
  exactly at 1.0, matching the additive function before training. This adds
  one trainable scalar and allows the optimizer to adjust context strength.
- `concat_project`: concatenate `[L4, upsample(P8)]`, then use a
  `1x1 Conv -> GroupNorm -> SiLU` projection back to 48 channels before
  `ref4`. This keeps the downstream width fixed but adds projection parameters
  and normalization; interpret it separately from the scalar-gate arm.
- `dsimr_no_gate`: disables only the support sigmoid. The full loss remains
  unchanged except in the explicit `lambda_count_l1=0.10` rows.

## Run outputs and commands

Each config writes to its own directory below
`runs_fixed/diagnostics/nwpu_hdc_p4_factorial/`; no run overwrites another.
Run each command independently from the repository root:

```bash
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_add_dsimr_subpixel_l1_002_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_add_dsimr_subpixel_l1_010_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_add_dsimr_no_gate_l1_002_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_add_dsimr_no_gate_l1_010_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_learned_gate_dsimr_subpixel_l1_002_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_learned_gate_dsimr_subpixel_l1_010_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_learned_gate_dsimr_no_gate_l1_002_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_learned_gate_dsimr_no_gate_l1_010_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_concat_project_dsimr_subpixel_l1_002_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_concat_project_dsimr_subpixel_l1_010_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_concat_project_dsimr_no_gate_l1_002_s42.yaml
python train.py --config configs/diagnostics/nwpu_hdc_p4_factorial/nwpu_p4_concat_project_dsimr_no_gate_l1_010_s42.yaml
```

For comparison, existing controls are
`m1_nwpu_hdc_dsimr_s42.yaml` (DSIMR, count-L1 0.02) and
`m1_nwpu_hdc_std_s42.yaml` (DW subpixel head, count-L1 0.02). The diagnostic
matrix's additive / DSIMR / 0.02 cell is a fresh duplicate for isolated output
and should be compared with the canonical control, not silently substituted
for it.

## Analysis rules

1. Compare the three fusion levels while holding head and count-L1 fixed.
2. Compare the two head levels while holding fusion and count-L1 fixed.
3. Compare count-L1 0.02 vs 0.10 while holding fusion and head fixed.
4. Report NWPU validation image MAE/RMSE/bias, empty-scene MAE, dense image
   bins, and the saved prediction for image `3234` (GT 12,924). Do not choose a
   variant from that image alone.
5. Treat the `lambda_count_l1=0.10` results as a diagnostic sensitivity
   analysis. This single seed does not estimate seed variance, and its outcomes
   are not publication-matrix results.
