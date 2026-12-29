# Invalid / Superseded Artifacts (DO NOT USE IN PAPER)

The following artifacts were superseded due to verified code bugs and must **never** be cited in paper tables or prose:

1. **`artifacts/milestone_d_plus1/ptq_abl_jhu_*.json` (unfolded-BN runs, deleted):**
   - *Bug:* `DualHingeAblationLoss` regularized raw unfolded `conv.weight` on `MobileNetV4-S` (leaving BN scale $\gamma/\sqrt{\sigma^2+\epsilon}$ unpenalized, folded `CrestMax = 7.51` vs `4.86` in `c2_v2`), and `model.train()` shifted BN running stats.
2. **`artifacts/milestone_d_plus1/ptq_abl_jhu_bn_*.json` (`wd=1e-4` + uniform-crop runs, deleted):**
   - *Bug:* `AdamW(weight_decay=1e-4)` decayed `conv.weight` while `bn.eval()` held `running_var` fixed, causing `distill_only` to drift `71.99 -> 75.58` (`W4A4 122.29 -> 228.98`). Superseded by **E2** (`finetune_qready.py` with crowd-aware crops + `wd=0` / canonical `c2_v2` protocol).
3. **`artifacts/milestone_d_plus2/clip_ebc_vit_b16_nwpu.json` (`qready` row ONLY, `FP32=107.88`):**
   - *Bug:* Distilled only expected count `y[1]` instead of discrete bin logits `y[0]` with `lr=1e-5, λ=1.5`, causing `+147%` FP32 drift. (`orig` FP32 `43.64` and `orig` RTN rows are valid; `qready` row superseded by **E4** KL-logit distillation.)
4. **`artifacts/milestone_d_plus2/visuals/dmap_explosion_dmcount_qnrf.png` & `dmap_annihilation_mv4_jhu.png`:**
   - *Issue:* First-index selection picked a `DM-Count` sample with only `+3%` vs `+2%` difference and an `MV4` sample with `+77%` FP32 error. Superseded by **E5** effect-selected panels.
