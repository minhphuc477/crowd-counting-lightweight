#!/usr/bin/env python3
"""Quick diagnostic for Table P1 anomaly (94.08 vs 185.58) on JHU MV4."""
from __future__ import annotations

import copy
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
for p in (str(REPO_ROOT), str(DIAG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from probe_quantization import (  # noqa: E402
    _center_crop,
    calibrate_model,
    evaluate_dataset_ptq,
    fold_conv_bn_in_place,
    wrap_model_for_ptq,
)
from probe_mpq_path import (  # noqa: E402
    disable_inplace_activations,
    select_stratified_indices,
)


def measure_folded_crest_and_act(model: nn.Module, calib_batches):
    m = copy.deepcopy(model).eval()
    disable_inplace_activations(m)
    fold_conv_bn_in_place(m)

    max_c, top_w = 0.0, ""
    for n, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.weight.shape[1] * mod.weight.shape[2] * mod.weight.shape[3] >= 4:
            wf = mod.weight.detach().float().reshape(mod.weight.shape[0], -1)
            c = (wf.abs().amax(1) / (wf.pow(2).mean(1) + 1e-12).sqrt()).max().item()
            if c > max_c:
                max_c, top_w = c, n

    act_stats = {}
    hooks = []
    for n, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels >= 16:
            def _mk(name):
                def _h(_mod, inp):
                    x = inp[0].detach().float()
                    cm = x.abs().amax(dim=(0, 2, 3))
                    ratio = float((cm.max() / cm.median().clamp(min=1e-6)).item())
                    act_stats[name] = max(act_stats.get(name, 0.0), ratio)
                return _h
            hooks.append(mod.register_forward_pre_hook(_mk(n)))

    with torch.inference_mode():
        for xb in calib_batches:
            _ = m(xb)
    for h in hooks:
        h.remove()

    top_a, max_a = max(act_stats.items(), key=lambda kv: kv[1]) if act_stats else ("", 0.0)
    return max_c, top_w, max_a, top_a


def main():
    dev = torch.device("cuda")
    cfg = "configs/benchmarks/dsimr_matrix/m1_jhu_plainfpn_std_s42.yaml"
    rng = np.random.default_rng(42)
    train_ds = CrowdManifestDataset("data/manifests/jhu_train.jsonl", train=False, max_size=2048)
    calib_idx = select_stratified_indices(train_ds, 32, rng)
    calib_imgs = [_center_crop(train_ds[i]["image"], 512) for i in calib_idx]
    calib_batches = [torch.stack(calib_imgs[i : i + 8]).to(dev) for i in range(0, len(calib_imgs), 8)]

    test_ds = CrowdManifestDataset("data/manifests/jhu_test.jsonl", train=False, max_size=2048)
    eval_idx = select_stratified_indices(test_ds, 200, rng)
    sub_ds = torch.utils.data.Subset(test_ds, eval_idx)

    ckpts = [
        ("orig", "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt"),
        ("c2_v2", "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt"),
        ("distill_only", "runs_d_plus1/abl_jhu_distill_only/last.pt"),
        ("weight_only", "runs_d_plus1/abl_jhu_weight_only/last.pt"),
        ("act_only", "runs_d_plus1/abl_jhu_act_only/last.pt"),
        ("kure", "runs_d_plus1/abl_jhu_kure/last.pt"),
        ("tweo", "runs_d_plus1/abl_jhu_tweo/last.pt"),
        ("qready", "runs_d_plus1/abl_jhu_qready/last.pt"),
    ]

    out = {}
    print(f"{'Name':14s} | {'CrestMax':>8s} | {'ActMax/Med':>10s} | {'FP32(200)':>9s} | {'W4A4_RTN':>9s} | {'MRR':>6s} | {'ZPR%':>6s}")
    print("-" * 82)
    base_m = load_model_from_ckpt(ckpts[0][1], dev, config_path=cfg)[0]

    for name, p in ckpts:
        sd = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            m = load_model_from_ckpt(p, dev, config_path=cfg)[0]
        else:
            m = copy.deepcopy(base_m).to(dev)
            state = sd["ema_model"] if (isinstance(sd, dict) and "ema_model" in sd) else sd
            m.load_state_dict(state, strict=True)
            m.eval()
        crest, top_w, act, top_a = measure_folded_crest_and_act(m, calib_batches)
        fp32_res, fp32_preds = evaluate_dataset_ptq(m, sub_ds, len(sub_ds), dev, return_preds=True)

        mq = copy.deepcopy(m).eval()
        disable_inplace_activations(mq)
        fold_conv_bn_in_place(mq)
        all_convs = [n for n, mod in mq.named_modules() if isinstance(mod, nn.Conv2d)]
        skip_fl = (all_convs[0], all_convs[-1]) if len(all_convs) > 2 else ()
        wrapper = wrap_model_for_ptq(mq, w_bits=4, a_bits=4, method="mse", skip_prefixes=skip_fl).to(dev)
        calibrate_model(wrapper, calib_batches, dev)
        q_res = evaluate_dataset_ptq(wrapper, sub_ds, len(sub_ds), dev, fp32_preds=fp32_preds)

        print(
            f"{name:14s} | {crest:8.2f} | {act:9.2f}x | {fp32_res['MAE']:9.2f} | "
            f"{q_res['MAE']:9.2f} | {q_res.get('MRR', 0.0):6.3f} | {q_res.get('ZPR_pct', 0.0):5.1f}%"
        )
        out[name] = {
            "folded_crest_max": round(crest, 3),
            "top_w_layer": top_w,
            "act_max_med": round(act, 3),
            "top_a_layer": top_a,
            "fp32_200_mae": round(fp32_res["MAE"], 3),
            "w4a4_rtn_200_mae": round(q_res["MAE"], 3),
            "w4a4_rtn_mrr": round(q_res.get("MRR", 0.0), 4),
            "w4a4_rtn_zpr_pct": round(q_res.get("ZPR_pct", 0.0), 2),
        }
        del m, mq, wrapper
        gc.collect()
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "artifacts" / "milestone_d_plus1" / "diag_p1_jhu_anomaly.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
