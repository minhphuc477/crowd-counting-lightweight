#!/usr/bin/env python3
"""E1: Direct Internal Mechanism Proof (Annihilation vs Explosion vs Bin-Collapse)
+ Full FP32-Invariant Causal Re-Injection Curve on BL QNRF Q-Ready v2."""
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
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from probe_quantization import (  # noqa: E402
    _center_crop,
    calibrate_model,
    extract_density_map,
    fold_conv_bn_in_place,
    wrap_model_for_ptq,
)
from probe_mpq_path import disable_inplace_activations, select_stratified_indices  # noqa: E402
from scripts.external_models.loaders import build_and_load_strict  # noqa: E402
from run_milestone_b_diagnosis import (  # noqa: E402
    apply_rtn_inplace,
    eval_ext,
    load_img_tensor,
    load_manifest,
    make_calib_batches,
)


def pct_zeroed_weights_4bit(model: nn.Module, fold_bn: bool = False) -> float:
    m = copy.deepcopy(model).eval()
    if fold_bn:
        fold_conv_bn_in_place(m)
    convs = [mod for mod in m.modules() if isinstance(mod, nn.Conv2d)]
    total, zeroed = 0, 0
    for mod in convs[1:-1]:
        w = mod.weight.detach().float()
        s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / 7.0
        q = (w / s).round().clamp(-8, 7)
        total += q.numel()
        zeroed += int((q == 0).sum().item())
    return round(100.0 * zeroed / max(total, 1), 2)


def measure_mv4_internal(dev: torch.device) -> dict:
    cfg = "configs/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42.yaml"
    m_orig = load_model_from_ckpt("runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt", dev, config_path=cfg)[0]
    m_qr = load_model_from_ckpt("runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt", dev, config_path=cfg)[0]

    train_ds = CrowdManifestDataset("data/jhu_train.jsonl", train=False, max_size=2048)
    rng = np.random.default_rng(42)
    calib_idx = select_stratified_indices(train_ds, 32, rng)
    calib_batches = [torch.stack([_center_crop(train_ds[i]["image"], 512) for i in calib_idx[j : j + 8]]).to(dev) for j in range(0, 32, 8)]

    test_ds = CrowdManifestDataset("data/jhu_test.jsonl", train=False, max_size=2048)
    eval_idx = select_stratified_indices(test_ds, 100, rng)

    res = {}
    for name, m in [("orig", m_orig), ("qready_v2", m_qr)]:
        pct_z = pct_zeroed_weights_4bit(m, fold_bn=True)
        mq = copy.deepcopy(m).eval()
        disable_inplace_activations(mq)
        fold_conv_bn_in_place(mq)
        all_c = [n for n, mod in mq.named_modules() if isinstance(mod, nn.Conv2d)]
        w4 = wrap_model_for_ptq(mq, w_bits=4, a_bits=4, method="mse", skip_prefixes=(all_c[0], all_c[-1])).to(dev)
        calibrate_model(w4, calib_batches, dev)

        # Hook pre-Softplus logits (output of final Conv2d in head)
        z_fp_list, z_q_list = [], []
        last_fp = [mod for mod in m.modules() if isinstance(mod, nn.Conv2d)][-1]
        last_q = [mod for mod in w4.modules() if isinstance(mod, nn.Conv2d)][-1]
        h1 = last_fp.register_forward_hook(lambda _m, _i, o: z_fp_list.append(o.detach().float().mean().item()))
        h2 = last_q.register_forward_hook(lambda _m, _i, o: z_q_list.append(o.detach().float().mean().item()))

        with torch.inference_mode():
            for idx in eval_idx:
                x = test_ds[idx]["image"].unsqueeze(0).to(dev)
                _ = m(x)
                _ = w4(x)
                del x
        h1.remove()
        h2.remove()
        dz = float(np.mean(np.array(z_q_list) - np.array(z_fp_list)))
        res[name] = {
            "pct_zeroed_w4": pct_z,
            "mean_pre_softplus_fp32": round(float(np.mean(z_fp_list)), 4),
            "mean_pre_softplus_w4a4": round(float(np.mean(z_q_list)), 4),
            "delta_z_w4a4_minus_fp32": round(dz, 4),
        }
        del mq, w4
        gc.collect()
        torch.cuda.empty_cache()
    return res


def measure_vgg_bg_bias(dev: torch.device) -> dict:
    data_root = REPO_ROOT / "data"
    q_test = load_manifest(data_root / "qnrf_test.jsonl")[:100]
    res = {}
    for label, arch, orig_p, qr_p in [
        ("dmcount_qnrf", "dmcount", REPO_ROOT / "pretrained_external/DM-Count/dmcount_qnrf.pth", REPO_ROOT / "runs_c1/dmcount_qnrf_qready/last.pt"),
        ("bl_qnrf", "bl", REPO_ROOT / "pretrained_external/Bayesian/bl_qnrf_official.pth", REPO_ROOT / "runs_c1/bl_qnrf_qready_v2/best_distill.pt"),
    ]:
        res[label] = {}
        for tag, ckpt in [("orig", orig_p), ("qready", qr_p)]:
            m = build_and_load_strict(arch, ckpt, dev)
            disable_inplace_activations(m)
            pct_z = pct_zeroed_weights_4bit(m, fold_bn=False)
            mq = copy.deepcopy(m).to(dev).eval()
            disable_inplace_activations(mq)
            hooks = apply_rtn_inplace(mq, w_bits=4, a_bits=4, keep_first_last_8bit=True)

            bg_diffs, total_diffs = [], []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                for it in q_test:
                    x = load_img_tensor(it, data_root, 512, 2048).unsqueeze(0).to(dev)
                    y0 = m(x).float()
                    y1 = mq(x).float()
                    # Background / sparse pixels: where FP32 density < 1e-3
                    bg_mask = y0 < 1e-3
                    if bg_mask.any():
                        bg_diffs.append(float((y1[bg_mask] - y0[bg_mask]).mean().item()))
                    total_diffs.append(float((y1.sum() - y0.sum()).item()))
                    del x, y0, y1
            for h in hooks:
                h.remove()
            res[label][tag] = {
                "pct_zeroed_w4": pct_z,
                "mean_bg_pixel_bias": round(float(np.mean(bg_diffs)), 6),
                "mean_count_bias_w4a4_minus_fp32": round(float(np.mean(total_diffs)), 2),
            }
            del m, mq
            gc.collect()
            torch.cuda.empty_cache()
    return res


def run_causal_bl_qnrf(dev: torch.device) -> list:
    data_root = REPO_ROOT / "data"
    q_test = load_manifest(data_root / "qnrf_test.jsonl")
    base = build_and_load_strict("bl", REPO_ROOT / "runs_c1/bl_qnrf_qready_v2/best_distill.pt", dev)
    disable_inplace_activations(base)
    fp32_base, fp32_p = eval_ext(base, q_test, data_root, 512, 2048, dev)

    rows = []
    for alpha in [1.0, 3.0, 5.0, 10.0, 15.0, 25.0]:
        m = copy.deepcopy(base).to(dev).eval()
        disable_inplace_activations(m)
        if alpha != 1.0:
            # Exact FP32-invariant scaling across ReLU: reg_layer.0 -> ReLU -> reg_layer.2
            c_a = m.reg_layer[0]
            c_b = m.reg_layer[2]
            c_a.weight.data[0].mul_(alpha)
            if c_a.bias is not None:
                c_a.bias.data[0].mul_(alpha)
            c_b.weight.data[:, 0].div_(alpha)
        fp_res, _ = eval_ext(m, q_test, data_root, 512, 2048, dev)
        dfp32 = round(fp_res["MAE"] - fp32_base["MAE"], 3)
        assert abs(dfp32) < 0.15, f"FP32 invariance violated at alpha={alpha}: dFP32={dfp32}"

        mq = copy.deepcopy(m).to(dev).eval()
        disable_inplace_activations(mq)
        hooks = apply_rtn_inplace(mq, w_bits=4, a_bits=4, keep_first_last_8bit=True)
        q_res, _ = eval_ext(mq, q_test, data_root, 512, 2048, dev, fp32_preds=fp32_p)
        for h in hooks:
            h.remove()
        row = {
            "alpha": alpha,
            "FP32_MAE": fp_res["MAE"],
            "dFP32": dfp32,
            "W4A4_RTN_MAE": q_res["MAE"],
            "MRR": q_res["MRR"],
            "ZPR_pct": q_res["ZPR_pct"],
        }
        rows.append(row)
        print(f"  [Causal BL QNRF] alpha={alpha:4.1f} | FP32={fp_res['MAE']:6.2f} (d={dfp32:+.3f}) | W4A4={q_res['MAE']:7.2f} | MRR={q_res['MRR']:.4f} | ZPR={q_res['ZPR_pct']:.1f}%", flush=True)
        del m, mq
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def main():
    dev = torch.device("cuda")
    out = {
        "mv4_jhu_internal": measure_mv4_internal(dev),
        "vgg_qnrf_bg_bias": measure_vgg_bg_bias(dev),
        "causal_bl_qnrf": run_causal_bl_qnrf(dev),
    }
    out_dir = REPO_ROOT / "artifacts" / "milestone_e_proofs"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "e1_internal_mechanism_and_causal.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved E1 -> {p}")


if __name__ == "__main__":
    main()
