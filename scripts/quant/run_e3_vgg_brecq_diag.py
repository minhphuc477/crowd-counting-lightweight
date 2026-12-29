#!/usr/bin/env python3
"""E3: Diagnose VGG19 BRECQ+QDrop Anomaly on DM-Count QNRF (Orig vs Q-Ready).
Compares RTN (MinMax) vs RTN (P99.9) vs AdaRound (QDrop=0.0) vs BRECQ (QDrop=0.5)."""
from __future__ import annotations

import copy
import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.external_models.loaders import build_and_load_strict  # noqa: E402
from probe_mpq_path import (  # noqa: E402
    build_quant_model_first_last,
    disable_inplace_activations,
    discover_reconstruction_blocks,
    run_blockwise_reconstruction,
)
from run_milestone_b_diagnosis import (  # noqa: E402
    apply_rtn_inplace,
    eval_ext,
    load_manifest,
    make_calib_batches,
)


def apply_p999_rtn_inplace(model: nn.Module, w_bits: int, a_bits: int) -> list:
    conv_names = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    first_n, last_n = conv_names[0], conv_names[-1]
    hooks = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Conv2d):
            continue
        wb = 8 if name in (first_n, last_n) else w_bits
        ab = 8 if name in (first_n, last_n) else a_bits
        wqmax = (1 << (wb - 1)) - 1
        w = mod.weight.data.float()
        s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / wqmax
        mod.weight.data = (w / s).round().clamp(-wqmax - 1, wqmax) * s
        if ab < 8:
            aqmax_u = (1 << ab) - 1
            aqmax_s = (1 << (ab - 1)) - 1
            def _mk(qu: int, qs: int):
                def _hk(_m, inp):
                    x = inp[0].float()
                    flat = x.abs().reshape(-1)
                    # P99.9 clipping
                    k = max(1, int(0.999 * flat.numel()))
                    clip_v = flat.kthvalue(k).values.clamp(min=1e-8)
                    if x.min() >= 0:
                        sa = clip_v / qu
                        return ((x / sa).round().clamp(0, qu) * sa).to(inp[0].dtype)
                    sa = clip_v / qs
                    return ((x / sa).round().clamp(-qs - 1, qs) * sa).to(inp[0].dtype)
                return _hk
            hooks.append(mod.register_forward_pre_hook(_mk(aqmax_u, aqmax_s)))
    return hooks


def main():
    dev = torch.device("cuda")
    data_root = REPO_ROOT / "data"
    train_items = load_manifest(data_root / "qnrf_train.jsonl")
    test_items = load_manifest(data_root / "qnrf_test.jsonl")
    calib_batches = make_calib_batches(train_items, data_root, 512, 2048, n_samples=64, bs=8)

    results = {}
    for label, ckpt in [
        ("dmcount_orig", REPO_ROOT / "pretrained_external/DM-Count/dmcount_qnrf.pth"),
        ("dmcount_qready", REPO_ROOT / "runs_c1/dmcount_qnrf_qready/last.pt"),
    ]:
        print(f"\n=== [E3] {label} ===", flush=True)
        fp32_m = build_and_load_strict("dmcount", ckpt, dev)
        disable_inplace_activations(fp32_m)
        fp32_res, fp32_p = eval_ext(fp32_m, test_items, data_root, 512, 2048, dev)
        fp32_m.cpu()
        gc.collect()
        torch.cuda.empty_cache()

        results[label] = {"FP32": fp32_res}
        for tag, wb, ab in [("W4A8", 4, 8), ("W4A4", 4, 4)]:
            # 1) RTN MinMax
            mq = copy.deepcopy(fp32_m).to(dev).eval()
            disable_inplace_activations(mq)
            hooks = apply_rtn_inplace(mq, wb, ab, True)
            r_mm, _ = eval_ext(mq, test_items, data_root, 512, 2048, dev, fp32_preds=fp32_p)
            for h in hooks:
                h.remove()
            del mq; gc.collect(); torch.cuda.empty_cache()

            # 2) RTN P99.9
            mq = copy.deepcopy(fp32_m).to(dev).eval()
            disable_inplace_activations(mq)
            hooks = apply_p999_rtn_inplace(mq, wb, ab)
            r_p99, _ = eval_ext(mq, test_items, data_root, 512, 2048, dev, fp32_preds=fp32_p)
            for h in hooks:
                h.remove()
            del mq; gc.collect(); torch.cuda.empty_cache()

            # 3) AdaRound (QDrop=0.0)
            t0 = time.time()
            fp32_dev = copy.deepcopy(fp32_m).to(dev).eval()
            q_mod0, _ = build_quant_model_first_last(fp32_dev, calib_batches, wb, ab, 8, True, dev)
            blocks = discover_reconstruction_blocks(q_mod0.model, calib_batches[0][:1].to(dev))
            q_rec0 = run_blockwise_reconstruction(fp32_dev, q_mod0, blocks, calib_batches, dev, qdrop_prob=0.0, iters_per_block=200)
            fp32_dev.cpu(); del fp32_dev; gc.collect(); torch.cuda.empty_cache()
            r_ada, _ = eval_ext(q_rec0, test_items, data_root, 512, 2048, dev, fp32_preds=fp32_p)
            del q_mod0, q_rec0; gc.collect(); torch.cuda.empty_cache()

            # 4) BRECQ (QDrop=0.5)
            fp32_dev = copy.deepcopy(fp32_m).to(dev).eval()
            q_mod5, _ = build_quant_model_first_last(fp32_dev, calib_batches, wb, ab, 8, True, dev)
            blocks = discover_reconstruction_blocks(q_mod5.model, calib_batches[0][:1].to(dev))
            q_rec5 = run_blockwise_reconstruction(fp32_dev, q_mod5, blocks, calib_batches, dev, qdrop_prob=0.5, iters_per_block=200)
            fp32_dev.cpu(); del fp32_dev; gc.collect(); torch.cuda.empty_cache()
            r_br, _ = eval_ext(q_rec5, test_items, data_root, 512, 2048, dev, fp32_preds=fp32_p)
            del q_mod5, q_rec5; gc.collect(); torch.cuda.empty_cache()

            results[label][tag] = {
                "RTN_MinMax": r_mm, "RTN_P999": r_p99,
                "AdaRound_QDrop0": r_ada, "BRECQ_QDrop05": r_br,
            }
            print(
                f"  {tag} | MinMax={r_mm['MAE']:6.2f} | P99.9={r_p99['MAE']:6.2f} | "
                f"AdaRound(q=0)={r_ada['MAE']:6.2f} | BRECQ(q=0.5)={r_br['MAE']:6.2f} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    out_dir = REPO_ROOT / "artifacts" / "milestone_e_proofs"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "e3_vgg_brecq_diag.json"
    p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved E3 -> {p}")


if __name__ == "__main__":
    main()
