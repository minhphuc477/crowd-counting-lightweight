#!/usr/bin/env python3
"""Milestone B Step B2: Full 4-Bit Collapse Diagnosis on Verified Official External Models.

Performs:
  1. Outlier X-Ray (Top-3 Weight CrestMax/CrestAvg/InterCh + Top-3 Act Max/Med on 64 train crops)
  2. Bit-Width Sweep (first/last 8-bit): FP32, W8A8, W6A6, W4A8, W4A4 with RTN & BRECQ+QDrop
  3. All-4-Bit Control (keep_first_last_8bit=False, W4A8/W4A4 RTN) on DM-Count QNRF & CSRNet SHA
  4. Leave-One-In Sensitivity (W4A8 & W4A4) on DM-Count QNRF & BL QNRF (150 stratified test imgs)

Enforces all OOM & hook guardrails:
  - strict=True loading
  - disable_inplace_activations(model)
  - torch.inference_mode() + fp16 autocast + per-image del + empty_cache() every 16 imgs
  - fp32_model.cpu() during quantized eval
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from verify_official_external_fp32 import (  # noqa: E402
    BayesianVGG19,
    CSRNet,
    DMCountVGG19,
    _cal_new_size,
    _unwrap_state_dict,
)
from probe_mpq_path import (  # noqa: E402
    build_quant_model_first_last,
    disable_inplace_activations,
    discover_reconstruction_blocks,
    fold_conv_bn_in_place,
    run_blockwise_reconstruction,
)


NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_ext_model(arch: str, ckpt_path: Path) -> nn.Module:
    if arch == "dmcount":
        model: nn.Module = DMCountVGG19()
    elif arch == "bayesian":
        model = BayesianVGG19()
    elif arch == "csrnet":
        model = CSRNet()
    else:
        raise ValueError(arch)
    sd = _unwrap_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    model.load_state_dict(sd, strict=True)
    disable_inplace_activations(model)
    fold_conv_bn_in_place(model)
    model.eval()
    return model


def load_manifest(path: Path) -> List[Dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_img_tensor(it: Dict, data_root: Path, min_size: Optional[int], max_size: Optional[int]) -> torch.Tensor:
    rel = it["image"]
    img_path = (data_root.parent / rel) if rel.startswith("data/") else (data_root / rel)
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    nh, nw = _cal_new_size(h, w, min_size, max_size)
    if (nh, nw) != (h, w):
        img = img.resize((nw, nh), Image.BICUBIC)
    return NORM(img)


def make_calib_batches(
    train_items: List[Dict],
    data_root: Path,
    min_size: Optional[int],
    max_size: Optional[int],
    n_samples: int = 64,
    crop_size: int = 512,
    bs: int = 8,
    seed: int = 42,
) -> List[torch.Tensor]:
    rng = np.random.RandomState(seed)
    counts = np.array([len(it["points"]) for it in train_items])
    order = np.argsort(counts)
    idx = order[np.linspace(0, len(order) - 1, min(n_samples, len(order))).astype(int)]
    crops: List[torch.Tensor] = []
    for i in idx:
        t = load_img_tensor(train_items[int(i)], data_root, min_size, max_size)
        _, h, w = t.shape
        if h < crop_size or w < crop_size:
            pad_h = max(0, crop_size - h)
            pad_w = max(0, crop_size - w)
            t = torch.nn.functional.pad(t, (0, pad_w, 0, pad_h))
            _, h, w = t.shape
        y0 = (h - crop_size) // 2
        x0 = (w - crop_size) // 2
        crops.append(t[:, y0 : y0 + crop_size, x0 : x0 + crop_size])
    return [torch.stack(crops[i : i + bs], dim=0) for i in range(0, len(crops), bs)]


@torch.inference_mode()
def xray_outliers(model: nn.Module, calib_batches: List[torch.Tensor], device: torch.device) -> Dict:
    model.to(device).eval()
    w_stats = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            w = mod.weight.detach().float()
            ch_max = w.abs().amax(dim=(1, 2, 3))
            ch_mean = w.abs().mean(dim=(1, 2, 3)).clamp(min=1e-8)
            crest = ch_max / ch_mean
            inter = float(ch_max.max().item() / max(float(ch_max.median().item()), 1e-8))
            w_stats.append({
                "layer": name,
                "crest_max": round(float(crest.max().item()), 2),
                "crest_avg": round(float(crest.mean().item()), 2),
                "inter_ch": round(inter, 2),
            })
    w_stats.sort(key=lambda d: d["crest_max"], reverse=True)

    act_max: Dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            def _mk(n: str):
                def _h(_m, inp):
                    c = inp[0].detach().float().abs().amax(dim=(0, 2, 3)).cpu()
                    act_max[n] = c if n not in act_max else torch.maximum(act_max[n], c)
                return _h
            hooks.append(mod.register_forward_pre_hook(_mk(name)))
    for xb in calib_batches:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(xb.to(device))
    for h in hooks:
        h.remove()

    a_stats = []
    for name, c in act_max.items():
        c_max = float(c.max().item())
        c_med = max(float(c.median().item()), 1e-8)
        a_stats.append({
            "layer": name,
            "max_med": round(c_max / c_med, 2),
            "ch_max": round(c_max, 2),
            "ch_med": round(c_med, 2),
        })
    a_stats.sort(key=lambda d: d["max_med"], reverse=True)
    return {"top3_weight": w_stats[:3], "top3_act": a_stats[:3]}


@torch.inference_mode()
def eval_ext(
    model: nn.Module,
    test_items: List[Dict],
    data_root: Path,
    min_size: Optional[int],
    max_size: Optional[int],
    device: torch.device,
    fp32_preds: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], np.ndarray]:
    model.to(device).eval()
    preds, gts = [], []
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for idx, it in enumerate(test_items):
            x = load_img_tensor(it, data_root, min_size, max_size).unsqueeze(0).to(device)
            out = model(x)
            preds.append(float(out.float().sum().item()))
            gts.append(float(len(it["points"])))
            del x, out
            if (idx + 1) % 16 == 0:
                torch.cuda.empty_cache()
    p, g = np.asarray(preds, dtype=np.float64), np.asarray(gts, dtype=np.float64)
    mae = float(np.mean(np.abs(p - g)))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    res: Dict[str, float] = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "mean_pred": round(float(p.mean()), 2),
    }
    if fp32_preds is not None:
        fp32_mae = float(np.mean(np.abs(fp32_preds - g)))
        res["dMAE"] = round(mae - fp32_mae, 2)
        res["dMAE_pct"] = round((mae - fp32_mae) / max(fp32_mae, 1e-6) * 100.0, 2)
        res["MRR"] = round(float(p.sum() / max(float(fp32_preds.sum()), 1e-6)), 4)
        pos = g > 0
        res["ZPR_pct"] = round(float(np.mean(p[pos] < 0.1 * fp32_preds[pos]) * 100.0), 2) if np.any(pos) else 0.0
    return res, p


def apply_rtn_inplace(model: nn.Module, w_bits: int, a_bits: int, keep_first_last_8bit: bool) -> List:
    conv_names = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    first_n, last_n = conv_names[0], conv_names[-1]
    hooks = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Conv2d):
            continue
        wb = 8 if (keep_first_last_8bit and name in (first_n, last_n)) else w_bits
        ab = 8 if (keep_first_last_8bit and name in (first_n, last_n)) else a_bits
        wqmax = (1 << (wb - 1)) - 1
        w = mod.weight.data.float()
        s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / wqmax
        mod.weight.data = (w / s).round().clamp(-wqmax - 1, wqmax) * s
        if ab < 8:
            aqmax_u = (1 << ab) - 1
            aqmax_s = (1 << (ab - 1)) - 1
            def _mk_h(qu: int, qs: int):
                def _hk(_m, inp):
                    x = inp[0].float()
                    if x.min() >= 0:
                        sa = x.amax().clamp(min=1e-8) / qu
                        return ((x / sa).round().clamp(0, qu) * sa).to(inp[0].dtype)
                    sa = x.abs().amax().clamp(min=1e-8) / qs
                    return ((x / sa).round().clamp(-qs - 1, qs) * sa).to(inp[0].dtype)
                return _hk
            hooks.append(mod.register_forward_pre_hook(_mk_h(aqmax_u, aqmax_s)))
    return hooks


def leave_one_in_sensitivity(
    fp32_model: nn.Module,
    test_items: List[Dict],
    data_root: Path,
    min_size: Optional[int],
    max_size: Optional[int],
    device: torch.device,
    w_bits: int,
    a_bits: int,
    n_sub: int = 150,
) -> List[Dict]:
    counts = np.array([len(it["points"]) for it in test_items])
    order = np.argsort(counts)
    sub_idx = order[np.linspace(0, len(order) - 1, min(n_sub, len(order))).astype(int)]
    sub_items = [test_items[int(i)] for i in sub_idx]
    fp32_res, fp32_p = eval_ext(fp32_model, sub_items, data_root, min_size, max_size, device)
    fp32_model.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    conv_names = [n for n, m in fp32_model.named_modules() if isinstance(m, nn.Conv2d)]
    wqmax = (1 << (w_bits - 1)) - 1
    aqmax_u = (1 << a_bits) - 1
    aqmax_s = (1 << (a_bits - 1)) - 1

    sens = []
    for target in conv_names:
        mq = copy.deepcopy(fp32_model)
        mod = dict(mq.named_modules())[target]
        w = mod.weight.data.float()
        s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / wqmax
        mod.weight.data = (w / s).round().clamp(-wqmax - 1, wqmax) * s
        if a_bits < 8:
            def _hk(_m, inp):
                x = inp[0].float()
                if x.min() >= 0:
                    sa = x.amax().clamp(min=1e-8) / aqmax_u
                    return ((x / sa).round().clamp(0, aqmax_u) * sa).to(inp[0].dtype)
                sa = x.abs().amax().clamp(min=1e-8) / aqmax_s
                return ((x / sa).round().clamp(-aqmax_s - 1, aqmax_s) * sa).to(inp[0].dtype)
            mod.register_forward_pre_hook(_hk)
        r, _ = eval_ext(mq, sub_items, data_root, min_size, max_size, device, fp32_preds=fp32_p)
        sens.append({"layer": target, "MAE": r["MAE"], "dMAE": r["dMAE"], "MRR": r["MRR"]})
        del mq
        gc.collect()
        torch.cuda.empty_cache()
    sens.sort(key=lambda d: d["dMAE"], reverse=True)
    return sens[:5]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--brecq-iters", type=int, default=250)
    args = parser.parse_args()

    data_root = REPO_ROOT / "data"
    ext_root = REPO_ROOT / "pretrained_external"
    out_dir = REPO_ROOT / "artifacts" / "milestone_b_external"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("bl_qnrf", "bayesian", ext_root / "Bayesian/bl_qnrf_official.pth", data_root / "qnrf_train.jsonl", data_root / "qnrf_test.jsonl", 512, 2048, False, True),
        ("bl_sha", "bayesian", ext_root / "Bayesian/bl_sha_official.pth", data_root / "sha_a_train_all.jsonl", data_root / "sha_a_test.jsonl", None, None, False, False),
        ("dmcount_qnrf", "dmcount", ext_root / "DM-Count/dmcount_qnrf.pth", data_root / "qnrf_train.jsonl", data_root / "qnrf_test.jsonl", 512, 2048, True, True),
        ("dmcount_sha", "dmcount", ext_root / "DM-Count/dmcount_sha.pth", data_root / "sha_a_train_all.jsonl", data_root / "sha_a_test.jsonl", None, None, False, False),
        ("csrnet_sha", "csrnet", ext_root / "CSRNet/csrnet_sha_official.pth.tar", data_root / "sha_a_train_all.jsonl", data_root / "sha_a_test.jsonl", None, None, True, False),
        ("csrnet_shb", "csrnet", ext_root / "CSRNet/csrnet_shb_official.pth.tar", data_root / "shb_train_all.jsonl", data_root / "shb_test.jsonl", None, None, False, False),
    ]

    for key, arch, ckpt, train_m, test_m, min_s, max_s, do_all4b, do_loi in specs:
        if args.only and key not in args.only:
            continue
        t0 = time.time()
        print(f"\n=== [{key}] {arch} ===", flush=True)
        fp32_model = build_ext_model(arch, ckpt)
        train_items = load_manifest(train_m)
        test_items = load_manifest(test_m)
        calib_batches = make_calib_batches(train_items, data_root, min_s, max_s, n_samples=64, bs=8)

        xray = xray_outliers(fp32_model, calib_batches, device)
        print(f"  TopW: {xray['top3_weight'][0]} | TopA: {xray['top3_act'][0]}", flush=True)

        fp32_res, fp32_p = eval_ext(fp32_model, test_items, data_root, min_s, max_s, device)
        fp32_model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  FP32: MAE={fp32_res['MAE']} RMSE={fp32_res['RMSE']}", flush=True)

        report: Dict = {"key": key, "arch": arch, "xray": xray, "FP32": fp32_res, "sweep": {}}

        for tag, wb, ab in [("W8A8", 8, 8), ("W6A6", 6, 6), ("W4A8", 4, 8), ("W4A4", 4, 4)]:
            mq = copy.deepcopy(fp32_model)
            apply_rtn_inplace(mq, wb, ab, keep_first_last_8bit=True)
            r_rtn, _ = eval_ext(mq, test_items, data_root, min_s, max_s, device, fp32_preds=fp32_p)
            report["sweep"][f"{tag}_RTN"] = r_rtn
            print(f"  {tag} RTN  : MAE={r_rtn['MAE']:7.2f} | dMAE={r_rtn['dMAE']:+7.2f} ({r_rtn['dMAE_pct']:+6.1f}%) | MRR={r_rtn['MRR']:.4f} | ZPR={r_rtn['ZPR_pct']:4.1f}%", flush=True)
            del mq
            gc.collect()
            torch.cuda.empty_cache()

            if tag in ("W4A8", "W4A4"):
                fp32_dev = copy.deepcopy(fp32_model).to(device).eval()
                q_mod, _ = build_quant_model_first_last(fp32_dev, calib_batches, wb, ab, 8, True, device)
                blocks = discover_reconstruction_blocks(q_mod.model, calib_batches[0][:1].to(device))
                q_rec = run_blockwise_reconstruction(
                    fp32_dev, q_mod, blocks, calib_batches, device,
                    qdrop_prob=0.5, iters_per_block=args.brecq_iters,
                )
                fp32_dev.cpu()
                del fp32_dev
                gc.collect()
                torch.cuda.empty_cache()
                r_bq, _ = eval_ext(q_rec, test_items, data_root, min_s, max_s, device, fp32_preds=fp32_p)
                report["sweep"][f"{tag}_BRECQ"] = r_bq
                print(f"  {tag} BRECQ: MAE={r_bq['MAE']:7.2f} | dMAE={r_bq['dMAE']:+7.2f} ({r_bq['dMAE_pct']:+6.1f}%) | MRR={r_bq['MRR']:.4f} | ZPR={r_bq['ZPR_pct']:4.1f}%", flush=True)
                del q_mod, q_rec
                gc.collect()
                torch.cuda.empty_cache()

        if do_all4b:
            report["all4b_control"] = {}
            for tag, wb, ab in [("W4A8_all4b", 4, 8), ("W4A4_all4b", 4, 4)]:
                mq = copy.deepcopy(fp32_model)
                apply_rtn_inplace(mq, wb, ab, keep_first_last_8bit=False)
                r_all, _ = eval_ext(mq, test_items, data_root, min_s, max_s, device, fp32_preds=fp32_p)
                report["all4b_control"][tag] = r_all
                print(f"  {tag}: MAE={r_all['MAE']:7.2f} | dMAE={r_all['dMAE']:+7.2f} | MRR={r_all['MRR']:.4f} | ZPR={r_all['ZPR_pct']:4.1f}%", flush=True)
                del mq
                gc.collect()
                torch.cuda.empty_cache()

        if do_loi:
            report["leave_one_in_W4A8"] = leave_one_in_sensitivity(fp32_model, test_items, data_root, min_s, max_s, device, 4, 8)
            report["leave_one_in_W4A4"] = leave_one_in_sensitivity(fp32_model, test_items, data_root, min_s, max_s, device, 4, 4)
            print(f"  LOI W4A4 top-3: {report['leave_one_in_W4A4'][:3]}", flush=True)

        out_path = out_dir / f"diag_{key}.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"  Saved {out_path} ({time.time() - t0:.0f}s)", flush=True)
        del fp32_model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
