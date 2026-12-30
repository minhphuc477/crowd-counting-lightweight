#!/usr/bin/env python3
"""Multi-dataset 4-bit collapse diagnosis sweep across SHB, UCF-QNRF, JHU-CROWD++, and NWPU-val
for official external checkpoints: PET (ICCV'23), ZIP-N (MV4-S 3.37M), ZIP-T (MV4-M 12.40M).
Saves to artifacts/milestone_e_tcsvt/multidataset_external_sweep.json."""
from __future__ import annotations

import copy
import gc
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from probe_mpq_path import disable_inplace_activations  # noqa: E402
from probe_quantization import fold_conv_bn_in_place  # noqa: E402
from run_milestone_b_diagnosis import apply_rtn_inplace, load_manifest, xray_outliers  # noqa: E402

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _open_rgb(it: Dict, data_root: Path) -> Image.Image:
    rel = it["image"]
    p = (data_root.parent / rel) if rel.startswith("data/") else (data_root / rel)
    return Image.open(p).convert("RGB")


def _resize_zip(x: torch.Tensor, min_size: int = 224, max_size: int = 2048, base: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    ratio = 1.0
    if min(h, w) < min_size:
        ratio = min_size / float(min(h, w))
    elif max(h, w) > max_size:
        ratio = max_size / float(max(h, w))
    nh = max(base, int(round((h * ratio) / base)) * base)
    nw = max(base, int(round((w * ratio) / base)) * base)
    if nh != h or nw != w:
        x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False)
    return x


@torch.inference_mode()
def eval_zip_ds(model: nn.Module, items: List[Dict], data_root: Path, device: torch.device, fp32_preds=None, max_size: int = 2048):
    model.eval()
    preds, gts = [], []
    for idx, it in enumerate(items):
        x = TRANSFORM(_open_rgb(it, data_root)).unsqueeze(0).to(device)
        x = _resize_zip(x, min_size=224, max_size=max_size, base=32)
        y = model(x)
        if isinstance(y, (tuple, list)):
            y = y[2] if len(y) > 2 else y[0]
        preds.append(float(y.sum().item()))
        gts.append(float(it.get("count", len(it.get("points", [])))))
        del x, y
        if (idx + 1) % 32 == 0:
            torch.cuda.empty_cache()
    p_arr, g_arr = np.array(preds, dtype=np.float64), np.array(gts, dtype=np.float64)
    res = {
        "n": len(preds),
        "MAE": round(float(np.mean(np.abs(p_arr - g_arr))), 2),
        "RMSE": round(float(np.sqrt(np.mean((p_arr - g_arr) ** 2))), 2),
        "mean_pred": round(float(p_arr.mean()), 2),
    }
    if fp32_preds is not None:
        f_arr = np.array(fp32_preds, dtype=np.float64)
        res["MRR"] = round(float(p_arr.sum() / max(f_arr.sum(), 1e-6)), 4)
        pos = g_arr > 0
        res["ZPR_pct"] = round(float(100.0 * np.mean(p_arr[pos] < 0.1 * f_arr[pos])), 2)
    else:
        res["MRR"], res["ZPR_pct"] = 1.0, 0.0
    return res, preds


def make_crops(items: List[Dict], data_root: Path, n_samples: int = 32, bs: int = 4) -> List[torch.Tensor]:
    rng = np.random.RandomState(42)
    idx = rng.choice(len(items), size=min(n_samples, len(items)), replace=False)
    crops = []
    for i in idx:
        x = TRANSFORM(_open_rgb(items[i], data_root))
        _, h, w = x.shape
        if h < 256 or w < 256:
            x = F.pad(x, (0, max(0, 256 - w), 0, max(0, 256 - h)))
            _, h, w = x.shape
        y0, x0 = (h - 256) // 2, (w - 256) // 2
        crops.append(x[:, y0:y0 + 256, x0:x0 + 256].unsqueeze(0))
    return [torch.cat(crops[i:i + bs], dim=0) for i in range(0, len(crops), bs)]


def run_zip_suite(device: torch.device, data_root: Path) -> Dict:
    if "/tmp/zip_n_repo" not in sys.path:
        sys.path.insert(0, "/tmp/zip_n_repo")
    from models import get_model as build_zip_model  # noqa: E402

    specs = [
        ("zip_n_shb", "ZIP-N", "SHB (316)", "pretrained_external/ZIP-N/shb_best_mae.pth", "shb_train_all.jsonl", "shb_test.jsonl", 2048),
        ("zip_n_qnrf", "ZIP-N", "UCF-QNRF (334)", "pretrained_external/ZIP-N/qnrf_best_mae.pth", "qnrf_train.jsonl", "qnrf_test.jsonl", 2048),
        ("zip_n_nwpu", "ZIP-N", "NWPU-val (500)", "pretrained_external/ZIP-N/nwpu_best_mae.pth", "nwpu_train.jsonl", "nwpu_val.jsonl", 2048),
        ("zip_t_shb", "ZIP-T", "SHB (316)", "pretrained_external/ZIP-T/shb_best_mae.pth", "shb_train_all.jsonl", "shb_test.jsonl", 2048),
        ("zip_t_qnrf", "ZIP-T", "UCF-QNRF (334)", "pretrained_external/ZIP-T/qnrf_best_mae.pth", "qnrf_train.jsonl", "qnrf_test.jsonl", 2048),
        ("zip_t_nwpu", "ZIP-T", "NWPU-val (500)", "pretrained_external/ZIP-T/nwpu_best_mae.pth", "nwpu_train.jsonl", "nwpu_val.jsonl", 2048),
    ]
    out = {}
    for key, family, ds_label, ckpt_rel, tr_j, te_j, max_sz in specs:
        ckpt = REPO_ROOT / ckpt_rel
        if not ckpt.exists() or ckpt.stat().st_size < 1_000_000:
            print(f"SKIP {key}: missing {ckpt}", flush=True)
            continue
        m = build_zip_model(model_info_path=str(ckpt)).to(device).eval()
        disable_inplace_activations(m)
        n_fused = fold_conv_bn_in_place(m)
        params = sum(p.numel() for p in m.parameters())
        tr_items = load_manifest(data_root / tr_j)
        te_items = load_manifest(data_root / te_j)
        calib = make_crops(tr_items, data_root, n_samples=32, bs=4)
        xray = xray_outliers(m, calib, device)
        fp32_res, fp32_p = eval_zip_ds(m, te_items, data_root, device, max_size=max_sz)
        m.cpu(); gc.collect(); torch.cuda.empty_cache()

        entry = {
            "paper": f"{family} ({getattr(m, 'model_name', '')})",
            "arch": str(getattr(m, "model_name", "")),
            "norm_head": "BN/ZIP-Bins",
            "params": params,
            "dataset": ds_label,
            "n_fused_bn": n_fused,
            "crest_max": xray["top3_weight"][0]["crest_max"],
            "act_max_med": xray["top3_act"][0]["max_med"],
            "FP32": fp32_res,
            "RTN": {},
        }
        for tag, wb, ab in [("W8A8", 8, 8), ("W6A6", 6, 6), ("W4A8", 4, 8), ("W4A4", 4, 4)]:
            mq = copy.deepcopy(m).to(device).eval()
            disable_inplace_activations(mq)
            hooks = apply_rtn_inplace(mq, w_bits=wb, a_bits=ab, keep_first_last_8bit=True)
            q_res, _ = eval_zip_ds(mq, te_items, data_root, device, fp32_preds=fp32_p, max_size=max_sz)
            for h in hooks:
                h.remove()
            entry["RTN"][tag] = q_res
            del mq; gc.collect(); torch.cuda.empty_cache()
        out[key] = entry
        print(
            f"[{key:11s}] FP32={fp32_res['MAE']:6.2f} | W8A8={entry['RTN']['W8A8']['MAE']:6.2f} | "
            f"W4A8={entry['RTN']['W4A8']['MAE']:6.2f} ({entry['RTN']['W4A8']['MRR']:.3f}) | "
            f"W4A4={entry['RTN']['W4A4']['MAE']:6.2f} (MRR={entry['RTN']['W4A4']['MRR']:.3f}, ZPR={entry['RTN']['W4A4']['ZPR_pct']:.1f}%)",
            flush=True,
        )
        del m; gc.collect(); torch.cuda.empty_cache()
    return out


def run_pet_suite(device: torch.device, data_root: Path) -> Dict:
    from eval_pet_qready import build_and_load_pet, eval_pet, xray_conv_linear  # noqa: E402

    specs = [
        ("pet_shb", "SHB (316)", "pretrained_external/PET/SHB_model.pth", "shb_train_all.jsonl", "shb_test.jsonl"),
        ("pet_qnrf", "UCF-QNRF (334)", "pretrained_external/PET/UCF_QNRF.pth", "qnrf_train.jsonl", "qnrf_test.jsonl"),
        ("pet_nwpu", "NWPU-val (500)", "pretrained_external/PET/NWPU_Crowd.pth", "nwpu_train.jsonl", "nwpu_val.jsonl"),
    ]
    out = {}
    for key, ds_label, ckpt_rel, tr_j, te_j in specs:
        ckpt = REPO_ROOT / ckpt_rel
        if not ckpt.exists() or ckpt.stat().st_size < 1_000_000:
            continue
        m = build_and_load_pet(ckpt, device)
        disable_inplace_activations(m)
        n_fused = fold_conv_bn_in_place(m)
        params = sum(p.numel() for p in m.parameters())
        tr_items = load_manifest(data_root / tr_j)
        te_items = load_manifest(data_root / te_j)
        calib = make_crops(tr_items, data_root, n_samples=16, bs=1)
        xray = xray_conv_linear(m, calib, device)
        fp32_res, fp32_p = eval_pet(m, te_items, data_root, device, max_size=1536)
        m.cpu(); gc.collect(); torch.cuda.empty_cache()

        entry = {
            "paper": "PET",
            "arch": "VGG16-BN+Transformer",
            "norm_head": "BN+LN/Quadtree",
            "params": params,
            "dataset": ds_label,
            "n_fused_bn": n_fused,
            "crest_max": xray["top3_weight"][0]["crest_max"],
            "act_max_med": xray["top3_act"][0]["max_med"],
            "FP32": fp32_res,
            "RTN": {},
        }
        for tag, wb, ab in [("W8A8", 8, 8), ("W6A6", 6, 6), ("W4A8", 4, 8), ("W4A4", 4, 4)]:
            mq = copy.deepcopy(m).to(device).eval()
            disable_inplace_activations(mq)
            hooks = apply_rtn_inplace(mq, w_bits=wb, a_bits=ab, keep_first_last_8bit=True)
            q_res, _ = eval_pet(mq, te_items, data_root, device, fp32_preds=fp32_p, max_size=1536)
            for h in hooks:
                h.remove()
            entry["RTN"][tag] = q_res
            del mq; gc.collect(); torch.cuda.empty_cache()
        out[key] = entry
        print(
            f"[{key:11s}] FP32={fp32_res['MAE']:6.2f} | W8A8={entry['RTN']['W8A8']['MAE']:6.2f} | "
            f"W4A8={entry['RTN']['W4A8']['MAE']:6.2f} ({entry['RTN']['W4A8']['MRR']:.3f}) | "
            f"W4A4={entry['RTN']['W4A4']['MAE']:6.2f} (MRR={entry['RTN']['W4A4']['MRR']:.3f}, ZPR={entry['RTN']['W4A4']['ZPR_pct']:.1f}%)",
            flush=True,
        )
        del m; gc.collect(); torch.cuda.empty_cache()
    return out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["zip", "pet"], required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data"
    out_p = REPO_ROOT / "artifacts/milestone_e_tcsvt/multidataset_external_sweep.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    if args.suite == "zip":
        out.update(run_zip_suite(device, data_root))
    else:
        out.update(run_pet_suite(device, data_root))
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p} ({len(out)} multi-dataset models)")


if __name__ == "__main__":
    main()
