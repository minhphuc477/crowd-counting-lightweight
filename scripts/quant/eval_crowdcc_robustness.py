#!/usr/bin/env python3
"""Milestone D Step D3: CrowdCC (WACV 2027) Edge Corruption Robustness Evaluation."""
from __future__ import annotations

import gc
import io
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from probe_mpq_path import disable_inplace_activations, fold_conv_bn_in_place  # noqa: E402
from probe_quantization import extract_density_map  # noqa: E402
from train_lsq_qat import LSQConv2d, wrap_model_lsq  # noqa: E402


NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def apply_corruption(img: Image.Image, kind: str, seed: int = 42) -> Image.Image:
    if kind == "clean":
        return img
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if kind == "noise":
        rng = np.random.RandomState(seed)
        arr = np.clip(arr + rng.normal(0.0, 0.08, arr.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray((arr * 255.0).astype(np.uint8))
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))
    if kind == "lowlight":
        arr = np.clip(np.power(arr * 0.45, 1.8), 0.0, 1.0)
        return Image.fromarray((arr * 255.0).astype(np.uint8))
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=25)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "fog":
        arr = np.clip(arr * 0.5 + 0.15, 0.0, 1.0)
        return Image.fromarray((arr * 255.0).astype(np.uint8))
    raise ValueError(kind)


@torch.inference_mode()
def eval_corruptions(model: nn.Module, items: List[Dict], data_root: Path, device: torch.device) -> Dict:
    model.to(device).eval()
    corruptions = ["clean", "noise", "blur", "lowlight", "jpeg", "fog"]
    res: Dict[str, Dict] = {}
    clean_preds = None

    for c in corruptions:
        preds, gts = [], []
        for idx, it in enumerate(items):
            rel = it["image"]
            p = (data_root.parent / rel) if rel.startswith("data/") else (data_root / rel)
            img = Image.open(p).convert("RGB")
            w, h = img.size
            if max(h, w) > 2048:
                sc = 2048.0 / max(h, w)
                img = img.resize((int(round(w * sc)), int(round(h * sc))), Image.BICUBIC)
            img_c = apply_corruption(img, c, seed=42 + idx)
            x = NORM(img_c).unsqueeze(0).to(device)
            out = extract_density_map(model(x))
            preds.append(float(out.sum().item()))
            gts.append(float(len(it["points"])))
            del x, out
        pa, ga = np.asarray(preds), np.asarray(gts)
        if c == "clean":
            clean_preds = pa
        mae = round(float(np.mean(np.abs(pa - ga))), 2)
        mrr = round(float(pa.sum() / max(float(clean_preds.sum()), 1e-6)), 4)
        res[c] = {"MAE": mae, "MRR": mrr}
    res["mCE"] = round(float(np.mean([res[c]["MAE"] for c in corruptions[1:]])), 2)
    return res


def load_lsq_model(cfg_p: Path, base_ckpt: Path, lsq_ckpt: Path, device: torch.device) -> nn.Module:
    m, _, _, _ = load_model_from_ckpt(base_ckpt, device, use_ema=True, config_path=str(cfg_p))
    disable_inplace_activations(m)
    fold_conv_bn_in_place(m)
    wrap_model_lsq(m, w_bits=4, a_bits=4, keep_first_last_8bit=True)
    sd = torch.load(lsq_ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(sd["model"], strict=True)
    return m.to(device).eval()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data"
    out_dir = REPO_ROOT / "artifacts" / "milestone_d"
    out_dir.mkdir(parents=True, exist_ok=True)

    jhu_all = [json.loads(l) for l in (data_root / "jhu_test.jsonl").read_text().splitlines() if l.strip()]
    jhu_counts = np.array([len(it["points"]) for it in jhu_all])
    jhu_items = [jhu_all[int(i)] for i in np.argsort(jhu_counts)[np.linspace(0, len(jhu_all) - 1, 200).astype(int)]]
    qnrf_items = [json.loads(l) for l in (data_root / "qnrf_test.jsonl").read_text().splitlines() if l.strip()]

    results = {"JHU_200": {}, "QNRF_334": {}}

    # JHU++ (200 stratified)
    jhu_std_cfg = REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/resolved_config.yaml"
    jhu_std_ckpt = REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt"
    jhu_qr_cfg = REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/resolved_config.yaml"
    jhu_qr_ckpt = REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt"

    for label, loader_fn in [
        ("Std_FP32", lambda: load_model_from_ckpt(jhu_std_ckpt, device, use_ema=True, config_path=str(jhu_std_cfg))[0]),
        ("QReady_FP32", lambda: load_model_from_ckpt(jhu_qr_ckpt, device, use_ema=True, config_path=str(jhu_qr_cfg))[0]),
        ("Std_W4A4_LSQ", lambda: load_lsq_model(jhu_std_cfg, jhu_std_ckpt, REPO_ROOT / "artifacts/milestone_a/lsq50_jhu_direct/best_val_mae.pt", device)),
        ("QReady_W4A4_LSQ", lambda: load_lsq_model(jhu_qr_cfg, jhu_qr_ckpt, REPO_ROOT / "artifacts/milestone_a/lsq50_jhu_qready/best_val_mae.pt", device)),
    ]:
        m = loader_fn()
        r = eval_corruptions(m, jhu_items, data_root, device)
        results["JHU_200"][label] = r
        print(f"  [JHU {label:15s}] Clean={r['clean']['MAE']} | mCE={r['mCE']} | Noise={r['noise']['MAE']} Blur={r['blur']['MAE']} LowL={r['lowlight']['MAE']} JPEG={r['jpeg']['MAE']} Fog={r['fog']['MAE']}", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    # QNRF (334 full)
    qnrf_std_cfg = REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_qnrf_hdc_std_s42/resolved_config.yaml"
    qnrf_std_ckpt = REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_qnrf_hdc_std_s42/best_val_mae.pt"
    qnrf_qr_cfg = REPO_ROOT / "runs_fixed/diagnostics/qready_v2/qnrf_mv4_s42/resolved_config.yaml"
    qnrf_qr_ckpt = REPO_ROOT / "runs_fixed/diagnostics/qready_v2/qnrf_mv4_s42/best_val_mae.pt"

    for label, loader_fn in [
        ("Std_FP32", lambda: load_model_from_ckpt(qnrf_std_ckpt, device, use_ema=True, config_path=str(qnrf_std_cfg))[0]),
        ("QReady_FP32", lambda: load_model_from_ckpt(qnrf_qr_ckpt, device, use_ema=True, config_path=str(qnrf_qr_cfg))[0]),
        ("Std_W4A4_LSQ", lambda: load_lsq_model(qnrf_std_cfg, qnrf_std_ckpt, REPO_ROOT / "artifacts/milestone_a/lsq50_qnrf_direct/best_val_mae.pt", device)),
        ("QReady_W4A4_LSQ", lambda: load_lsq_model(qnrf_qr_cfg, qnrf_qr_ckpt, REPO_ROOT / "artifacts/milestone_a/lsq50_qnrf_qready_v2/best_val_mae.pt", device)),
    ]:
        m = loader_fn()
        r = eval_corruptions(m, qnrf_items, data_root, device)
        results["QNRF_334"][label] = r
        print(f"  [QNRF {label:15s}] Clean={r['clean']['MAE']} | mCE={r['mCE']} | Noise={r['noise']['MAE']} Blur={r['blur']['MAE']} LowL={r['lowlight']['MAE']} JPEG={r['jpeg']['MAE']} Fog={r['fog']['MAE']}", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "d3_crowdcc_robustness.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'd3_crowdcc_robustness.json'}")


if __name__ == "__main__":
    main()
