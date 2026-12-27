#!/usr/bin/env python3
"""
Clean full-split FP32 verification of official external crowd-counting checkpoints.
Enforces:
  - strict=True state_dict loading (after unwrapping 'state_dict' / 'model' / 'module.' if present)
  - exact official architectures (DM-Count VGG19, BL/Bayesian VGG19, CSRNet VGG16)
  - exact official preprocessing per dataset
  - full-split assertion (len(eval_imgs) == expected_n and mean_pred > 5.0)
  - OOM-safe inference_mode + per-image cleanup
"""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


def _make_vgg_layers(cfg: List, in_channels: int = 3, dilation: bool = False) -> nn.Sequential:
    layers: List[nn.Module] = []
    d_rate = 2 if dilation else 1
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv = nn.Conv2d(in_channels, v, kernel_size=3, padding=d_rate, dilation=d_rate)
            layers.extend([conv, nn.ReLU(inplace=True)])
            in_channels = v
    return nn.Sequential(*layers)


VGG19_E_NO_LAST_POOL = [
    64, 64, "M",
    128, 128, "M",
    256, 256, 256, 256, "M",
    512, 512, 512, 512, "M",
    512, 512, 512, 512,
]


class DMCountVGG19(nn.Module):
    """Official cvlab-stonybrook/DM-Count VGG19."""

    def __init__(self) -> None:
        super().__init__()
        self.features = _make_vgg_layers(VGG19_E_NO_LAST_POOL)
        self.reg_layer = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.density_layer = nn.Sequential(nn.Conv2d(128, 1, 1), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.reg_layer(x)
        return self.density_layer(x)


class BayesianVGG19(nn.Module):
    """Official ZhihengCV/Bayesian-Crowd-Counting VGG19."""

    def __init__(self) -> None:
        super().__init__()
        self.features = _make_vgg_layers(VGG19_E_NO_LAST_POOL)
        self.reg_layer = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.reg_layer(x)
        return torch.abs(x)


class CSRNet(nn.Module):
    """Official leeyeehoo/CSRNet-pytorch VGG16."""

    def __init__(self) -> None:
        super().__init__()
        self.frontend_feat = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]
        self.backend_feat = [512, 512, 512, 256, 128, 64]
        self.frontend = _make_vgg_layers(self.frontend_feat, in_channels=3, dilation=False)
        self.backend = _make_vgg_layers(self.backend_feat, in_channels=512, dilation=True)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x)
        x = self.backend(x)
        return self.output_layer(x)


def _unwrap_state_dict(ckpt: object) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint type: {type(ckpt)}")
    if any(k.startswith("module.") for k in ckpt.keys()):
        ckpt = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ckpt.items()}
    return ckpt


def _cal_new_size(im_h: int, im_w: int, min_size: Optional[int], max_size: Optional[int]) -> Tuple[int, int]:
    """Exact official cvlab-stonybrook/DM-Count preprocess_dataset.py cal_new_size.
    NOTE: Official DM-Count compares the SHORTER side against [min_size, max_size].
    """
    if min_size is None and max_size is None:
        return im_h, im_w
    h, w = im_h, im_w
    if h < w:
        if min_size is not None and h < min_size:
            ratio = float(min_size) / h
            h = min_size
            w = int(round(w * ratio))
        elif max_size is not None and h > max_size:
            ratio = float(max_size) / h
            h = max_size
            w = int(round(w * ratio))
    else:
        if min_size is not None and w < min_size:
            ratio = float(min_size) / w
            w = min_size
            h = int(round(h * ratio))
        elif max_size is not None and w > max_size:
            ratio = float(max_size) / w
            w = max_size
            h = int(round(h * ratio))
    return h, w


def eval_checkpoint(
    model_key: str,
    arch: str,
    ckpt_path: Path,
    manifest_path: Path,
    expected_n: int,
    min_size: Optional[int],
    max_size: Optional[int],
    published_mae: float,
    published_rmse: float,
    data_root: Path,
    device: torch.device,
) -> Dict:
    if arch == "dmcount":
        model: nn.Module = DMCountVGG19()
    elif arch == "bayesian":
        model = BayesianVGG19()
    elif arch == "csrnet":
        model = CSRNet()
    else:
        raise ValueError(f"Unknown arch: {arch}")

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _unwrap_state_dict(raw_ckpt)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    items = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(items) == expected_n, f"{model_key}: expected {expected_n} imgs, got {len(items)}"

    preds: List[float] = []
    gts: List[float] = []
    t0 = time.time()

    with torch.inference_mode():
        for it in items:
            rel = it["image"]
            img_path = (data_root.parent / rel) if rel.startswith("data/") else (data_root / rel)
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            nh, nw = _cal_new_size(h, w, min_size, max_size)
            if (nh, nw) != (h, w):
                img = img.resize((nw, nh), Image.BICUBIC)
            x = norm(img).unsqueeze(0).to(device)
            out = model(x)
            pred = float(out.sum().item())
            gt = float(len(it["points"]))
            preds.append(pred)
            gts.append(gt)
            del x, out

    dt = time.time() - t0
    preds_arr = np.asarray(preds, dtype=np.float64)
    gts_arr = np.asarray(gts, dtype=np.float64)
    mae = float(np.mean(np.abs(preds_arr - gts_arr)))
    rmse = float(np.sqrt(np.mean((preds_arr - gts_arr) ** 2)))
    mean_pred = float(np.mean(preds_arr))
    mean_gt = float(np.mean(gts_arr))
    assert mean_pred > 5.0, f"{model_key}: collapsed mean_pred={mean_pred:.3f}"

    rel_gap = abs(mae - published_mae) / max(published_mae, 1e-6) * 100.0
    status = "PASS" if rel_gap <= 15.0 else "CHECK"
    res = {
        "model_key": model_key,
        "arch": arch,
        "ckpt_path": str(ckpt_path),
        "n_imgs": len(items),
        "min_size": min_size,
        "max_size": max_size,
        "published_mae": published_mae,
        "published_rmse": published_rmse,
        "reproduced_mae": round(mae, 2),
        "reproduced_rmse": round(rmse, 2),
        "rel_gap_pct": round(rel_gap, 2),
        "mean_gt": round(mean_gt, 2),
        "mean_pred": round(mean_pred, 2),
        "elapsed_s": round(dt, 1),
        "status": status,
    }
    print(
        f"[{status}] {model_key:15s} | n={len(items):4d} | "
        f"MAE={mae:6.2f} (pub {published_mae:5.1f}, gap {rel_gap:4.1f}%) | "
        f"RMSE={rmse:6.2f} (pub {published_rmse:5.1f}) | "
        f"mean_pred={mean_pred:6.1f} / gt={mean_gt:6.1f} | {dt:.1f}s",
        flush=True,
    )

    model.cpu()
    del model, sd, raw_ckpt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    data_root = repo / "data"
    ext_root = repo / "pretrained_external"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("bl_qnrf_off", "bayesian", ext_root / "Bayesian/bl_qnrf_official.pth", data_root / "qnrf_test.jsonl", 334, 512, 2048, 88.7, 154.8),
        ("bl_sha_off", "bayesian", ext_root / "Bayesian/bl_sha_official.pth", data_root / "sha_a_test.jsonl", 182, None, None, 62.8, 101.8),
        ("bl_shb_off", "bayesian", ext_root / "Bayesian/bl_shb_official.pth", data_root / "shb_test.jsonl", 316, None, None, 7.7, 12.7),
        ("dmcount_sha", "dmcount", ext_root / "DM-Count/dmcount_sha.pth", data_root / "sha_a_test.jsonl", 182, None, None, 59.7, 95.7),
        ("dmcount_shb", "dmcount", ext_root / "DM-Count/dmcount_shb.pth", data_root / "shb_test.jsonl", 316, None, None, 7.4, 11.8),
        ("dmcount_qnrf", "dmcount", ext_root / "DM-Count/dmcount_qnrf.pth", data_root / "qnrf_test.jsonl", 334, 512, 2048, 85.6, 148.3),
        ("dmcount_nwpu", "dmcount", ext_root / "DM-Count/dmcount_nwpu.pth", data_root / "nwpu_val.jsonl", 500, 384, 1920, 70.5, 357.6),
        ("csrnet_sha_off", "csrnet", ext_root / "CSRNet/csrnet_sha_official.pth.tar", data_root / "sha_a_test.jsonl", 182, None, None, 66.4, 115.0),
        ("csrnet_shb_off", "csrnet", ext_root / "CSRNet/csrnet_shb_official.pth.tar", data_root / "shb_test.jsonl", 316, None, None, 10.6, 16.0),
    ]

    results = []
    for spec in specs:
        if args.only and spec[0] not in args.only:
            continue
        ckpt_path = spec[2]
        if not ckpt_path.exists():
            print(f"[MISSING] {spec[0]}: {ckpt_path}", flush=True)
            continue
        results.append(eval_checkpoint(*spec, data_root=data_root, device=device))

    if not args.only:
        out_path = ext_root / "verified_fp32_manifest.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved {len(results)} verified entries to {out_path}")


if __name__ == "__main__":
    main()
