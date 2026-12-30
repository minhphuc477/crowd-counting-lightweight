#!/usr/bin/env python3
"""Official ZIP-N (MobileNetV4-Conv-S, 3.37M) and ZIP-T (MobileNetV4-Conv-M, 12.40M) on SHA (n=182):
1. Strict FP32 reproduction
2. BN-folded 4-bit collapse diagnosis (W8A8 / W6A6 / W4A8 / W4A4 RTN, MRR, ZPR%)
3. Label-free (0 GT) Q-Ready vs KURE vs exact TWEO (CVPR'26)."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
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
ZIP_REPO = Path("/tmp/zip_n_repo")
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR), str(ZIP_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import get_model as build_zip_model  # noqa: E402
from probe_mpq_path import disable_inplace_activations  # noqa: E402
from probe_quantization import fold_conv_bn_in_place  # noqa: E402
from run_milestone_b_diagnosis import apply_rtn_inplace, load_manifest, xray_outliers  # noqa: E402
from convert_qready_universal import KURELoss  # noqa: E402
from rmr_v3.losses.quant_ablation_losses import (  # noqa: E402
    DualHingeAblationLoss,
    FP32MeasureDistillLoss,
    TWEODirectActSuppressionLoss,
)

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _open_rgb(it: Dict, data_root: Path) -> Image.Image:
    rel = it["image"]
    img_path = (data_root.parent / rel) if rel.startswith("data/") else (data_root / rel)
    return Image.open(img_path).convert("RGB")


def load_zip(ckpt_path: Path, device: torch.device) -> nn.Module:
    m = build_zip_model(model_info_path=str(ckpt_path))
    return m.to(device).eval()


@torch.inference_mode()
def eval_zip(
    model: nn.Module,
    items: List[Dict],
    data_root: Path,
    device: torch.device,
    fp32_preds: List[float] | None = None,
) -> Tuple[Dict[str, float], List[float]]:
    model.eval()
    preds: List[float] = []
    gts: List[float] = []
    for idx, it in enumerate(items):
        x = TRANSFORM(_open_rgb(it, data_root)).unsqueeze(0).to(device)
        _, _, h, w = x.shape
        if h < 224:
            nw = max(224, int(round(w * (224.0 / h))))
            x = F.interpolate(x, size=(224, nw), mode="bicubic", align_corners=False)
            _, _, h, w = x.shape
        if w < 224:
            nh = max(224, int(round(h * (224.0 / w))))
            x = F.interpolate(x, size=(nh, 224), mode="bicubic", align_corners=False)
        y = model(x)
        if isinstance(y, (tuple, list)):
            y = y[2] if len(y) > 2 else y[0]
        cnt = float(y.sum().item())
        preds.append(cnt)
        gts.append(float(it.get("count", len(it.get("points", [])))))
        del x, y
        if (idx + 1) % 32 == 0:
            torch.cuda.empty_cache()

    assert len(preds) == len(items)
    p_arr = np.array(preds, dtype=np.float64)
    g_arr = np.array(gts, dtype=np.float64)
    res = {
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
        res["MRR"] = 1.0
        res["ZPR_pct"] = 0.0
    return res, preds


def make_sha_crops(items: List[Dict], data_root: Path, n_samples: int = 64, bs: int = 8) -> List[torch.Tensor]:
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


def diagnose_zip(model_raw: nn.Module, test_items, calib_batches, data_root, device, bits_list) -> Dict:
    m_fold = copy.deepcopy(model_raw).to(device).eval()
    disable_inplace_activations(m_fold)
    n_fused = fold_conv_bn_in_place(m_fold)
    xray = xray_outliers(m_fold, calib_batches, device)
    fp32_res, fp32_p = eval_zip(m_fold, test_items, data_root, device)
    m_fold.cpu(); gc.collect(); torch.cuda.empty_cache()

    out = {
        "n_fused_bn": n_fused,
        "crest_max": xray["top3_weight"][0]["crest_max"],
        "top_w_layer": xray["top3_weight"][0]["layer"],
        "act_max_med": xray["top3_act"][0]["max_med"],
        "top_a_layer": xray["top3_act"][0]["layer"],
        "FP32": fp32_res,
        "RTN": {},
    }
    for tag, wb, ab in bits_list:
        mq = copy.deepcopy(m_fold).to(device).eval()
        disable_inplace_activations(mq)
        hooks = apply_rtn_inplace(mq, w_bits=wb, a_bits=ab, keep_first_last_8bit=True)
        q_res, _ = eval_zip(mq, test_items, data_root, device, fp32_preds=fp32_p)
        for h in hooks:
            h.remove()
        out["RTN"][tag] = q_res
        del mq; gc.collect(); torch.cuda.empty_cache()
    return out


def condition_zip(orig_ckpt: Path, tag: str, mode: str, train_items, data_root: Path, device: torch.device, epochs: int = 40, lr: float = 5e-5) -> nn.Module:
    teacher = load_zip(orig_ckpt, device)
    teacher.train()
    for m in teacher.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = load_zip(orig_ckpt, device)
    disable_inplace_activations(model)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

    if mode == "qready":
        reg = DualHingeAblationLoss(model, enable_w=True, enable_a=True, lambda_w=1.5, lambda_a=1.5, tau_w=3.0, tau_a=3.0).to(device)
    elif mode == "kure":
        reg = KURELoss(model, lambda_kure=1.0).to(device)
    elif mode == "tweo":
        reg = TWEODirectActSuppressionLoss(model, lambda_tweo=0.01, tau_abs=3.0, p=4.0).to(device)
    else:
        raise ValueError(mode)

    anc_loss = FP32MeasureDistillLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    ema = copy.deepcopy(model).eval()

    imgs_ram = [TRANSFORM(_open_rgb(it, data_root)) for it in train_items]
    rng = np.random.RandomState(42)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        order = rng.permutation(len(imgs_ram))
        d_sum, r_sum, nb = 0.0, 0.0, 0
        for i in range(0, len(order), 8):
            batch_idx = order[i:i + 8]
            if len(batch_idx) < 2:
                continue
            crops = []
            for j in batch_idx:
                x = imgs_ram[j]
                _, h, w = x.shape
                if h < 256 or w < 256:
                    x = F.pad(x, (0, max(0, 256 - w), 0, max(0, 256 - h)))
                    _, h, w = x.shape
                y0, x0 = rng.randint(0, h - 256 + 1), rng.randint(0, w - 256 + 1)
                crops.append(x[:, y0:y0 + 256, x0:x0 + 256])
            xb = torch.stack(crops, dim=0).to(device)

            with torch.no_grad():
                t_z, t_b, t_d = teacher(xb)[:3]
                t_zp = F.softmax(t_z, dim=1)
                t_bp = F.softmax(t_b, dim=1)

            opt.zero_grad(set_to_none=True)
            z, b, d = model(xb)[:3]
            l_kl = F.kl_div(F.log_softmax(z, dim=1), t_zp, reduction="batchmean") + F.kl_div(F.log_softmax(b, dim=1), t_bp, reduction="batchmean")
            l_m, _ = anc_loss(d, t_d)
            l_dist = l_kl + l_m
            l_reg, _ = reg(device)
            loss = l_dist + l_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
                for be, b_buf in zip(ema.buffers(), model.buffers()):
                    be.copy_(b_buf)
            d_sum += float(l_dist.item())
            r_sum += float(l_reg.item())
            nb += 1
        sched.step()
        if ep in (1, 10, 20, 30, epochs):
            print(f"Ep {ep:02d}/{epochs} [{tag}|{mode}] distill={d_sum/max(nb,1):.4f} reg={r_sum/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    if hasattr(reg, "remove_hooks"):
        reg.remove_hooks()
    del teacher, model, opt
    gc.collect(); torch.cuda.empty_cache()
    return ema.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data"
    train_items = load_manifest(data_root / "sha_a_train_all.jsonl")
    test_items = load_manifest(data_root / "sha_a_test.jsonl")
    calib_batches = make_sha_crops(train_items, data_root, n_samples=64, bs=8)

    specs = [
        ("zip_n_sha", REPO_ROOT / "pretrained_external/ZIP-N/sha_best_mae.pth"),
        ("zip_t_sha", REPO_ROOT / "pretrained_external/ZIP-N/zip_t_sha_best_mae.pth"),
    ]
    out = {}
    for tag, ckpt in specs:
        orig_m = load_zip(ckpt, device)
        n_params = sum(p.numel() for p in orig_m.parameters())
        print(f"\n=== {tag} ({getattr(orig_m, 'model_name', '')}) Params={n_params:,} ===", flush=True)
        entry = {"model_name": str(getattr(orig_m, "model_name", "")), "params": n_params}
        entry["orig"] = diagnose_zip(
            orig_m, test_items, calib_batches, data_root, device,
            [("W8A8", 8, 8), ("W6A6", 6, 6), ("W4A8", 4, 8), ("W4A4", 4, 4)],
        )
        print(f"[{tag}|orig]", json.dumps(entry["orig"]), flush=True)
        del orig_m; gc.collect(); torch.cuda.empty_cache()

        for mode in ("qready", "kure", "tweo"):
            ema_m = condition_zip(ckpt, tag, mode, train_items, data_root, device, epochs=args.epochs)
            save_dir = REPO_ROOT / f"runs_e_tcsvt/{tag}_{mode}"
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"ema_model": ema_m.state_dict()}, save_dir / "last.pt")
            entry[mode] = diagnose_zip(
                ema_m, test_items, calib_batches, data_root, device,
                [("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)],
            )
            print(f"[{tag}|{mode}]", json.dumps(entry[mode]), flush=True)
            del ema_m; gc.collect(); torch.cuda.empty_cache()
        out[tag] = entry

    out_p = REPO_ROOT / "artifacts/milestone_e_tcsvt/zip_nt_sha_diagnosis_and_qready.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
