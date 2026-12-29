#!/usr/bin/env python3
"""Milestone D+2: Transformer Crowd Counter (CLIP-EBC ViT-B/16) on NWPU-val (n=500).
1) Official strict=True FP32 reproduction
2) Outlier X-Ray across nn.Linear (qkv, proj, fc1, fc2) & nn.Conv2d
3) 4-bit collapse diagnosis (W8A8 / W4A8 / W4A4 RTN, first/last 8-bit)
4) Label-free Q-Ready Dual-Hinge extended to nn.Linear + nn.Conv2d (15 ep, 0 GT labels)
"""
from __future__ import annotations

import copy
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

CLIP_EBC_DIR = Path("/tmp/clip_ebc")
REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(CLIP_EBC_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import get_model  # noqa: E402
from utils import sliding_window_predict  # noqa: E402
from rmr_v3.losses.quant_ablation_losses import FP32MeasureDistillLoss  # noqa: E402

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_clip_ebc_vit(device: torch.device) -> nn.Module:
    cfg_dir = CLIP_EBC_DIR / "models" / "clip" / "_clip" / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    img_cfg = {
        "embed_dim": 512, "image_resolution": 224, "vision_layers": 12,
        "vision_width": 768, "vision_patch_size": 16, "vision_heads": 12,
    }
    txt_cfg = {
        "embed_dim": 512, "context_length": 77, "vocab_size": 49408,
        "transformer_width": 512, "transformer_heads": 8, "transformer_layers": 12,
    }
    (cfg_dir / "clip_image_encoder_vit_b_16.json").write_text(json.dumps(img_cfg, indent=2), encoding="utf-8")
    (cfg_dir / "clip_text_encoder_vit_b_16.json").write_text(json.dumps(txt_cfg, indent=2), encoding="utf-8")

    wdir = CLIP_EBC_DIR / "nwpu_weights" / "CLIP_EBC_ViT_B_16"
    sd = {k.replace("model.", ""): v for k, v in load_file(str(wdir / "model.safetensors")).items()}
    wt_dir = CLIP_EBC_DIR / "models" / "clip" / "_clip" / "weights"
    wt_dir.mkdir(parents=True, exist_ok=True)
    img_sd = {k[len("image_encoder."):]: v for k, v in sd.items() if k.startswith("image_encoder.")}
    txt_sd = {k[len("text_encoder."):]: v for k, v in sd.items() if k.startswith("text_encoder.")}
    torch.save(img_sd, wt_dir / "clip_image_encoder_vit_b_16.pth")
    torch.save(txt_sd, wt_dir / "clip_text_encoder_vit_b_16.pth")

    cfg = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
    model = get_model(
        backbone=cfg["backbone"],
        input_size=cfg["input_size"],
        reduction=cfg["reduction"],
        bins=[(float(b[0]), float(b[1])) for b in cfg["bins"]],
        anchor_points=[float(p) for p in cfg["anchor_points"]],
        prompt_type=cfg["prompt_type"],
        num_vpt=cfg["num_vpt"],
        vpt_drop=cfg["vpt_drop"],
        deep_vpt=cfg["deep_vpt"],
    )
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def load_manifest(path: Path) -> List[Dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def load_img_tensor(it: Dict, data_root: Path, max_size: int = 2048, min_size: int = 224) -> torch.Tensor:
    raw_p = it.get("image") or it.get("image_path") or it.get("img_path") or it.get("path")
    p = Path(raw_p)
    if not p.is_absolute() and not p.exists():
        p = data_root / raw_p
    if not p.exists():
        p = REPO_ROOT / raw_p
    img = Image.open(p).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        sc = max_size / float(max(w, h))
        w, h = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        img = img.resize((w, h), Image.BICUBIC)
    if min(w, h) < min_size:
        sc = min_size / float(min(w, h))
        w, h = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        img = img.resize((w, h), Image.BICUBIC)
    t = TF.to_tensor(img)
    return TF.normalize(t, mean=MEAN, std=STD)


def get_quant_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Collect image-encoder Conv2d & Linear layers (exclude frozen text encoder)."""
    layers = []
    for name, mod in model.named_modules():
        if "text" in name.lower():
            continue
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            layers.append((name, mod))
    return layers


@torch.inference_mode()
def xray_vit(model: nn.Module, calib_x: torch.Tensor, device: torch.device) -> Dict:
    model.to(device).eval()
    layers = get_quant_layers(model)
    w_stats = []
    for name, mod in layers:
        w = mod.weight.detach().float()
        wf = w.reshape(w.shape[0], -1)
        if wf.shape[1] < 4:
            continue
        rms = (wf.pow(2).mean(dim=1) + 1e-12).sqrt()
        crest = wf.abs().amax(dim=1) / rms
        w_stats.append({"layer": name, "type": type(mod).__name__, "crest_max": round(float(crest.max().item()), 2)})
    w_stats.sort(key=lambda d: d["crest_max"], reverse=True)

    act_max: Dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod in layers:
        def _mk(n: str):
            def _h(_m, inp):
                x = inp[0].detach().float()
                if x.ndim == 4:
                    c = x.abs().amax(dim=(0, 2, 3)).cpu()
                elif x.ndim == 3:
                    c = x.abs().amax(dim=(0, 1)).cpu()
                else:
                    c = x.abs().amax(dim=0).cpu()
                act_max[n] = c if n not in act_max else torch.maximum(act_max[n], c)
            return _h
        hooks.append(mod.register_forward_pre_hook(_mk(name)))

    for i in range(0, calib_x.shape[0], 8):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(calib_x[i : i + 8].to(device))
    for h in hooks:
        h.remove()

    a_stats = []
    for name, c in act_max.items():
        cm = float(c.max().item())
        cd = max(float(c.median().item()), 1e-8)
        a_stats.append({"layer": name, "max_med": round(cm / cd, 2), "ch_max": round(cm, 2)})
    a_stats.sort(key=lambda d: d["max_med"], reverse=True)
    return {"top3_weight": w_stats[:3], "top3_act": a_stats[:3]}


def apply_vit_rtn_inplace(model: nn.Module, w_bits: int, a_bits: int) -> List:
    layers = get_quant_layers(model)
    first_n, last_n = layers[0][0], layers[-1][0]
    hooks = []
    for name, mod in layers:
        wb = 8 if name in (first_n, last_n) else w_bits
        ab = 8 if name in (first_n, last_n) else a_bits
        wqmax = (1 << (wb - 1)) - 1
        w = mod.weight.data.float()
        dims = tuple(range(1, w.ndim))
        s = w.abs().amax(dim=dims, keepdim=True).clamp(min=1e-8) / wqmax
        mod.weight.data = ((w / s).round().clamp(-wqmax - 1, wqmax) * s).to(mod.weight.dtype)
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


@torch.inference_mode()
def eval_vit(model: nn.Module, items: List[Dict], data_root: Path, device: torch.device, fp32_preds=None):
    model.to(device).eval()
    preds, gts = [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for idx, it in enumerate(items):
            x = load_img_tensor(it, data_root).unsqueeze(0).to(device)
            dmap = sliding_window_predict(model, x, 224, 224)
            preds.append(float(dmap.float().sum().item()))
            gts.append(float(len(it["points"])))
            del x, dmap
            if (idx + 1) % 32 == 0:
                torch.cuda.empty_cache()
    p, g = np.asarray(preds, dtype=np.float64), np.asarray(gts, dtype=np.float64)
    mae = float(np.mean(np.abs(p - g)))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    res = {"n_imgs": len(items), "MAE": round(mae, 2), "RMSE": round(rmse, 2), "mean_pred": round(float(p.mean()), 2)}
    if fp32_preds is not None:
        fp_mae = float(np.mean(np.abs(fp32_preds - g)))
        res["dMAE"] = round(mae - fp_mae, 2)
        res["dMAE_pct"] = round((mae - fp_mae) / max(fp_mae, 1e-6) * 100.0, 2)
        res["MRR"] = round(float(p.sum() / max(float(fp32_preds.sum()), 1e-6)), 4)
        pos = g > 0
        res["ZPR_pct"] = round(float(np.mean(p[pos] < 0.1 * fp32_preds[pos]) * 100.0), 2) if np.any(pos) else 0.0
    return res, p


class UnlabeledCrop224(Dataset):
    def __init__(self, items: List[Dict], data_root: Path):
        self.items = items
        self.data_root = data_root

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        t = load_img_tensor(self.items[idx], self.data_root, max_size=1024, min_size=224)
        _, h, w = t.shape
        y0 = random.randint(0, max(0, h - 224))
        x0 = random.randint(0, max(0, w - 224))
        return t[:, y0 : y0 + 224, x0 : x0 + 224]


def run_vit_qready(orig_m: nn.Module, train_items: List[Dict], data_root: Path, device: torch.device, epochs: int = 10) -> nn.Module:
    """Label-free Q-Ready Dual-Hinge extended to nn.Linear + nn.Conv2d."""
    model = copy.deepcopy(orig_m).to(device)
    orig_m.to(device).eval()
    for p in orig_m.parameters():
        p.requires_grad_(False)
    for n, p in model.named_parameters():
        p.requires_grad_("text" not in n.lower())

    layers = get_quant_layers(model)
    w_layers = layers[1:-1]
    a_layers = layers[1:]

    act_terms: List[torch.Tensor] = []
    hooks = []
    tau_w, tau_a = 3.0, 3.0
    for _, mod in a_layers:
        def _h(_m, inp):
            if not torch.is_grad_enabled():
                return
            x = inp[0].float()
            ch_max = x.abs().amax(dim=(0, 2, 3)) if x.ndim == 4 else (x.abs().amax(dim=(0, 1)) if x.ndim == 3 else x.abs().amax(dim=0))
            ch_med = ch_max.detach().median().clamp(min=1e-3)
            ch_ex = F.relu(ch_max / ch_med - tau_a)
            n_ch = (ch_ex > 0).float().sum()
            if n_ch > 0:
                act_terms.append(F.smooth_l1_loss(ch_ex, torch.zeros_like(ch_ex), reduction="sum", beta=1.0) / n_ch)
        hooks.append(mod.register_forward_pre_hook(_h))

    ds = UnlabeledCrop224(train_items[:400], data_root)
    loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=4, drop_last=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5, weight_decay=0.0)
    distill_fn = FP32MeasureDistillLoss()

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_d, tot_q = 0.0, 0.0
        for xb in loader:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            act_terms.clear()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y0 = orig_m(xb)
                y0 = y0[1] if isinstance(y0, tuple) else y0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y1 = model(xb)
                y1 = y1[1] if isinstance(y1, tuple) else y1
            l_d, _ = distill_fn(y1, y0)
            w_terms = []
            for _, mod in w_layers:
                wf = mod.weight.float().reshape(mod.weight.shape[0], -1)
                if wf.shape[1] < 4:
                    continue
                rms = (wf.pow(2).mean(dim=1) + 1e-6).sqrt()
                ex = F.relu(wf.abs().amax(dim=1) / rms - tau_w)
                nv = (ex > 0).float().sum()
                if nv > 0:
                    w_terms.append(F.smooth_l1_loss(ex, torch.zeros_like(ex), reduction="sum", beta=1.0) / nv)
            l_w = torch.stack(w_terms).mean() if w_terms else torch.zeros((), device=device)
            l_a = torch.stack(act_terms).mean() if act_terms else torch.zeros((), device=device)
            loss = l_d + 1.5 * l_w + 1.5 * l_a
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_d += float(l_d.item())
            tot_q += float((1.5 * l_w + 1.5 * l_a).item())
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [ViT Q-Ready] Ep {ep:02d}/{epochs} | distill={tot_d/len(loader):.3f} | qr={tot_q/len(loader):.3f} | {time.time()-t0:.0f}s", flush=True)

    for h in hooks:
        h.remove()
    return model.eval()


def main():
    dev = torch.device("cuda")
    data_root = REPO_ROOT / "data"
    train_items = load_manifest(data_root / "nwpu_train.jsonl")
    val_items = load_manifest(data_root / "nwpu_val.jsonl")

    calib_x = torch.stack([UnlabeledCrop224(train_items, data_root)[i] for i in range(32)], dim=0)
    out = {}

    m_orig = load_clip_ebc_vit(dev)
    out["orig_xray"] = xray_vit(m_orig, calib_x, dev)
    fp32_res, fp32_p = eval_vit(m_orig, val_items, data_root, dev)
    out["orig_FP32"] = fp32_res
    print(f"[Orig CLIP-EBC ViT-B/16] FP32 MAE={fp32_res['MAE']} (n={fp32_res['n_imgs']}) | TopW={out['orig_xray']['top3_weight'][0]} | TopA={out['orig_xray']['top3_act'][0]}", flush=True)

    out["orig_RTN"] = {}
    for tag, wb, ab in [("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)]:
        mq = copy.deepcopy(m_orig).to(dev).eval()
        hooks = apply_vit_rtn_inplace(mq, wb, ab)
        q_res, _ = eval_vit(mq, val_items, data_root, dev, fp32_preds=fp32_p)
        for h in hooks:
            h.remove()
        out["orig_RTN"][tag] = q_res
        print(f"  [Orig {tag} RTN] MAE={q_res['MAE']} | dMAE={q_res['dMAE']} ({q_res['dMAE_pct']}%) | MRR={q_res['MRR']} | ZPR={q_res['ZPR_pct']}%", flush=True)
        del mq
        gc.collect()
        torch.cuda.empty_cache()

    # Label-free Q-Ready (10 epochs)
    m_qr = run_vit_qready(m_orig, train_items, data_root, dev, epochs=10)
    out["qready_xray"] = xray_vit(m_qr, calib_x, dev)
    qr_fp32, qr_p = eval_vit(m_qr, val_items, data_root, dev)
    out["qready_FP32"] = qr_fp32
    print(f"[Q-Ready CLIP-EBC ViT-B/16] FP32 MAE={qr_fp32['MAE']} | TopW={out['qready_xray']['top3_weight'][0]} | TopA={out['qready_xray']['top3_act'][0]}", flush=True)

    out["qready_RTN"] = {}
    for tag, wb, ab in [("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)]:
        mq = copy.deepcopy(m_qr).to(dev).eval()
        hooks = apply_vit_rtn_inplace(mq, wb, ab)
        q_res, _ = eval_vit(mq, val_items, data_root, dev, fp32_preds=qr_p)
        for h in hooks:
            h.remove()
        out["qready_RTN"][tag] = q_res
        print(f"  [Q-Ready {tag} RTN] MAE={q_res['MAE']} | dMAE={q_res['dMAE']} ({q_res['dMAE_pct']}%) | MRR={q_res['MRR']} | ZPR={q_res['ZPR_pct']}%", flush=True)
        del mq
        gc.collect()
        torch.cuda.empty_cache()

    out_path = REPO_ROOT / "artifacts" / "milestone_d_plus2" / "clip_ebc_vit_b16_nwpu.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
