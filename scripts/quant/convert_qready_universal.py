#!/usr/bin/env python3
"""
Milestone D+1: Universal Label-Free Converter (0 GT dot labels!) for ALL architectures
(rmr / MobileNetV4-S, bl, dmcount, csrnet) and ALL 7 modes:
  - distill_only, weight_only, act_only, kure, tweo, qready, lsq_qat (FixedLSQQuantConv2d)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from rmr_v3.losses.quant_ablation_losses import (  # noqa: E402
    DualHingeAblationLoss,
    FP32MeasureDistillLoss,
    TWEODirectActSuppressionLoss,
)
from probe_mpq_path import disable_inplace_activations, fold_conv_bn_in_place  # noqa: E402
from probe_quantization import ActivationObserver, extract_density_map  # noqa: E402

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class UnlabeledCrowdCropDataset(Dataset):
    def __init__(self, manifest_path: str, crop_size: int = 512, min_size: int = 512, max_size: int = 2048):
        self.paths: List[str] = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                it = json.loads(line)
                p = it.get("image_path") or it.get("image") or it.get("img_path") or it.get("path")
                if not Path(p).is_absolute() and not Path(p).exists():
                    cand1 = REPO_ROOT / p
                    cand2 = REPO_ROOT / "data" / p
                    if cand1.exists():
                        p = str(cand1)
                    elif cand2.exists():
                        p = str(cand2)
                self.paths.append(p)
        self.crop_size = crop_size
        self.min_size = min_size
        self.max_size = max_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("RGB")
        w, h = img.size
        if self.max_size > 0 and max(h, w) > self.max_size:
            sc = self.max_size / float(max(h, w))
            w, h = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
            img = img.resize((w, h), Image.BICUBIC)
        if self.min_size > 0 and min(h, w) < self.min_size:
            sc = self.min_size / float(min(h, w))
            w, h = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
            img = img.resize((w, h), Image.BICUBIC)

        cs = self.crop_size
        y0 = random.randint(0, h - cs) if h > cs else 0
        x0 = random.randint(0, w - cs) if w > cs else 0
        img = img.crop((x0, y0, x0 + min(w, cs), y0 + min(h, cs)))
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)
        t = (t - IMAGENET_MEAN) / IMAGENET_STD
        _, ch, cw = t.shape
        if ch < cs or cw < cs:
            t = F.pad(t, (0, max(0, cs - cw), 0, max(0, cs - ch)), value=0.0)
        return t


class KURELoss(nn.Module):
    """KURE (Shkolnik et al., NeurIPS 2020): |Kurtosis(W) - 1.8|."""

    def __init__(self, model: nn.Module, lambda_kure: float = 1.0, target_kurt: float = 1.8):
        super().__init__()
        self.lambda_kure = lambda_kure
        self.target_kurt = target_kurt
        all_convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
        self.target_convs = all_convs[1:-1] if len(all_convs) > 2 else all_convs

    def clear(self) -> None:
        pass

    def remove_hooks(self) -> None:
        pass

    def forward(self, device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            terms = []
            max_crest = 0.0
            for _, conv in self.target_convs:
                wf = conv.weight.float().reshape(conv.weight.shape[0], -1)
                if wf.shape[1] < 4:
                    continue
                c = wf - wf.mean(dim=1, keepdim=True)
                var = c.pow(2).mean(dim=1).clamp(min=1e-6)
                kurt = (c.pow(4).mean(dim=1) / var.pow(2)).clamp(max=100.0)
                terms.append((kurt - self.target_kurt).abs().mean())
                rms = (wf.pow(2).mean(dim=1) + 1e-6).sqrt()
                max_crest = max(max_crest, float((wf.abs().amax(dim=1) / rms).detach().max().item()))
            l_k = torch.stack(terms).mean() if terms else torch.zeros((), device=device)
            tot = self.lambda_kure * l_k
            return tot, {"qr": float(tot.detach().item()), "crest": max_crest, "act": 0.0}


def _grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def _round_ste(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


@torch.no_grad()
def compute_wide_mse_weight_scale(w: torch.Tensor, bits: int, alpha_min: float = 0.15, steps: int = 25) -> torch.Tensor:
    wf = w.detach().float()
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    w_max = wf.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    best_s = w_max / float(qmax)
    best_err = torch.full((wf.shape[0], 1, 1, 1), float("inf"), device=wf.device)
    for alpha in np.linspace(alpha_min, 1.0, steps):
        s = (w_max * float(alpha)) / float(qmax)
        q = torch.clamp(torch.round(wf / s), qmin, qmax) * s
        err = (wf - q).pow(2).mean(dim=(1, 2, 3), keepdim=True)
        mask = err < best_err
        best_err = torch.where(mask, err, best_err)
        best_s = torch.where(mask, s, best_s)
    return best_s.clamp(min=1e-6)


class FixedLSQQuantConv2d(nn.Module):
    """Fixed LSQ-QAT for VGG19/MV4: wide-MSE per-channel weight init + MSE act init + per-channel grad_scale."""

    def __init__(self, conv: nn.Conv2d, w_bits: int, a_bits: int, init_w_scale: torch.Tensor, init_a_scale: float, init_a_zp: float):
        super().__init__()
        self.conv = conv
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.w_qmin = -(1 << (w_bits - 1))
        self.w_qmax = (1 << (w_bits - 1)) - 1
        self.a_qmin = 0
        self.a_qmax = (1 << a_bits) - 1

        self.w_scale = nn.Parameter(init_w_scale.detach().clone().float().clamp(min=1e-6))
        self.a_scale = nn.Parameter(torch.tensor(max(float(init_a_scale), 1e-6), dtype=torch.float32))
        self.register_buffer("a_zp", torch.tensor(float(init_a_zp), dtype=torch.float32))

    def get_quantized_weight(self) -> torch.Tensor:
        w = self.conv.weight.float()
        k_per_ch = float(w[0].numel())
        g = 1.0 / math.sqrt(max(k_per_ch * self.w_qmax, 1.0))
        s = _grad_scale(self.w_scale.float().abs().clamp(min=1e-6), g)
        w_int = torch.clamp(_round_ste(w / s), self.w_qmin, self.w_qmax)
        return (w_int * s).to(self.conv.weight.dtype)

    def verify_hard(self) -> None:
        with torch.no_grad():
            s = self.w_scale.float().abs().clamp(min=1e-6)
            q = self.get_quantized_weight().float() / s
            assert (q - q.round()).abs().max().item() < 1e-4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        ga = 1.0 / math.sqrt(max(float(xf.numel()) * self.a_qmax, 1.0))
        sa = _grad_scale(self.a_scale.float().abs().clamp(min=1e-6), ga)
        zp = torch.clamp(_round_ste(self.a_zp.float()), float(self.a_qmin), float(self.a_qmax))
        xq = ((torch.clamp(_round_ste(xf / sa) + zp, float(self.a_qmin), float(self.a_qmax)) - zp) * sa).to(x.dtype)
        wq = self.get_quantized_weight()
        return F.conv2d(xq, wq, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)


@torch.no_grad()
def wrap_model_for_fixed_lsq(model: nn.Module, calib_batches: List[torch.Tensor], w_bits: int = 4, a_bits: int = 4) -> nn.Module:
    model = copy.deepcopy(model).eval()
    disable_inplace_activations(model)
    fold_conv_bn_in_place(model)

    ordered: List[str] = []
    observers: Dict[str, ActivationObserver] = {}
    hooks = []
    conv_names = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    first_n, last_n = conv_names[0], conv_names[-1]

    for n, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            ab = 8 if n in (first_n, last_n) else a_bits
            obs = ActivationObserver(bits=ab, method="mse")
            observers[n] = obs
            def _mk(name: str, ob: ActivationObserver):
                def _h(_mod, inp):
                    if name not in ordered:
                        ordered.append(name)
                    ob.observe(inp[0].detach().float())
                return _h
            hooks.append(m.register_forward_pre_hook(_mk(n, obs)))

    for xb in calib_batches:
        _ = model(xb)
    for h in hooks:
        h.remove()

    def _replace(parent: nn.Module, prefix: str = ""):
        for cname, child in list(parent.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, nn.Conv2d) and full in observers:
                wb, ab = (8, 8) if full in (first_n, last_n) else (w_bits, a_bits)
                init_ws = compute_wide_mse_weight_scale(child.weight, wb, alpha_min=0.15)
                ob = observers[full]
                ob.finalize()
                a_s = float(ob.scale) if ob.scale is not None else 0.1
                a_z = float(ob.zero_point) if ob.zero_point is not None else 0.0
                setattr(parent, cname, FixedLSQQuantConv2d(child, wb, ab, init_ws, a_s, a_z))
            else:
                _replace(child, full)

    _replace(model)
    return model


@torch.no_grad()
def update_ema(ema_model: nn.Module, src_model: nn.Module, decay: float = 0.995) -> None:
    for pe, ps in zip(ema_model.parameters(), src_model.parameters()):
        pe.mul_(decay).add_(ps, alpha=1.0 - decay)
    for be, bs in zip(ema_model.buffers(), src_model.buffers()):
        if be.dtype.is_floating_point:
            be.mul_(decay).add_(bs, alpha=1.0 - decay)
        else:
            be.copy_(bs)


def load_verified_model(arch: str, ckpt_path: str, device: torch.device, config_path: Optional[str] = None) -> nn.Module:
    if arch == "rmr":
        assert config_path is not None, "--config required for --arch rmr"
        model, _, _, _ = load_model_from_ckpt(Path(ckpt_path), device, use_ema=True, config_path=config_path)
    else:
        from scripts.external_models.loaders import build_and_load_strict
        model = build_and_load_strict(arch=arch, ckpt_path=ckpt_path, device=device)
    disable_inplace_activations(model)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description="Milestone D+1 Universal Label-Free Converter")
    parser.add_argument("--arch", required=True, choices=["rmr", "bl", "dmcount", "csrnet"])
    parser.add_argument("--config", default=None, help="Required for --arch rmr")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--mode", required=True, choices=["distill_only", "weight_only", "act_only", "kure", "tweo", "qready", "lsq_qat"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-scale", type=float, default=2e-3)
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--lambda-w", type=float, default=1.5)
    parser.add_argument("--lambda-a", type=float, default=1.5)
    parser.add_argument("--tau-w", type=float, default=3.0)
    parser.add_argument("--tau-a", type=float, default=3.0)
    parser.add_argument("--lambda-kure", type=float, default=1.0)
    parser.add_argument("--lambda-tweo", type=float, default=1.5)
    parser.add_argument("--tau-abs", type=float, default=6.0)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_fp32 = load_verified_model(args.arch, args.checkpoint, device, config_path=args.config).eval()
    for p in orig_fp32.parameters():
        p.requires_grad_(False)

    ds = UnlabeledCrowdCropDataset(args.train_manifest, crop_size=512, min_size=args.min_size, max_size=args.max_size)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    if args.mode == "lsq_qat":
        calib_batches = []
        for idx, xb in enumerate(loader):
            calib_batches.append(xb.to(device))
            if idx >= 1:  # 16 images (2 batches of 8)
                break
        model = wrap_model_for_fixed_lsq(orig_fp32, calib_batches, w_bits=4, a_bits=4).to(device)
        reg_loss = None
        scale_params, main_params = [], []
        for n, p in model.named_parameters():
            (scale_params if any(k in n for k in ("w_scale", "a_scale", "a_zp")) else main_params).append(p)
        opt = torch.optim.AdamW(
            [
                {"params": main_params, "lr": args.lr, "weight_decay": 1e-4},
                {"params": scale_params, "lr": args.lr_scale, "weight_decay": 0.0},
            ]
        )
    else:
        model = copy.deepcopy(orig_fp32).to(device)
        for p in model.parameters():
            p.requires_grad_(True)
        if args.mode == "distill_only":
            reg_loss = DualHingeAblationLoss(model, enable_w=False, enable_a=False)
        elif args.mode == "weight_only":
            reg_loss = DualHingeAblationLoss(model, enable_w=True, enable_a=False, lambda_w=args.lambda_w, tau_w=args.tau_w)
        elif args.mode == "act_only":
            reg_loss = DualHingeAblationLoss(model, enable_w=False, enable_a=True, lambda_a=args.lambda_a, tau_a=args.tau_a)
        elif args.mode == "qready":
            reg_loss = DualHingeAblationLoss(model, enable_w=True, enable_a=True, lambda_w=args.lambda_w, lambda_a=args.lambda_a, tau_w=args.tau_w, tau_a=args.tau_a)
        elif args.mode == "kure":
            reg_loss = KURELoss(model, args.lambda_kure)
        elif args.mode == "tweo":
            reg_loss = TWEODirectActSuppressionLoss(model, args.lambda_tweo, args.tau_abs)
        else:
            raise ValueError(args.mode)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    ema_model = copy.deepcopy(model).eval()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    distill_fn = FP32MeasureDistillLoss()

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for _m in model.modules():
            if isinstance(_m, nn.BatchNorm2d):
                _m.eval()
        tot_d, tot_q, last_c, last_a = 0.0, 0.0, 0.0, 0.0
        for xb in loader:
            xb = xb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                y_orig = extract_density_map(orig_fp32(xb))
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                y_cur = extract_density_map(model(xb))

            l_dist, dlog = distill_fn(y_cur, y_orig)
            if reg_loss is not None:
                l_reg, rlog = reg_loss(device)
                loss = l_dist + l_reg
                tot_q += rlog["qr"]
                last_c, last_a = rlog["crest"], rlog["act"]
            else:
                loss = l_dist

            loss.backward()
            assert torch.isfinite(loss), f"Non-finite loss at ep {ep}: distill={dlog}, loss={loss.item()}"
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            update_ema(ema_model, model, decay=args.ema_decay)
            tot_d += dlog["distill"]

        sched.step()
        n_st = max(len(loader), 1)
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"Ep {ep:02d}/{args.epochs} [{args.arch}|{args.mode}] | "
                f"distill={tot_d/n_st:.3f} | qr={tot_q/n_st:.3f} | crest={last_c:.2f} | act={last_a:.2f}x | {time.time()-t0:.0f}s",
                flush=True,
            )

    if reg_loss is not None:
        reg_loss.remove_hooks()
    if args.mode == "lsq_qat":
        for m in ema_model.modules():
            if isinstance(m, FixedLSQQuantConv2d):
                m.verify_hard()

    save_path = out_dir / "last.pt"
    torch.save({"ema_model": ema_model.state_dict(), "args": vars(args)}, save_path)
    print(f"Saved converted checkpoint to {save_path}", flush=True)


if __name__ == "__main__":
    main()
