#!/usr/bin/env python3
"""
Milestone C1.1: Universal Label-Free Conversion (0 GT dot labels!) for External VGG Models
(BL, DM-Count, CSRNet) — supports 3 modes on the exact same unlabeled 512x512 train crops:
  - --mode qready  : Goldilocks v2 Dual-Hinge (Weight Crest + Channel/Pixel Act) + FP32 Measure Distill
  - --mode kure    : KURE (NeurIPS'20, Kurtosis -> 1.8) + FP32 Measure Distill
  - --mode lsq_qat : 30-ep Label-Free LSQ-QAT (W4A4, first/last 8-bit, EMA, FP32 Measure Distill)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
for p in (str(REPO_ROOT), str(DIAG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from probe_mpq_path import (  # noqa: E402
    disable_inplace_activations,
    fold_conv_bn_in_place,
)
from probe_quantization import extract_density_map  # noqa: E402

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


class FP32MeasureDistillLoss(nn.Module):
    """Label-free measure-preserving distillation: AnscombeL2(C) + AnscombeL2(M16) + Norm-MSE."""

    @staticmethod
    def _anscombe_l2(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ap = 2.0 * torch.sqrt(p.float().clamp(min=0.0) + 0.375)
        at = 2.0 * torch.sqrt(t.float().clamp(min=0.0) + 0.375)
        return F.mse_loss(ap, at)

    def forward(self, y_cur: torch.Tensor, y_orig: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=y_cur.device.type, enabled=False):
            yc = y_cur.float()
            yo = y_orig.detach().float()
            _, _, h, w = yc.shape

            l_cnt = self._anscombe_l2(yc.sum(dim=(1, 2, 3)), yo.sum(dim=(1, 2, 3)))
            gh, gw = min(16, h), min(16, w)
            scale_area = float(h * w) / float(gh * gw)
            m_c = F.adaptive_avg_pool2d(yc, (gh, gw)) * scale_area
            m_o = F.adaptive_avg_pool2d(yo, (gh, gw)) * scale_area
            l_sp = self._anscombe_l2(m_c, m_o)

            var_o = yo.var().clamp(min=1e-5)
            l_pix = F.mse_loss(yc, yo) / var_o

            total = 0.5 * l_cnt + 1.0 * l_sp + 1.0 * l_pix
            return total, {
                "distill": float(total.detach().item()),
                "l_cnt": float(l_cnt.detach().item()),
                "l_sp": float(l_sp.detach().item()),
            }


class DualHingeGoldilocksV2(nn.Module):
    """Goldilocks v2: mean over violating channels/pixels per layer, mean across layers."""

    def __init__(
        self,
        model: nn.Module,
        lambda_w: float = 1.5,
        lambda_a: float = 1.5,
        tau_w: float = 3.0,
        tau_a: float = 3.0,
        skip_first_last: bool = True,
    ):
        super().__init__()
        self.lambda_w = lambda_w
        self.lambda_a = lambda_a
        self.tau_w = tau_w
        self.tau_a = tau_a

        all_convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
        self.target_convs = all_convs[1:-1] if (skip_first_last and len(all_convs) > 2) else all_convs
        # For activation hooks, skip ONLY all_convs[0] (3-ch RGB input) so output_layer outliers (CSRNet) are regularized!
        self.act_convs = all_convs[1:] if len(all_convs) > 1 else all_convs

        self._act_terms: List[torch.Tensor] = []
        self._act_ratios: List[float] = []
        self._hooks = []
        if lambda_a > 0.0:
            for _, conv in self.act_convs:
                if conv.in_channels >= 16:
                    self._hooks.append(conv.register_forward_pre_hook(self._act_hook))

    def _act_hook(self, _m: nn.Module, inp) -> None:
        if not torch.is_grad_enabled():
            return
        x = inp[0].float()
        ch_max = x.abs().amax(dim=(0, 2, 3))
        ch_med = ch_max.detach().median().clamp(min=1e-3)
        self._act_ratios.append(float((ch_max.detach().max() / ch_med).item()))

        ch_ex = F.relu(ch_max / ch_med - self.tau_a)
        n_ch = (ch_ex > 0).float().sum()
        rel_pix = F.relu(x.abs() / (self.tau_a * ch_med) - 1.0)
        n_pix = (rel_pix > 0).float().sum()

        if n_ch > 0 and n_pix > 0:
            l_ch = F.smooth_l1_loss(ch_ex, torch.zeros_like(ch_ex), reduction="sum", beta=1.0) / n_ch
            l_pix = F.smooth_l1_loss(rel_pix, torch.zeros_like(rel_pix), reduction="sum", beta=1.0) / n_pix
            self._act_terms.append(0.5 * l_ch + 0.5 * l_pix)

    def clear(self) -> None:
        self._act_terms.clear()
        self._act_ratios.clear()

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def forward(self, device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            w_terms = []
            max_crest = 0.0
            for _, conv in self.target_convs:
                wf = conv.weight.float().reshape(conv.weight.shape[0], -1)
                if wf.shape[1] < 4:
                    continue
                rms = (wf.pow(2).mean(dim=1) + 1e-6).sqrt()
                crest = wf.abs().amax(dim=1) / rms
                max_crest = max(max_crest, float(crest.detach().max().item()))
                ex = F.relu(crest - self.tau_w)
                nv = (ex > 0).float().sum()
                if nv > 0:
                    w_terms.append(F.smooth_l1_loss(ex, torch.zeros_like(ex), reduction="sum", beta=2.0) / nv)

            l_w = torch.stack(w_terms).mean() if w_terms else torch.zeros((), device=device)
            l_a = torch.stack(self._act_terms).mean() if self._act_terms else torch.zeros((), device=device)
            max_act = max(self._act_ratios) if self._act_ratios else 0.0
            self.clear()

            total = self.lambda_w * l_w + self.lambda_a * l_a
            return total, {"qr": float(total.detach().item()), "crest": max_crest, "act": max_act}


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
                max_crest = max(
                    max_crest,
                    float((wf.abs().amax(dim=1) / wf.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)).detach().max().item()),
                )
            l_k = torch.stack(terms).mean() if terms else torch.zeros((), device=device)
            tot = self.lambda_kure * l_k
            return tot, {"qr": float(tot.detach().item()), "crest": max_crest, "act": 0.0}


def _grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def _round_ste(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


class LSQQuantConv2d(nn.Module):
    """Per-channel symmetric LSQ-W + Per-tensor unsigned/signed LSQ-Act."""

    def __init__(self, conv: nn.Conv2d, w_bits: int, a_bits: int, act_unsigned: bool, init_a_scale: float):
        super().__init__()
        self.conv = conv
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.act_unsigned = act_unsigned

        self.w_qmin = -(1 << (w_bits - 1))
        self.w_qmax = (1 << (w_bits - 1)) - 1
        self.a_qmin = 0 if act_unsigned else -(1 << (a_bits - 1))
        self.a_qmax = ((1 << a_bits) - 1) if act_unsigned else ((1 << (a_bits - 1)) - 1)

        w_abs_mean = conv.weight.detach().float().abs().mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-5)
        init_ws = (2.0 * w_abs_mean / math.sqrt(float(self.w_qmax))).clamp(min=1e-5)
        self.w_scale = nn.Parameter(init_ws)
        self.a_scale = nn.Parameter(torch.tensor(max(init_a_scale, 1e-5), dtype=torch.float32))

    def get_quantized_weight(self) -> torch.Tensor:
        w = self.conv.weight.float()
        g = 1.0 / math.sqrt(float(w.numel() * self.w_qmax))
        s = _grad_scale(self.w_scale.float().abs().clamp(min=1e-6), g)
        w_int = torch.clamp(_round_ste(w / s), self.w_qmin, self.w_qmax)
        return (w_int * s).to(self.conv.weight.dtype)

    def verify_hard(self) -> None:
        with torch.no_grad():
            s = self.w_scale.float().abs().clamp(min=1e-6)
            wq = self.get_quantized_weight().float()
            q = wq / s
            assert (q - q.round()).abs().max().item() < 1e-4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        ga = 1.0 / math.sqrt(float(max(xf.numel(), 1) * self.a_qmax))
        sa = _grad_scale(self.a_scale.float().abs().clamp(min=1e-6), ga)
        xq = (torch.clamp(_round_ste(xf / sa), self.a_qmin, self.a_qmax) * sa).to(x.dtype)
        wq = self.get_quantized_weight()
        return F.conv2d(xq, wq, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)


@torch.no_grad()
def wrap_model_for_lsq_qat(model: nn.Module, calib_x: torch.Tensor, w_bits: int = 4, a_bits: int = 4) -> nn.Module:
    model = copy.deepcopy(model).eval()
    disable_inplace_activations(model)
    fold_conv_bn_in_place(model)

    ordered, stats = [], {}
    hooks = []
    for n, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            def _mk(name: str):
                def _h(_mod, inp):
                    x = inp[0].detach().float()
                    if name not in ordered:
                        ordered.append(name)
                    is_unsigned = bool(x.min().item() >= -1e-4)
                    mean_abs = float(x.abs().mean().item())
                    stats[name] = (is_unsigned, mean_abs)
                return _h
            hooks.append(m.register_forward_pre_hook(_mk(n)))
    _ = model(calib_x)
    for h in hooks:
        h.remove()

    first_n, last_n = ordered[0], ordered[-1]

    def _replace(parent: nn.Module, prefix: str = ""):
        for cname, child in list(parent.named_children()):
            full = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, nn.Conv2d) and full in stats:
                wb, ab = (8, 8) if full in (first_n, last_n) else (w_bits, a_bits)
                uns, m_abs = stats[full]
                qmax = ((1 << ab) - 1) if uns else ((1 << (ab - 1)) - 1)
                init_as = 2.0 * max(m_abs, 1e-4) / math.sqrt(float(qmax))
                setattr(parent, cname, LSQQuantConv2d(child, wb, ab, uns, init_as))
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


def load_external_verified_model(arch: str, ckpt_path: str, device: torch.device) -> nn.Module:
    from scripts.external_models.loaders import build_and_load_strict

    model = build_and_load_strict(arch=arch, ckpt_path=ckpt_path, device=device)
    disable_inplace_activations(model)
    return model


def main():
    parser = argparse.ArgumentParser(description="Universal Label-Free Q-Ready / KURE / LSQ-QAT Converter")
    parser.add_argument("--arch", required=True, choices=["bl", "dmcount", "csrnet"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--mode", required=True, choices=["qready", "kure", "lsq_qat"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--lambda-w", type=float, default=1.5)
    parser.add_argument("--lambda-a", type=float, default=1.5)
    parser.add_argument("--tau-w", type=float, default=3.0)
    parser.add_argument("--tau-a", type=float, default=3.0)
    parser.add_argument("--lambda-kure", type=float, default=1.0)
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

    orig_fp32 = load_external_verified_model(args.arch, args.checkpoint, device).eval()
    for p in orig_fp32.parameters():
        p.requires_grad_(False)

    ds = UnlabeledCrowdCropDataset(args.train_manifest, crop_size=512, min_size=args.min_size, max_size=args.max_size)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    if args.mode == "lsq_qat":
        calib_x = next(iter(loader)).to(device)
        model = wrap_model_for_lsq_qat(orig_fp32, calib_x, w_bits=4, a_bits=4).to(device)
        reg_loss = None
        scale_params, main_params = [], []
        for n, p in model.named_parameters():
            (scale_params if ("w_scale" in n or "a_scale" in n) else main_params).append(p)
        opt = torch.optim.AdamW(
            [
                {"params": main_params, "lr": args.lr, "weight_decay": 1e-4},
                {"params": scale_params, "lr": args.lr * 5.0, "weight_decay": 0.0},
            ]
        )
    else:
        model = copy.deepcopy(orig_fp32).to(device)
        for p in model.parameters():
            p.requires_grad_(True)
        reg_loss = (
            DualHingeGoldilocksV2(model, args.lambda_w, args.lambda_a, args.tau_w, args.tau_a)
            if args.mode == "qready"
            else KURELoss(model, args.lambda_kure)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    ema_model = copy.deepcopy(model).eval()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    distill_fn = FP32MeasureDistillLoss()

    t0 = time.time()
    best_distill = float("inf")
    init_crest = None
    for ep in range(1, args.epochs + 1):
        model.train()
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
        avg_d = tot_d / n_st
        if init_crest is None and last_c > 0:
            init_crest = last_c
        if ep >= 15 and avg_d < best_distill and (init_crest is None or last_c <= init_crest):
            best_distill = avg_d
            torch.save({"ema_model": ema_model.state_dict(), "epoch": ep, "distill": avg_d, "args": vars(args)}, out_dir / "best_distill.pt")
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"Ep {ep:02d}/{args.epochs} [{args.arch}|{args.mode}] | "
                f"distill={avg_d:.3f} | qr={tot_q/n_st:.3f} | crest={last_c:.2f} | act={last_a:.2f}x | {time.time()-t0:.0f}s",
                flush=True,
            )

    if reg_loss is not None:
        reg_loss.remove_hooks()
    if args.mode == "lsq_qat":
        for m in ema_model.modules():
            if isinstance(m, LSQQuantConv2d):
                m.verify_hard()

    save_path = out_dir / "last.pt"
    torch.save({"ema_model": ema_model.state_dict(), "args": vars(args)}, save_path)
    print(f"Saved converted checkpoint to {save_path}", flush=True)


if __name__ == "__main__":
    main()
