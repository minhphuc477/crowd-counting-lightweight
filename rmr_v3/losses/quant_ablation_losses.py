from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FP32MeasureDistillLoss(nn.Module):
    """Label-free FP32 anchor shared across all architectures (MV4, ResNet18, BL, DM-Count, CSRNet)."""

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
            return total, {"distill": float(total.detach().item())}


class DualHingeAblationLoss(nn.Module):
    """
    Supports full component ablation:
      - enable_w=False, enable_a=False -> distill_only (control)
      - enable_w=True,  enable_a=False -> weight_only
      - enable_w=False, enable_a=True  -> act_only
      - enable_w=True,  enable_a=True  -> full qready (Dual-Hinge)
    Uses smooth_l1 on both weight and activation hinges and keeps last_conv in act hooks.
    """

    def __init__(
        self,
        model: nn.Module,
        enable_w: bool = True,
        enable_a: bool = True,
        lambda_w: float = 1.5,
        lambda_a: float = 1.5,
        tau_w: float = 3.0,
        tau_a: float = 3.0,
        penalty: str = "smooth_l1",
        act_mode: str = "both",
        use_bn_fold: bool = True,
    ):
        super().__init__()
        self.enable_w = enable_w
        self.enable_a = enable_a
        self.lambda_w = lambda_w if enable_w else 0.0
        self.lambda_a = lambda_a if enable_a else 0.0
        self.tau_w = tau_w
        self.tau_a = tau_a
        self.penalty = penalty
        self.act_mode = act_mode
        self.use_bn_fold = use_bn_fold

        all_convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
        self.w_convs = all_convs[1:-1] if len(all_convs) > 2 else all_convs
        self.a_convs = all_convs[1:] if len(all_convs) > 1 else all_convs
        self._conv_bn: Dict[str, nn.BatchNorm2d] = {}
        if use_bn_fold:
            mods = list(model.named_modules())
            for i, (n, m) in enumerate(mods):
                if isinstance(m, nn.Conv2d):
                    for j in range(i + 1, min(i + 4, len(mods))):
                        cand = mods[j][1]
                        if isinstance(cand, nn.Conv2d):
                            break
                        if isinstance(cand, nn.BatchNorm2d) and cand.num_features == m.out_channels:
                            self._conv_bn[n] = cand
                            break

        self._act_terms: List[torch.Tensor] = []
        self._act_ratios: List[float] = []
        self._hooks = []
        for _, conv in self.a_convs:
            if conv.in_channels >= 16:
                self._hooks.append(conv.register_forward_pre_hook(self._act_hook))

    def _pen(self, ex: torch.Tensor) -> torch.Tensor:
        if self.penalty == "l2":
            return ex.pow(2).sum()
        return F.smooth_l1_loss(ex, torch.zeros_like(ex), reduction="sum", beta=1.0)

    def _act_hook(self, _m: nn.Module, inp) -> None:
        if not torch.is_grad_enabled():
            return
        x = inp[0].float()
        ch_max = x.abs().amax(dim=(0, 2, 3))
        ch_med = ch_max.detach().median().clamp(min=1e-2)
        self._act_ratios.append(float((ch_max.detach().max() / ch_med).item()))

        if not self.enable_a:
            return

        ch_ex = F.relu(ch_max / ch_med - self.tau_a)
        n_ch = (ch_ex > 0).float().sum()
        rel_pix = F.relu(x.abs() / (self.tau_a * ch_med) - 1.0)
        n_pix = (rel_pix > 0).float().sum()

        if self.act_mode == "channel" and n_ch > 0:
            self._act_terms.append(self._pen(ch_ex) / n_ch)
        elif self.act_mode == "pixel" and n_pix > 0:
            self._act_terms.append(self._pen(rel_pix) / n_pix)
        elif self.act_mode == "both" and n_ch > 0 and n_pix > 0:
            l_ch = self._pen(ch_ex) / n_ch
            l_pix = self._pen(rel_pix) / n_pix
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
            for cname, conv in self.w_convs:
                w = conv.weight.float()
                bn = self._conv_bn.get(cname) if self.use_bn_fold else None
                if bn is not None:
                    std = torch.sqrt(bn.running_var.detach().float() + bn.eps)
                    gamma = bn.weight.float() if bn.weight is not None else torch.ones_like(std)
                    w = w * (gamma / std).view(-1, 1, 1, 1)
                wf = w.reshape(w.shape[0], -1)
                if wf.shape[1] < 4:
                    continue
                rms = (wf.pow(2).mean(dim=1) + 1e-6).sqrt()
                crest = wf.abs().amax(dim=1) / rms
                max_crest = max(max_crest, float(crest.detach().max().item()))
                if self.enable_w:
                    ex = F.relu(crest - self.tau_w)
                    nv = (ex > 0).float().sum()
                    if nv > 0:
                        l_mean = self._pen(ex) / nv
                        l_max = ex.max().pow(2) if self.penalty == "l2" else F.smooth_l1_loss(ex.max(), ex.new_tensor(0.0), beta=1.0)
                        w_terms.append(l_mean + 0.1 * l_max)

            l_w = torch.stack(w_terms).mean() if w_terms else torch.zeros((), device=device)
            l_a = torch.stack(self._act_terms).mean() if self._act_terms else torch.zeros((), device=device)
            max_act = max(self._act_ratios) if self._act_ratios else 0.0
            self.clear()

            total = self.lambda_w * l_w + self.lambda_a * l_a
            return total, {"qr": float(total.detach().item()), "crest": max_crest, "act": max_act}


class TWEODirectActSuppressionLoss(nn.Module):
    """Exact TWEO (Liang et al., CVPR 2026, arXiv:2511.23225) Eq. (3):
    L_TWEO = (1/L) * sum_l E[ (|A^(l)| / (tau + eps))^p ], tau=3.0, p=4, lambda=0.01."""

    def __init__(self, model: nn.Module, lambda_tweo: float = 0.01, tau_abs: float = 3.0, p: float = 4.0):
        super().__init__()
        self.lambda_tweo = lambda_tweo
        self.tau_abs = tau_abs
        self.p = p
        all_convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
        self.a_convs = all_convs[1:] if len(all_convs) > 1 else all_convs
        self.w_convs = all_convs[1:-1] if len(all_convs) > 2 else all_convs
        self._conv_bn: Dict[str, nn.BatchNorm2d] = {}
        mods = list(model.named_modules())
        for i, (n, m) in enumerate(mods):
            if isinstance(m, nn.Conv2d) and i + 1 < len(mods) and isinstance(mods[i + 1][1], nn.BatchNorm2d):
                self._conv_bn[n] = mods[i + 1][1]

        self._terms: List[torch.Tensor] = []
        self._ratios: List[float] = []
        self._hooks = [
            c.register_forward_pre_hook(self._hook) for _, c in self.a_convs if c.in_channels >= 16
        ]

    def _hook(self, _m: nn.Module, inp) -> None:
        if not torch.is_grad_enabled():
            return
        x = inp[0].float()
        with torch.no_grad():
            cm = x.abs().amax(dim=(0, 2, 3))
            self._ratios.append(float((cm.max() / cm.median().clamp(min=1e-3)).item()))
        ratio = x.abs() / (self.tau_abs + 1e-6)
        self._terms.append(ratio.pow(self.p).mean())

    def clear_state(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._terms.clear()
        self._ratios.clear()

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def forward(self, device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            max_crest = 0.0
            for cname, conv in self.w_convs:
                w = conv.weight.float()
                bn = self._conv_bn.get(cname)
                if bn is not None:
                    std = torch.sqrt(bn.running_var.detach().float() + bn.eps)
                    gamma = bn.weight.float() if bn.weight is not None else torch.ones_like(std)
                    w = w * (gamma / std).view(-1, 1, 1, 1)
                wf = w.reshape(w.shape[0], -1)
                if wf.shape[1] >= 4:
                    rms = (wf.pow(2).mean(dim=1) + 1e-6).sqrt()
                    max_crest = max(max_crest, float((wf.abs().amax(dim=1) / rms).detach().max().item()))
            l_t = torch.stack(self._terms).mean() if self._terms else torch.zeros((), device=device)
            max_act = max(self._ratios) if self._ratios else 0.0
            self.clear()
            tot = self.lambda_tweo * l_t
            return tot, {"qr": float(tot.detach().item()), "crest": max_crest, "act": max_act}
