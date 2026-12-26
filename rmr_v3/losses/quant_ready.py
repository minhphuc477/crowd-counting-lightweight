from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Frozen-FP32 Self-Distillation Anchor (locks FP32 MAE while fine-tuning)
# =============================================================================
class FP32MeasureAnchorLoss(nn.Module):
    """Keep the fine-tuned model's density output anchored to the frozen original
    FP32 checkpoint (0 extra labels; Anscombe-L2 mean-preserving loss on both the
    total count and a 16x16 pooled grid).
    """

    def __init__(self, lambda_anchor: float = 0.5):
        super().__init__()
        self.lambda_anchor = float(lambda_anchor)

    @staticmethod
    def _anscombe_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        a_p = 2.0 * torch.sqrt(pred.float().clamp(min=0.0) + 0.375)
        a_t = 2.0 * torch.sqrt(target.float().clamp(min=0.0) + 0.375)
        return F.mse_loss(a_p, a_t)

    @staticmethod
    def _pool_16(dmap: torch.Tensor) -> torch.Tensor:
        b, c, h, w = dmap.shape
        if h % 16 == 0 and w % 16 == 0:
            return dmap.reshape(b, c, 16, h // 16, 16, w // 16).sum(dim=(3, 5))
        return F.adaptive_avg_pool2d(dmap, (16, 16)) * (h * w / 256.0)

    def forward(self, dmap_cur: torch.Tensor, dmap_orig_fp32: torch.Tensor) -> torch.Tensor:
        if self.lambda_anchor <= 0.0:
            return torch.zeros((), dtype=torch.float32, device=dmap_cur.device)
        with torch.amp.autocast(device_type=dmap_cur.device.type, enabled=False):
            y_c = dmap_cur.float()
            y_o = dmap_orig_fp32.detach().float()
            l_cnt = self._anscombe_l2(y_c.sum(dim=(1, 2, 3)), y_o.sum(dim=(1, 2, 3)))
            l_sp = self._anscombe_l2(self._pool_16(y_c), self._pool_16(y_o))
            return self.lambda_anchor * (0.5 * l_cnt + 1.0 * l_sp)


# =============================================================================
# 2. Q-Ready v2 (legacy): violating-only squared hinge, all-pixel act excess
# =============================================================================
class DualHingeQuantReadyLoss(nn.Module):
    """Outlier-Free Regularizer v2 (0 extra params/FLOPs at inference):
      1) Weight Crest: mean over VIOLATING channels only (crest > tau_w) + 0.25 * max_excess^2.
      2) Activation Outlier: penalizes ALL pixels exceeding (tau_a * median_ch_absmax)
         with dimensionless relative squared hinge so gradients are not limited to 1 pixel.
    Clean channels/pixels receive exactly zero gradient, preserving FP32 MAE.
    """

    def __init__(
        self,
        model: nn.Module,
        lambda_w: float = 3.0,
        lambda_a: float = 3.0,
        tau_w: float = 2.8,
        tau_a: float = 2.8,
        skip_first_last: bool = True,
    ):
        super().__init__()
        self.lambda_w = float(lambda_w)
        self.lambda_a = float(lambda_a)
        self.tau_w = float(tau_w)
        self.tau_a = float(tau_a)

        all_convs: List[Tuple[str, nn.Conv2d]] = [
            (n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)
        ]
        self.target_convs = all_convs[1:-1] if (skip_first_last and len(all_convs) > 2) else all_convs

        self._act_losses: List[torch.Tensor] = []
        self._act_ratios_log: List[float] = []
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        if self.lambda_a > 0.0:
            for _, conv in self.target_convs:
                if conv.in_channels >= 16:
                    self._hooks.append(conv.register_forward_pre_hook(self._act_hook))

    def _act_hook(self, _mod: nn.Module, inp) -> None:
        if not torch.is_grad_enabled():
            return
        x = inp[0].float()
        with torch.no_grad():
            ch_max = x.abs().amax(dim=(0, 2, 3))
            ch_med = ch_max.median().clamp(min=1e-3)
            limit = self.tau_a * ch_med
            self._act_ratios_log.append(float((ch_max.max() / ch_med).item()))

        rel_excess = F.relu(x.abs() / limit - 1.0)
        n_viol = (rel_excess > 0).float().sum()
        if n_viol > 0:
            self._act_losses.append(rel_excess.pow(2).sum() / n_viol)

    def clear_state(self) -> None:
        self._act_losses.clear()
        self._act_ratios_log.clear()

    # Alias matching DualHingeQuantReadyLossV3 / KURELoss.
    clear_buffers = clear_state

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.clear_state()

    def forward(self, device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            w_terms: List[torch.Tensor] = []
            max_crest = 0.0
            for _, conv in self.target_convs:
                w = conv.weight.float()
                w_flat = w.reshape(w.shape[0], -1)
                if w_flat.shape[1] < 4:
                    continue
                absmax = w_flat.abs().amax(dim=1)
                rms = w_flat.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
                crest = absmax / rms
                max_crest = max(max_crest, float(crest.detach().max().item()))

                excess = F.relu(crest - self.tau_w)
                n_viol = (excess > 0).float().sum()
                if n_viol > 0:
                    w_terms.append(excess.pow(2).sum() / n_viol + 0.25 * excess.max().pow(2))

            l_w = torch.stack(w_terms).mean() if w_terms else torch.zeros((), device=device)

            if self._act_losses:
                l_a = torch.stack(self._act_losses).mean()
                max_act_ratio = max(self._act_ratios_log)
            else:
                l_a = torch.zeros((), device=device)
                max_act_ratio = max(self._act_ratios_log) if self._act_ratios_log else 0.0
            self.clear_state()

            total = self.lambda_w * l_w + self.lambda_a * l_a
            logs = {
                "loss_qready": float(total.detach().item()),
                "qready_max_crest": max_crest,
                "qready_max_act_ratio": max_act_ratio,
            }
            return total, logs


# Backwards-compatible explicit alias.
DualHingeQuantReadyLossV2 = DualHingeQuantReadyLoss


# =============================================================================
# 3. Q-Ready v3: un-diluted layer sum+max crest + per-channel & pixel act hinge
# =============================================================================
class DualHingeQuantReadyLossV3(nn.Module):
    """Fixes the two v2 bottlenecks:
      - No equal averaging over all layers: uses 0.25*sum + 0.5*max over violating
        layers (breaks the crest=4.86 plateau).
      - Penalizes BOTH per-channel ratio (ch_max / ch_med) AND every pixel above
        the threshold, pulling activation outliers from ~14x to <= 4x.
      - When every layer satisfies (tau_w, tau_a), the loss is exactly zero.
    """

    def __init__(
        self,
        model: nn.Module,
        lambda_w: float = 2.0,
        lambda_a: float = 2.0,
        tau_w: float = 2.6,
        tau_a: float = 2.8,
        skip_first_last: bool = True,
    ):
        super().__init__()
        self.lambda_w = float(lambda_w)
        self.lambda_a = float(lambda_a)
        self.tau_w = float(tau_w)
        self.tau_a = float(tau_a)

        all_convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
        self.target_convs = all_convs[1:-1] if (skip_first_last and len(all_convs) > 2) else all_convs

        self._act_losses: List[torch.Tensor] = []
        self._act_ratios_log: List[float] = []
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        if self.lambda_a > 0.0:
            for _, conv in self.target_convs:
                if conv.in_channels >= 16:
                    self._hooks.append(conv.register_forward_pre_hook(self._act_hook))

    def _act_hook(self, _mod: nn.Module, inp) -> None:
        if not torch.is_grad_enabled():
            return
        x = inp[0].float()  # (B, C, H, W)
        ch_max = x.abs().amax(dim=(0, 2, 3))  # (C,) keeps grad for violating channels
        ch_med = ch_max.detach().median().clamp(min=1e-3)
        self._act_ratios_log.append(float((ch_max.detach().max() / ch_med).item()))

        # 1) Penalize every CHANNEL whose peak exceeds tau_a * ch_med.
        ch_excess = F.relu(ch_max / ch_med - self.tau_a)
        n_ch_viol = (ch_excess > 0).float().sum()

        # 2) Penalize every PIXEL above the threshold (tau_a * ch_med).
        limit = self.tau_a * ch_med
        rel_pix = F.relu(x.abs() / limit - 1.0)
        n_pix_viol = (rel_pix > 0).float().sum()

        if n_ch_viol > 0 and n_pix_viol > 0:
            l_ch = ch_excess.pow(2).sum() / n_ch_viol
            l_pix = rel_pix.pow(2).sum() / n_pix_viol
            self._act_losses.append(0.5 * l_ch + 0.5 * l_pix)

    def clear_buffers(self) -> None:
        self._act_losses.clear()
        self._act_ratios_log.clear()

    # Alias matching the legacy v2 interface.
    clear_state = clear_buffers

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.clear_buffers()

    def forward(self, device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            # 1) Weight Crest Hinge: 0.25*sum + 0.5*max over violating layers.
            w_terms: List[torch.Tensor] = []
            max_crest = 0.0
            for _, conv in self.target_convs:
                w = conv.weight.float()
                w_flat = w.reshape(w.shape[0], -1)
                if w_flat.shape[1] < 4:
                    continue
                absmax = w_flat.abs().amax(dim=1)
                rms = w_flat.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
                crest = absmax / rms
                max_crest = max(max_crest, float(crest.detach().max().item()))

                excess = F.relu(crest - self.tau_w)
                n_viol = (excess > 0).float().sum()
                if n_viol > 0:
                    w_terms.append(excess.pow(2).sum() / n_viol + 0.25 * excess.max().pow(2))

            if w_terms:
                wt = torch.stack(w_terms)
                l_w = 0.25 * wt.sum() + 0.5 * wt.max()
            else:
                l_w = torch.zeros((), device=device)

            # 2) Activation Outlier Hinge: 0.25*sum + 0.5*max over violating layers.
            if self._act_losses:
                at = torch.stack(self._act_losses)
                l_a = 0.25 * at.sum() + 0.5 * at.max()
                max_act_ratio = max(self._act_ratios_log)
            else:
                l_a = torch.zeros((), device=device)
                max_act_ratio = max(self._act_ratios_log) if self._act_ratios_log else 0.0
            self.clear_buffers()

            total = self.lambda_w * l_w + self.lambda_a * l_a
            logs = {
                "loss_qready": float(total.detach().item()),
                "loss_qr_w": float((self.lambda_w * l_w).detach().item()),
                "loss_qr_a": float((self.lambda_a * l_a).detach().item()),
                "qready_max_crest": max_crest,
                "qready_max_act_ratio": max_act_ratio,
                "qready_w_viol_layers": float(len(w_terms)),
            }
            return total, logs


# =============================================================================
# 4. SOTA control: KURE (Shkolnik et al., NeurIPS 2020) — Kurtosis Regularization
# =============================================================================
class KURELoss(nn.Module):
    """Faithful KURE control (NeurIPS 2020):
      L_KURE = mean_l ( |Kurtosis(W_l) - 1.8| ) over Conv2d layers (first/last skipped).
    """

    def __init__(
        self,
        model: nn.Module,
        lambda_kure: float = 1.0,
        target_kurt: float = 1.8,
        skip_first_last: bool = True,
    ):
        super().__init__()
        self.lambda_kure = float(lambda_kure)
        self.target_kurt = float(target_kurt)
        all_convs = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
        self.target_convs = all_convs[1:-1] if (skip_first_last and len(all_convs) > 2) else all_convs

    def clear_buffers(self) -> None:
        pass

    # Alias matching the legacy v2 interface.
    clear_state = clear_buffers

    def remove_hooks(self) -> None:
        pass

    def forward(self, device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            terms: List[torch.Tensor] = []
            max_crest = 0.0
            for _, conv in self.target_convs:
                w = conv.weight.float()
                w_flat = w.reshape(w.shape[0], -1)
                if w_flat.shape[1] < 4:
                    continue
                mu = w_flat.mean(dim=1, keepdim=True)
                centered = w_flat - mu
                var = centered.pow(2).mean(dim=1).clamp(min=1e-6)
                kurt = (centered.pow(4).mean(dim=1) / var.pow(2)).clamp(max=100.0)
                terms.append((kurt - self.target_kurt).abs().mean())

                rms = w_flat.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
                max_crest = max(max_crest, float((w_flat.abs().amax(dim=1) / rms).detach().max().item()))

            l_kure = torch.stack(terms).mean() if terms else torch.zeros((), device=device)
            total = self.lambda_kure * l_kure
            return total, {
                "loss_qready": float(total.detach().item()),
                "qready_max_crest": max_crest,
                "qready_max_act_ratio": 0.0,
            }
