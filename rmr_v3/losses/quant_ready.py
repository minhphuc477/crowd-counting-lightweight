from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def _act_hook(self, _mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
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
