from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualHingeQuantReadyLoss(nn.Module):
    """Outlier-Free Regularizer (0 extra params/FLOPs at inference):
      1) Weight Crest Hinge: penalizes max(|w|) / RMS(w) > tau_w (=2.5) per Conv2d output channel.
      2) Activation Channel-Ratio Hinge: penalizes max_c(|X_c|) / median_c(|X_c|) > tau_a (=2.5) per Conv2d input.
    Clean channels (<= tau) receive exactly zero gradient, preserving FP32 MAE.
    """

    def __init__(
        self,
        model: nn.Module,
        lambda_w: float = 2.0,
        lambda_a: float = 1.0,
        tau_w: float = 2.5,
        tau_a: float = 2.5,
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
        if skip_first_last and len(all_convs) > 2:
            self.target_convs = all_convs[1:-1]
        else:
            self.target_convs = all_convs

        self._act_ratios: List[torch.Tensor] = []
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        if self.lambda_a > 0.0:
            for _, conv in self.target_convs:
                if conv.in_channels >= 16:
                    self._hooks.append(conv.register_forward_pre_hook(self._act_hook))

    def _act_hook(self, _mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
        if not torch.is_grad_enabled():
            return
        x = inp[0].float()
        ch_max = x.abs().amax(dim=(0, 2, 3))
        ch_med = ch_max.detach().median().clamp(min=1e-4)
        self._act_ratios.append(ch_max.max() / ch_med)

    def clear_state(self) -> None:
        self._act_ratios.clear()

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._act_ratios.clear()

    def forward(self, device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            w_losses: List[torch.Tensor] = []
            max_crest = 0.0
            for _, conv in self.target_convs:
                w = conv.weight.float()
                w_flat = w.reshape(w.shape[0], -1)
                if w_flat.shape[1] < 4:
                    continue
                absmax = w_flat.abs().amax(dim=1)
                rms = w_flat.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
                crest = absmax / rms
                w_losses.append(F.relu(crest - self.tau_w).mean())
                max_crest = max(max_crest, float(crest.detach().max().item()))

            l_w = torch.stack(w_losses).mean() if w_losses else torch.zeros((), device=device)

            if self._act_ratios:
                ratios = torch.stack(self._act_ratios)
                l_a = F.relu(ratios - self.tau_a).mean()
                max_act_ratio = float(ratios.detach().max().item())
                self._act_ratios.clear()
            else:
                l_a = torch.zeros((), device=device)
                max_act_ratio = 0.0

            total = self.lambda_w * l_w + self.lambda_a * l_a
            logs = {
                "loss_qready": float(total.detach().item()),
                "qready_max_crest": max_crest,
                "qready_max_act_ratio": max_act_ratio,
            }
            return total, logs
