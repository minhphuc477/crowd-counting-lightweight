from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HSIHead(nn.Module):
    """Identifiable Hierarchical Support-Intensity Head (Stride-4 -> Stride-2).

    Replaces multiplicative 4*Softmax_4 with orthogonal additive log-rate +
    zero-mean centered subpixel contrast:
        y_sub = sigmoid(Up_nearest(z_s)) * Softplus(Up_nearest(z_lam) + PixelShuffle_2(z_sub_centered))
    """

    def __init__(
        self,
        width: int = 48,
        num_groups: int = 8,
        center_subpixel: bool = True,
        init_support_bias: float = 1.0,
        init_rate_bias: float = -2.0,
    ):
        super().__init__()
        self.width = int(width)
        self.center_subpixel = bool(center_subpixel)

        self.trunk = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width, bias=False),
            nn.GroupNorm(num_groups, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, width),
            nn.SiLU(inplace=True),
        )
        self.support_conv = nn.Conv2d(width, 1, kernel_size=1)
        self.rate_conv = nn.Conv2d(width, 1, kernel_size=1)
        self.sub_conv = nn.Conv2d(width, 4, kernel_size=1)

        nn.init.constant_(self.support_conv.bias, float(init_support_bias))
        nn.init.constant_(self.rate_conv.bias, float(init_rate_bias))
        nn.init.normal_(self.sub_conv.weight, std=0.01)
        nn.init.zeros_(self.sub_conv.bias)

        self._last_support_logit: torch.Tensor | None = None
        self._last_intensity_cell: torch.Tensor | None = None

    def forward_with_logits(
        self,
        p4: torch.Tensor,
        scale_weights: torch.Tensor | None = None,
        need_full_z0: bool = False,
        force_activate: bool = True,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del scale_weights, need_full_z0, force_activate, kwargs
        h4 = self.trunk(p4)
        z_s = self.support_conv(h4)    # (B, 1, H/4, W/4)
        z_lam = self.rate_conv(h4)     # (B, 1, H/4, W/4)
        z_sub = self.sub_conv(h4)      # (B, 4, H/4, W/4)

        if self.center_subpixel:
            z_sub = z_sub - z_sub.mean(dim=1, keepdim=True)

        self._last_support_logit = z_s
        self._last_intensity_cell = F.softplus(z_lam)

        z_s_up = F.interpolate(z_s, scale_factor=2, mode="nearest")
        z_lam_up = F.interpolate(z_lam, scale_factor=2, mode="nearest")
        z_sub_up = F.pixel_shuffle(z_sub, upscale_factor=2)

        pre_act = z_lam_up + z_sub_up
        y_sub = torch.sigmoid(z_s_up) * F.softplus(pre_act)
        return pre_act, y_sub

    def forward(self, p4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, y_sub = self.forward_with_logits(p4)
        assert self._last_support_logit is not None
        return y_sub, self._last_support_logit


class ToCAAuxHead(nn.Module):
    """Train-Only Context Auxiliary Head on P16 (DISCARDED at inference -> 0 params)."""

    def __init__(self, width: int = 48):
        super().__init__()
        self.sup16 = nn.Conv2d(width, 1, kernel_size=1)
        self.cnt16 = nn.Conv2d(width, 1, kernel_size=1)
        nn.init.constant_(self.sup16.bias, 0.5)
        nn.init.constant_(self.cnt16.bias, -1.5)

    def forward(self, p16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sup16(p16), F.softplus(self.cnt16(p16))
