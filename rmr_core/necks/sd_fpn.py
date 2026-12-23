from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvGNAct, DSResidual, DepthwiseDilated


class SDFuse(nn.Module):
    """Spectral-Decoupled Fusion (~1,476 params at width=48).

    1. Calibrates upsampled deep feature variance with GroupNorm(8, width).
    2. Parameter-free Laplacian split of shallow lateral feature:
       L_low = AvgPool3x3(L), L_high = L - L_low.
    3. Convex low-pass mixing: alpha * L_low + (1 - alpha) * P_hat.
    4. Bounded semantic high-pass gate (zero-init last conv -> g_hf = 1.0 at step 0):
       g_hf = 1 + tanh(hf_gate(P_hat)).
    """

    def __init__(self, channels: int = 48, reduction: int = 4, num_groups: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.p_norm = nn.GroupNorm(num_groups, channels)
        self.mix_logit = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.hf_gate = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.hf_gate[-1].weight)
        nn.init.zeros_(self.hf_gate[-1].bias)

    def forward(self, lateral: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        p_up = F.interpolate(
            deep, size=lateral.shape[-2:], mode="bilinear", align_corners=False
        )
        p_hat = self.p_norm(p_up)

        l_low = F.avg_pool2d(lateral, kernel_size=3, stride=1, padding=1)
        l_high = lateral - l_low

        alpha = torch.sigmoid(self.mix_logit)
        f_low = alpha * l_low + (1.0 - alpha) * p_hat

        g_hf = 1.0 + torch.tanh(self.hf_gate(p_hat))
        return f_low + g_hf * l_high


class SDFPNNeck(nn.Module):
    """Unified Spectral-Decoupled FPN Neck (HDC-Lite + SDFuse at P8 and P4)."""

    def __init__(
        self,
        in_channels: tuple[int, int, int] = (16, 32, 48),
        width: int = 48,
        num_groups: int = 8,
        hdc_dilations: tuple[int, ...] = (1, 2, 3),
        use_hdc_context: bool = True,
        use_sd_fuse: bool = True,
        sd_fuse_reduction: int = 4,
    ):
        super().__init__()
        c4, c8, c16 = in_channels
        self.width = width
        self.use_hdc_context = bool(use_hdc_context)
        self.use_sd_fuse = bool(use_sd_fuse)

        self.lat4 = ConvGNAct(c4, width, 1)
        self.lat8 = ConvGNAct(c8, width, 1)
        self.lat16 = ConvGNAct(c16, width, 1)

        if self.use_hdc_context:
            self.hdc_blocks = nn.ModuleList(
                [DepthwiseDilated(width, dilation=d) for d in hdc_dilations]
            )
            self.hdc_proj = ConvGNAct(width, width, k=1)
            self.ref16 = DSResidual(width)
        else:
            self.hdc_blocks = nn.ModuleList()
            self.hdc_proj = nn.Identity()
            self.ref16 = nn.Identity()

        if self.use_sd_fuse:
            self.fuse8 = SDFuse(width, reduction=sd_fuse_reduction, num_groups=num_groups)
            self.fuse4 = SDFuse(width, reduction=sd_fuse_reduction, num_groups=num_groups)
        else:
            self.fuse8 = None
            self.fuse4 = None

        self.ref4 = DSResidual(width)

    def forward(
        self, c4: torch.Tensor, c8: torch.Tensor, c16: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l4 = self.lat4(c4)
        l8 = self.lat8(c8)
        l16 = self.lat16(c16)

        if self.use_hdc_context:
            h = l16
            hdc_accum = torch.zeros_like(l16)
            for block in self.hdc_blocks:
                h = block(h)
                hdc_accum = hdc_accum + h
            p16 = self.ref16(self.hdc_proj(l16 + hdc_accum))
        else:
            p16 = l16

        if self.use_sd_fuse and self.fuse8 is not None and self.fuse4 is not None:
            p8 = self.fuse8(l8, p16)
            p4 = self.fuse4(l4, p8)
        else:
            p8 = l8 + F.interpolate(p16, size=l8.shape[-2:], mode="bilinear", align_corners=False)
            p4 = l4 + F.interpolate(p8, size=l4.shape[-2:], mode="bilinear", align_corners=False)

        p4 = self.ref4(p4)
        return p4, p8, p16
