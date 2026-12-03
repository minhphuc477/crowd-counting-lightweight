"""Decoupled Dense Large-Kernel Concat FPN Neck (DLK-Concat-FPN).

Combines two literature-verified mechanisms for lightweight multi-scale crowd counting:
1. Decoupled channel-concatenation pyramid (FFNet, 2024, Table V): keeps dedicated
   high-frequency local channels from L4 (width // 2) separate from mid-scale L8
   (width // 4) and wide-context P16 (width // 4) before a learned depthwise-separable
   mixer, preventing wide-RF context from overwriting sharp local head activations.
2. Contiguous dense large-kernel context at P16 (Zhao et al., 2025, Table 2; RepLK):
   two stacked dense 7x7 depthwise convolutions at stride-16 (TRF ~382 px, 0% dilation
   gridding) gated by a 1D zero-initialized, weight-decay-exempt residual scale
   (`ctx_alpha`). Uses BatchNorm2d exclusively (folds into Conv2d at ONNX export and
   preserves scene-level DC crowd density amplitude).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBNSiLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=False
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _DWResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.dw(x)))
        return self.act(x + self.bn2(self.pw(y)))


class DecoupledDLKConcatNeck(nn.Module):
    """Decoupled Concat FPN with zero-init dense 7x7 depthwise context at P16."""

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        width: int = 48,
        context_kernel_size: int = 7,
    ) -> None:
        super().__init__()
        if width < 8 or width % 4 != 0:
            raise ValueError(f"DecoupledDLKConcatNeck requires width >= 8 and divisible by 4, got {width}")
        c4_in, c8_in, c16_in = (int(c) for c in in_channels)
        w4 = width // 2
        w8 = width // 4
        w16 = width - w4 - w8
        k = int(context_kernel_size)
        pad = k // 2

        self.width = int(width)
        self.out_channels = int(width)
        self.w4, self.w8, self.w16 = w4, w8, w16

        self.lat4 = _ConvBNSiLU(c4_in, w4, kernel_size=1)
        self.lat8 = _ConvBNSiLU(c8_in, w8, kernel_size=1)
        self.lat16 = _ConvBNSiLU(c16_in, width, kernel_size=1)

        # Contiguous dense large-kernel context at stride-16 (0% dilation gridding)
        self.ctx16 = nn.Sequential(
            nn.Conv2d(width, width, k, padding=pad, groups=width, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, k, padding=pad, groups=width, bias=False),
            nn.BatchNorm2d(width),
        )
        # 1D parameter -> automatically exempt from weight decay in build_v3_optimizer
        self.ctx_alpha = nn.Parameter(torch.zeros(width))
        self.proj16_cat = _ConvBNSiLU(width, w16, kernel_size=1)

        # Decoupled fusion mixer on Concat([L4(w4), up(L8(w8)), up(P16(w16))])
        self.fuse4 = _DWResBlock(width, kernel_size=3)

    def forward(
        self, c4: torch.Tensor, c8: torch.Tensor, c16: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l4 = self.lat4(c4)
        l8 = self.lat8(c8)
        l16 = self.lat16(c16)

        alpha = self.ctx_alpha.view(1, -1, 1, 1)
        p16 = F.silu(l16 + alpha * self.ctx16(l16))
        p16_cat = self.proj16_cat(p16)

        h4, w4 = l4.shape[-2:]
        u8 = F.interpolate(l8, size=(h4, w4), mode="bilinear", align_corners=False)
        u16 = F.interpolate(p16_cat, size=(h4, w4), mode="bilinear", align_corners=False)
        p4 = self.fuse4(torch.cat([l4, u8, u16], dim=1))
        return p4, l8, p16


__all__ = ["DecoupledDLKConcatNeck"]
