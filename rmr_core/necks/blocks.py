from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn


class ChannelLayerNorm2d(nn.Module):
    """LayerNorm over the channel axis only (no spatial mixing)."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


def make_norm(norm_type: str, channels: int) -> nn.Module:
    """Norm factory. 'bn' has exactly the same 2*C affine params as GroupNorm."""
    nt = (norm_type or "gn").lower()
    if nt == "gn":
        for groups in (8, 4, 2, 1):
            if channels % groups == 0:
                return nn.GroupNorm(groups, channels)
        return nn.GroupNorm(1, channels)
    if nt == "bn":
        return nn.BatchNorm2d(channels, eps=1e-5, momentum=0.1)
    if nt == "in":
        return nn.InstanceNorm2d(channels, affine=True)
    if nt == "ln_ch":
        return ChannelLayerNorm2d(channels)
    if nt == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm_type: {norm_type!r} (gn|bn|in|ln_ch|none)")


_ACTIVE_NORM = ["gn"]


@contextmanager
def norm_scope(norm_type: str):
    """All neck/head blocks built inside this scope use `norm_type` (backbone untouched)."""
    prev = _ACTIVE_NORM[0]
    _ACTIVE_NORM[0] = (norm_type or "gn").lower()
    try:
        yield
    finally:
        _ACTIVE_NORM[0] = prev


def _gn(channels: int) -> nn.Module:
    return make_norm(_ACTIVE_NORM[0], channels)


class ConvGNAct(nn.Sequential):
    def __init__(
        self,
        cin: int,
        cout: int,
        k: int = 3,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
    ):
        pad = k // 2
        layers: list[nn.Module] = [
            nn.Conv2d(cin, cout, k, stride=stride, padding=pad, groups=groups, bias=False),
            _gn(cout),
        ]
        if act:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class TinyIR(nn.Module):
    """Small inverted residual block."""

    def __init__(self, cin: int, cout: int, stride: int = 1, expand: float = 2.0):
        super().__init__()
        mid = max(cin, int(round(cin * expand)))
        self.use_res = stride == 1 and cin == cout
        self.expand = ConvGNAct(cin, mid, k=1) if mid != cin else nn.Identity()
        self.dw = ConvGNAct(mid, mid, k=3, stride=stride, groups=mid)
        self.proj = nn.Sequential(nn.Conv2d(mid, cout, 1, bias=False), _gn(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(self.dw(self.expand(x)))
        return x + y if self.use_res else y


class DSResidual(nn.Module):
    """Depthwise-Separable Residual Refinement Block.

    DW 3x3 -> GN -> SiLU -> PW 1x1 -> GN -> Residual Add -> SiLU.
    """

    def __init__(self, c: int = 32, use_n2: bool = True):
        super().__init__()
        self.dw = nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False)
        self.n1 = _gn(c)
        self.pw = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.n2 = _gn(c) if use_n2 else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.n1(self.dw(x)))
        y = self.n2(self.pw(y))
        return self.act(x + y)


class DepthwiseDilated(nn.Module):
    """Depthwise 3x3 convolution with configurable dilation."""

    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.norm = _gn(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))
