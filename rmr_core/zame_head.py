from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .necks import ConvGNAct


class ZeroAnchoredBinHead(nn.Module):
    """Zero-Anchored Multi-Scale Expectational (ZAME) Stride-2 Density Head.

    Unifies exact background suppression (b_0 = 0), well-conditioned log-spaced
    expectational density regression across 4 orders of magnitude, and an open-ended
    continuous tail on the highest bin (preventing EBC-style upper-bound clipping):

        p = Softmax(z_bins) in Delta^{K-1},  b_0 = 0,  b_1..b_{K-1} log-spaced
        m_4 = sum_{k=1}^{K-2} p_k * b_k + p_{K-1} * (b_{K-1} + Softplus(z_tail))
        y_2 = PixelShuffle_2( (m_4 / 4) * (4 * Softmax_4(z_sub)) )

    Trained end-to-end with point supervision (Bayesian / OT) at Stride-2 without
    requiring discrete block-count labels.
    """

    def __init__(
        self,
        width: int = 48,
        init_bias: float = -4.1422,
        num_bins: int = 16,
        b_min: float = 0.005,
        b_max: float = 4.0,
        head_blocks: int = 1,
        subpixel_kernel_size: int = 3,
    ):
        super().__init__()
        if num_bins < 4:
            raise ValueError(f"num_bins must be >= 4, got {num_bins}")
        self.width = int(width)
        self.num_bins = int(num_bins)
        self.subpixel_stride2 = True
        self.temp_softplus = False
        self.scale_conditioned = False
        self.density_curvature = False
        self.dsimr_mode = False
        self._last_support_logit: torch.Tensor | None = None
        self._last_intensity_cell: torch.Tensor | None = None

        blocks: list[nn.Module] = []
        for _ in range(max(1, int(head_blocks))):
            blocks.append(ConvGNAct(width, width, 3, groups=width))
            blocks.append(ConvGNAct(width, width, 1))
        pre_k = max(3, int(subpixel_kernel_size))
        blocks.append(nn.Conv2d(width, 4, kernel_size=pre_k, padding=pre_k // 2))
        self.body = nn.Sequential(*blocks)

        final_conv: nn.Conv2d = self.body[-1]  # type: ignore[assignment]
        nn.init.normal_(final_conv.weight, std=0.01 / float(pre_k))
        nn.init.zeros_(final_conv.bias)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)

        # Bins: b_0 = 0.0 (exact zero anchor), b_1..b_{K-1} log-spaced in [b_min, b_max]
        pos_bins = torch.logspace(math.log10(float(b_min)), math.log10(float(b_max)), steps=num_bins - 1)
        bins = torch.cat([torch.zeros(1), pos_bins], dim=0)
        self.register_buffer("bin_centers", bins, persistent=True)

        # Single 1x1 projection: K bin logits + 1 open-tail logit
        self.bin_proj = nn.Conv2d(width, num_bins + 1, kernel_size=1, bias=True)
        nn.init.normal_(self.bin_proj.weight, std=0.01)
        self._init_calibrated_bias(init_bias)

    def _init_calibrated_bias(self, init_bias: float) -> None:
        """Calibrate bin biases so Step-0 Stride-4 expectation equals m0 = softplus(init_bias)."""
        m0 = math.log1p(math.exp(float(init_bias)))
        pos_b = self.bin_centers[1:]
        # Prefer alpha=1.0 weighting (keeps p_0 ~ 0.55 for maximum initial softmax gradient);
        # fall back to alpha=0.0 if m0 exceeds 0.8 * weighted mean.
        w = pos_b[0] / pos_b
        b_bar = float((w * pos_b).sum().item() / w.sum().item())
        if m0 >= 0.8 * b_bar:
            w = torch.ones_like(pos_b)
            b_bar = float(pos_b.mean().item())
        # Solve: (c_scale * sum(w * b)) / (1 + c_scale * sum(w)) = m0
        sw = float(w.sum().item())
        swb = float((w * pos_b).sum().item())
        denom = max(swb - m0 * sw, 1e-6)
        c_scale = max(m0 / denom, 1e-6)

        bias = torch.zeros(self.num_bins + 1, dtype=torch.float32)
        bias[0] = 0.0
        bias[1 : self.num_bins] = torch.log(w * c_scale)
        bias[self.num_bins] = -6.0  # negligible initial open-tail (~0.0025)
        with torch.no_grad():
            self.bin_proj.bias.copy_(bias)

    def forward_with_logits(
        self,
        f: tuple[torch.Tensor, ...] | torch.Tensor,
        scale_weights: torch.Tensor | None = None,
        need_full_z0: bool = False,
        force_activate: bool = False,
        p16: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(f, tuple):
            f = f[0]
        h4 = self.body[:-1](f)
        z_sub = self.body[-1](h4)
        alpha = 4.0 * F.softmax(z_sub, dim=1)  # exact mass conservation: sum=4 -> mean=1

        raw = self.bin_proj(h4)
        z_bins = raw[:, : self.num_bins]
        z_tail = raw[:, self.num_bins : self.num_bins + 1]

        probs = F.softmax(z_bins, dim=1)
        # Expose log-odds of foreground (1 - p_0) / p_0 for diagnostics
        p0 = probs[:, 0:1].clamp(1e-6, 1.0 - 1e-6)
        self._last_support_logit = torch.log((1.0 - p0) / p0)

        bins = self.bin_centers.to(device=probs.device, dtype=probs.dtype).view(1, self.num_bins, 1, 1)
        m4_base = (probs * bins).sum(dim=1, keepdim=True)
        m4_tail = probs[:, self.num_bins - 1 : self.num_bins] * F.softplus(z_tail)
        m4 = m4_base + m4_tail  # Stride-4 total cell count

        y0 = self.pixel_shuffle((m4 * 0.25) * alpha)
        z0 = self.pixel_shuffle(m4.expand(-1, 4, -1, -1)) if need_full_z0 else m4
        return z0, y0

    def forward_logits(
        self,
        f: tuple[torch.Tensor, ...] | torch.Tensor,
        scale_weights: torch.Tensor | None = None,
        p16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_logits(f, scale_weights=scale_weights, p16=p16)[0]

    def activate(self, z: torch.Tensor, scale_weights: torch.Tensor | None = None) -> torch.Tensor:
        return z

    def forward(
        self,
        f: tuple[torch.Tensor, ...] | torch.Tensor,
        scale_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_logits(f, scale_weights=scale_weights)[1]
