"""Conservative Scale-Factorized Measure Recovery (CSF-MR) Head.

Generalizes Stride-4->2 DSIMR into exact two-scale measure disintegration:
    y_hat(v) = M_k(F_coarse^HDC) * softmax_{u in B_k}(a_fine(u; F_4^Plain))

By construction:
  1. Exact conservation: sum_{v in B_k} y_hat(v) == M_k identically for every coarse block B_k.
  2. Wide-RF HDC [1, 2, 3] (TRF=399 px) is strictly isolated to the coarse Stride-16 (or Stride-8)
     mass & zero-support branch and never contaminates crisp P4 features.
  3. Crisp PlainFPN P4 drives only relative intra-block Stride-2 sub-cell allocation logits a_fine.
  4. 100% ONNX opset-17 native (Reshape + Transpose + Softmax + Mul; zero loops, zero Stride-2 GN).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .density_activation import _compact_c1_inverse, _density_activate, _softplus_inverse
from .necks.blocks import ConvGNAct, DepthwiseDilated

_M0_DEFAULT: float = 0.015763
_BIAS_DEFAULT: float = math.log(math.exp(_M0_DEFAULT) - 1.0)


class CSFMRSubpixelHead(nn.Module):
    """Conservative Scale-Factorized Measure Recovery head (Stride-16/8 -> Stride-2)."""

    def __init__(
        self,
        width: int = 48,
        init_bias: float = _BIAS_DEFAULT,
        temp_softplus: bool = True,
        floor_tau: float = 0.001,
        density_adaptive_scale: bool = True,
        density_scale_gamma: float = 0.15,
        density_scale_learnable: bool = False,
        head_activation: str = "softplus",
        head_blocks: int = 1,
        subpixel_kernel_size: int = 3,
        dsimr_init_z_s: float = 0.0,
        block_stride: int = 16,
        use_hdc: bool = True,
        hdc_dilations: tuple[int, ...] = (1, 2, 3),
    ) -> None:
        super().__init__()
        bs = int(block_stride)
        if bs not in (8, 16):
            raise ValueError(f"CSFMRSubpixelHead requires block_stride in (8, 16), got {bs}")
        self.width = int(width)
        self.block_stride = bs
        self.subcell_factor = bs // 2  # 8 (8x8=64 sub-cells) for stride 16; 4 (4x4=16) for stride 8
        self.use_hdc = bool(use_hdc)
        self.head_activation = str(head_activation).lower().strip()
        self.floor_tau = float(floor_tau) / 4.0
        self.subpixel_stride2 = True
        self._last_support_logit: torch.Tensor | None = None

        # --- 1. Coarse Mass & Zero-Support Branch (Stride-16 HDC, strictly isolated from P4) ---
        if self.use_hdc and len(hdc_dilations) > 0:
            self.coarse_hdc: nn.ModuleList | None = nn.ModuleList(
                [DepthwiseDilated(width, dilation=int(d)) for d in hdc_dilations]
            )
        else:
            self.coarse_hdc = None
        self.coarse_proj = ConvGNAct(width, width, k=1)
        self.coarse_head = nn.Conv2d(width, 2, kernel_size=1, bias=True)
        nn.init.normal_(self.coarse_head.weight, std=0.01)

        # Exact Step-0 expectation parity: E[y_hat(v)] == m0 / 4 per Stride-2 sub-cell
        m0 = math.log1p(math.exp(float(init_bias)))
        z_s_init = float(dsimr_init_z_s)
        s0 = 1.0 / (1.0 + math.exp(-z_s_init))
        target_sub = (m0 / 4.0) / s0
        self.adaptive_scale_ref: float = 0.0
        if self.head_activation == "relu":
            b_lambda = target_sub
        elif self.head_activation == "compact_c1":
            b_lambda = _compact_c1_inverse(target_sub, self.floor_tau)
        else:
            b_lambda = _softplus_inverse(target_sub + 0.5 * self.floor_tau)
            self.adaptive_scale_ref = float(b_lambda) + math.log(4.0)
        with torch.no_grad():
            self.coarse_head.bias.copy_(torch.tensor([z_s_init, float(b_lambda)], dtype=torch.float32))

        self.temp_softplus = bool(temp_softplus)
        self.tau: nn.Parameter | None = nn.Parameter(torch.ones(1)) if self.temp_softplus else None
        self.density_adaptive_scale = bool(density_adaptive_scale)
        if self.density_adaptive_scale and bool(density_scale_learnable):
            self.density_scale_gamma: nn.Parameter | float = nn.Parameter(
                torch.tensor([float(density_scale_gamma)])
            )
        else:
            self.density_scale_gamma = float(density_scale_gamma)

        # --- 2. Fine Intra-Block Allocation Branch (crisp PlainFPN P4 -> Stride-2 logits) ---
        pre_k = max(3, int(subpixel_kernel_size))
        fine_layers: list[nn.Module] = []
        for _ in range(max(1, int(head_blocks))):
            fine_layers.append(ConvGNAct(width, width, 3, groups=width))
            fine_layers.append(ConvGNAct(width, width, 1))
        alloc_conv = nn.Conv2d(width, 4, kernel_size=pre_k, padding=pre_k // 2, bias=True)
        nn.init.normal_(alloc_conv.weight, std=0.01 / float(pre_k))
        with torch.no_grad():
            gen = torch.Generator(device="cpu").manual_seed(1337)
            eps = torch.empty(alloc_conv.weight.shape, dtype=torch.float32).normal_(0.0, 1e-4, generator=gen)
            alloc_conv.weight.copy_(alloc_conv.weight[:1].repeat(4, 1, 1, 1) + eps.to(alloc_conv.weight))
            nn.init.zeros_(alloc_conv.bias)
        fine_layers.append(alloc_conv)
        self.fine_body = nn.Sequential(*fine_layers)
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)

    def _compute_coarse_features(
        self, p16: torch.Tensor, p8: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.coarse_hdc is not None:
            h = p16
            accum = torch.zeros_like(p16)
            for blk in self.coarse_hdc:
                h = blk(h)
                accum = accum + h
            h_coarse = self.coarse_proj(p16 + accum)
        else:
            h_coarse = self.coarse_proj(p16)
        if self.block_stride == 8:
            if p8 is None:
                raise ValueError("CSFMRSubpixelHead(block_stride=8) requires p8 feature tensor.")
            h_coarse = p8 + F.interpolate(h_coarse, size=p8.shape[-2:], mode="bilinear", align_corners=False)
        return h_coarse

    def forward_decomposed(
        self,
        p4: torch.Tensor,
        p16: torch.Tensor,
        p8: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (y0, m_coarse, p_blk, z_s, z_r) for exact measure-disintegration diagnostics."""
        h_coarse = self._compute_coarse_features(p16, p8=p8)
        coarse_out = self.coarse_head(h_coarse)
        z_s = coarse_out[:, 0:1].float()
        z_r = coarse_out[:, 1:2].float()
        self._last_support_logit = z_s

        y_rate = _density_activate(
            z_r,
            temp_softplus=self.temp_softplus,
            tau=self.tau,
            density_curvature=False,
            curvature_alpha=None,
            gated_density_curvature=False,
            curvature_dense_threshold=0.15,
            curvature_gate_beta=0.03,
            curvature_pool_kernel=8,
            curv_scale=4.0,
            floor_tau=self.floor_tau,
            density_adaptive_scale=self.density_adaptive_scale,
            density_scale_gamma=self.density_scale_gamma,
            adaptive_scale_ref=self.adaptive_scale_ref,
            curvature_pade=False,
            head_activation=self.head_activation,
        )
        m_avg = y_rate * torch.sigmoid(z_s)  # [B, 1, H_c, W_c]

        a_fine = self.pixel_shuffle(self.fine_body(p4)).float()  # [B, 1, H2, W2]
        b, _, hc, wc = m_avg.shape
        r = self.subcell_factor
        h2, w2 = a_fine.shape[-2:]
        if not torch.onnx.is_in_onnx_export() and (h2 != hc * r or w2 != wc * r):
            raise ValueError(
                f"CSF-MR lattice mismatch: fine ({h2}x{w2}) != coarse ({hc}x{wc}) * {r}. "
                "Requires standard OS=16 backbone with input padded to multiple of 16."
            )

        n_sub = r * r
        a_blk = a_fine.view(b, 1, hc, r, wc, r).permute(0, 1, 2, 4, 3, 5).reshape(b, 1, hc, wc, n_sub)
        p_blk = F.softmax(a_blk, dim=-1)
        m_coarse = m_avg * float(n_sub)
        y_blk = m_coarse.unsqueeze(-1) * p_blk
        y0 = y_blk.view(b, 1, hc, wc, r, r).permute(0, 1, 2, 4, 3, 5).reshape(b, 1, h2, w2)
        return y0, m_coarse, p_blk, z_s, z_r

    def forward_with_logits(
        self,
        f: torch.Tensor,
        scale_weights: torch.Tensor | None = None,
        need_full_z0: bool = False,
        force_activate: bool = False,
        p16: torch.Tensor | None = None,
        p8: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del scale_weights, force_activate
        if p16 is None:
            raise ValueError("CSFMRSubpixelHead requires coarse feature tensor p16.")
        y0, _, _, _, z_r = self.forward_decomposed(f, p16=p16, p8=p8)
        if need_full_z0:
            r = self.subcell_factor
            z0 = z_r.repeat_interleave(r, dim=-2).repeat_interleave(r, dim=-1)
        else:
            z0 = z_r
        return z0, y0

    def forward(
        self,
        f: torch.Tensor,
        p16: torch.Tensor | None = None,
        p8: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_logits(f, p16=p16, p8=p8, need_full_z0=False)[1]


__all__ = ["CSFMRSubpixelHead"]
