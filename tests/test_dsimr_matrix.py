"""Unit tests for DSIMR ablation head variants (dsimr_subpixel, dsimr_no_gate, dsimr_no_alloc)."""
from __future__ import annotations

import torch
from rmr_v3.model import RMRv3, RMRv3Config


def _build(head_type: str) -> RMRv3:
    cfg = RMRv3Config(
        output_stride=2,
        subpixel_stride2=True,
        subpixel_kernel_size=3,
        head_type=head_type,
        dsimr_init_z_s=0.0,
        head_activation="softplus",
        density_adaptive_scale=True,
        density_scale_gamma=0.15,
        feature_width=48,
        max_trainable_params=250000,
        backbone_name="mobilenetv4_conv_small.e2400_r224_in1k",
        backbone_stride_mode="standard",
        backbone_max_stage2_blocks=4,
        pretrained=False,
        neck_type="additive",
        context_dilations=(),
        enable_regional_head=False,
        enable_solver=False,
        solver_mode="direct",
    )
    return RMRv3(cfg)


def test_dsimr_ablation_variants_forward_backward_and_invariants() -> None:
    x = torch.randn(1, 3, 128, 128)
    for ht in ("dw_subpixel", "dsimr_subpixel", "dsimr_no_gate", "dsimr_no_alloc"):
        m = _build(ht).train()
        out = m(x)
        assert out.y.shape == (1, 1, 64, 64)
        assert torch.isfinite(out.y).all()
        assert (out.y >= 0.0).all()
        if ht == "dsimr_no_alloc":
            # Uniform 2x2 sub-cell allocation -> all 4 pixels in each 2x2 block are identical
            y = out.y[0, 0]
            assert torch.allclose(y[0::2, 0::2], y[0::2, 1::2], atol=1e-6)
            assert torch.allclose(y[0::2, 0::2], y[1::2, 0::2], atol=1e-6)
            assert torch.allclose(y[0::2, 0::2], y[1::2, 1::2], atol=1e-6)
        out.y.sum().backward()
        if ht == "dsimr_no_gate":
            # Support gate channel 0 receives zero gradient; rate channel 1 receives non-zero gradient
            g = m.fine_head.dsimr_proj.weight.grad
            assert g is not None
            assert g[0].abs().sum().item() == 0.0
            assert g[1].abs().sum().item() > 0.0
