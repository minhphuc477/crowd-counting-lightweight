"""Unit, mathematical invariant, WD-exemption, and gradient tests for VBSRF-FPN."""
from __future__ import annotations

import pytest
import torch

from rmr_core.necks.vb_rf_fpn import VBSRFFPNNeck
from rmr_v3.config.validator import validate_v3_config
from rmr_v3.losses.point_supervision import bayesian_loss
from rmr_v3.model import RMRv3, RMRv3Config
from rmr_v3.optim.builder import build_v3_optimizer


def _make_model(neck_type: str) -> RMRv3:
    cfg = RMRv3Config(
        output_stride=2,
        subpixel_stride2=True,
        subpixel_kernel_size=3,
        head_type="dsimr_subpixel",
        dsimr_init_z_s=0.0,
        head_activation="softplus",
        density_adaptive_scale=True,
        density_scale_gamma=0.15,
        feature_width=48,
        max_trainable_params=300000,
        backbone_name="mobilenetv4_conv_small.e2400_r224_in1k",
        backbone_stride_mode="standard",
        backbone_max_stage2_blocks=4,
        pretrained=False,
        neck_type=neck_type,
        context_dilations=(),
        hdc_dilations=(1, 2, 3),
        use_aspp_gap=False,
        enable_regional_head=False,
        enable_solver=False,
        solver_mode="direct",
        floor_tau=0.001,
    )
    return RMRv3(cfg)


def test_vb_rf_fpn_variance_equalization_and_convex_bound() -> None:
    """Verify Mechanism 1 equalizes cross-scale norms and Mechanism 2 enforces convex norm bound."""
    torch.manual_seed(7)
    neck = VBSRFFPNNeck(in_channels=(24, 48, 64), width=48, use_balanced_fusion=True, use_spatial_rf_select=True).eval()
    c4 = torch.randn(2, 24, 32, 32)
    c8 = torch.randn(2, 48, 16, 16)
    c16 = torch.randn(2, 64, 8, 8)

    with torch.no_grad():
        p4, p8, p16 = neck(c4, c8, c16)
        w = neck._last_rf_weights
        assert w is not None and w.shape == (2, 3, 8, 8)
        assert (w >= 0.0).all()
        assert torch.allclose(w.sum(dim=1), torch.ones(2, 8, 8), atol=1e-6)

        # Verify unit-variance equalization on mismatched input scales (e.g. 5x bloated up-feature)
        x_small = torch.randn(2, 48, 16, 16) * 0.5
        x_huge = torch.randn(2, 48, 16, 16) * 5.0
        n_small = neck.eq_l4(x_small).norm()
        n_huge = neck.eq_u8(x_huge).norm()
        assert abs(float(n_huge / n_small) - 1.0) < 1e-4

        # Verify convex RF output is bounded by unit-variance norm (no 1.93x HDC blowup)
        l16 = neck.lat16(c16)
        b0 = neck.rf_norm0(l16)
        b1 = neck.rf_norm1(neck.rf_dw1(l16))
        b2 = neck.rf_norm2(neck.rf_dw3(neck.rf_dw2(neck.rf_dw1(l16))))
        fused = w[:, 0:1] * b0 + w[:, 1:2] * b1 + w[:, 2:3] * b2
        assert float(fused.norm()) <= float(max(b0.norm(), b1.norm(), b2.norm())) + 1e-4

    assert p4.shape == (2, 48, 32, 32)
    assert p8.shape == (2, 48, 16, 16)
    assert p16.shape == (2, 48, 8, 8)


@pytest.mark.parametrize(
    "neck_type,min_p,max_p",
    [
        ("vb_fpn", 225350, 225500),
        ("srf_fpn", 229350, 229550),
        ("vb_rf_fpn", 229450, 229650),
    ],
)
def test_vb_rf_fpn_variants_params_shapes_and_validator(neck_type: str, min_p: int, max_p: int) -> None:
    """All three 2x2 ablation neck variants pass validator, param budget, and odd shapes."""
    validate_v3_config({"model": {"output_stride": 2, "subpixel_stride2": True, "neck_type": neck_type, "head_type": "dsimr_subpixel"}})
    model = _make_model(neck_type).eval()
    n_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert min_p <= n_p <= max_p, f"{neck_type} params={n_p}"
    with torch.no_grad():
        for h, w in [(512, 512), (373, 507)]:
            out = model(torch.randn(1, 3, h, w))
            assert out.y.shape == (1, 1, (h + 1) // 2, (w + 1) // 2)
            assert (out.y >= 0).all() and torch.isfinite(out.y).all()


def test_vb_rf_fpn_gradients_and_wd_exemption() -> None:
    """Every VBSRF-FPN component gets non-zero gradients and 1D balance scales are WD-exempt."""
    model = _make_model("vb_rf_fpn")
    opt = build_v3_optimizer(model, {"train": {"weight_decay": 1e-4, "backbone_lr_scale": 0.25}}, lr_init=3e-4)
    no_decay_ids = {id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    assert id(model.fusion.gamma_8) in no_decay_ids
    assert id(model.fusion.gamma_4) in no_decay_ids
    assert id(model.fusion.rf_router.bias) in no_decay_ids

    model.train()
    x = torch.randn(2, 3, 128, 128)
    pts = [torch.tensor([[20.0, 30.0], [90.0, 80.0]]), torch.tensor([[64.0, 64.0]])]
    out = model(x)
    loss = bayesian_loss(
        out.y, pts, sigma=8.0, background_ratio=0.05, stride=2,
        canonical_background=True, adaptive_sigma=True, sigma_min=2.0, sigma_max=8.0,
    )
    loss.backward()

    for label, tensor in [
        ("gamma_8", model.fusion.gamma_8),
        ("gamma_4", model.fusion.gamma_4),
        ("rf_router.weight", model.fusion.rf_router.weight),
        ("rf_dw1.conv.weight", model.fusion.rf_dw1.conv.weight),
        ("rf_dw2.conv.weight", model.fusion.rf_dw2.conv.weight),
        ("rf_dw3.conv.weight", model.fusion.rf_dw3.conv.weight),
        ("ctx_proj", model.fusion.ctx_proj[0].weight),
        ("dsimr_proj", model.fine_head.dsimr_proj.weight),
    ]:
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all(), f"Bad grad on {label}"
        assert float(tensor.grad.abs().sum()) > 0.0, f"Zero grad on {label}"
