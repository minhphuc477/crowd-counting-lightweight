"""Rigorous architectural, mathematical, gradient, and ONNX tests for CSF-MR."""
from __future__ import annotations

import math
import pytest
import torch

from rmr_core.csf_mr_head import CSFMRSubpixelHead
from rmr_v3.config.validator import validate_v3_config
from rmr_v3.losses.point_supervision import bayesian_loss
from rmr_v3.model import RMRv3, RMRv3Config


def _make_csf_mr_model(block_stride: int = 16, use_hdc: bool = True) -> RMRv3:
    cfg = RMRv3Config(
        output_stride=2,
        subpixel_stride2=True,
        subpixel_kernel_size=3,
        head_type="csf_mr_subpixel",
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
        neck_type="additive",
        context_dilations=(),
        use_aspp_gap=False,
        enable_regional_head=False,
        enable_solver=False,
        solver_mode="direct",
        floor_tau=0.001,
        csf_block_stride=block_stride,
        csf_use_hdc=use_hdc,
        hdc_dilations=(1, 2, 3),
    )
    return RMRv3(cfg)


@pytest.mark.parametrize("block_stride", [16, 8])
@pytest.mark.parametrize("use_hdc", [True, False])
def test_csf_mr_exact_mass_conservation_and_orthogonality(block_stride: int, use_hdc: bool) -> None:
    """Verify exact sum_{v in B_k} y_hat(v) == M_k and strict coarse/fine independence."""
    torch.manual_seed(42)
    head = CSFMRSubpixelHead(
        width=48, block_stride=block_stride, use_hdc=use_hdc, dsimr_init_z_s=0.0
    ).eval()
    p4 = torch.randn(2, 48, 32, 32)
    p8 = torch.randn(2, 48, 16, 16)
    p16 = torch.randn(2, 48, 8, 8)

    with torch.no_grad():
        y0, m_coarse, p_blk, z_s, _ = head.forward_decomposed(p4, p16=p16, p8=p8)

    r = block_stride // 2
    hc, wc = m_coarse.shape[-2:]
    assert y0.shape == (2, 1, 64, 64)
    assert (y0 >= 0).all()
    assert torch.isfinite(y0).all()
    assert torch.allclose(p_blk.sum(dim=-1), torch.ones_like(m_coarse), atol=1e-6)

    # Exact block-level conservation: sum of Stride-2 sub-cells in each block == M_k
    y_block_sum = y0.view(2, 1, hc, r, wc, r).sum(dim=(3, 5))
    assert torch.allclose(y_block_sum, m_coarse, atol=1e-5, rtol=1e-5)
    assert torch.allclose(y0.sum(dim=(-2, -1)), m_coarse.sum(dim=(-2, -1)), atol=1e-4)

    # Strict decoupling check: changing p16 leaves p_blk identical; changing p4 leaves m_coarse identical
    with torch.no_grad():
        _, m_coarse_p4mod, p_blk_p4mod, _, _ = head.forward_decomposed(p4 * 3.0 + 1.0, p16=p16, p8=p8)
        _, m_coarse_p16mod, p_blk_p16mod, _, _ = head.forward_decomposed(p4, p16=p16 * 3.0 + 1.0, p8=p8)
    assert torch.allclose(m_coarse_p4mod, m_coarse, atol=1e-6)
    assert torch.allclose(p_blk_p16mod, p_blk, atol=1e-6)
    assert not torch.allclose(p_blk_p4mod, p_blk, atol=1e-4)


def test_csf_mr_step0_expectation_calibration() -> None:
    """Step-0 density expectation matches canonical m0 / 4 per Stride-2 cell."""
    m0 = 0.015763
    init_bias = math.log(math.exp(m0) - 1.0)
    head = CSFMRSubpixelHead(
        width=48, init_bias=init_bias, floor_tau=0.001, dsimr_init_z_s=0.0, block_stride=16
    ).eval()
    with torch.no_grad():
        # Zero weights on final linear projections isolate exact Step-0 bias calibration
        head.coarse_head.weight.zero_()
        head.fine_body[-1].weight.zero_()
        y0, m_coarse, p_blk, _, _ = head.forward_decomposed(
            torch.zeros(1, 48, 32, 32), p16=torch.zeros(1, 48, 8, 8)
        )
    expected_s2 = m0 / 4.0
    assert abs(float(y0.mean()) - expected_s2) / expected_s2 < 0.02
    assert torch.allclose(p_blk, torch.full_like(p_blk, 1.0 / 64.0), atol=1e-6)
    assert abs(float(m_coarse.mean()) - expected_s2 * 64.0) / (expected_s2 * 64.0) < 0.02


def test_csf_mr_full_model_params_shapes_and_gradients() -> None:
    """Verify full RMRv3 CSF-MR param budget (~229k), odd shapes, and non-zero gradients."""
    model = _make_csf_mr_model(block_stride=16, use_hdc=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 225000 <= n_params <= 235000, f"Unexpected CSF-MR param count: {n_params}"

    # Odd non-divisible-by-16 validation resolution check
    model.eval()
    with torch.no_grad():
        for h, w in [(512, 512), (373, 507), (256, 384)]:
            out = model(torch.randn(1, 3, h, w))
            assert out.y.shape == (1, 1, (h + 1) // 2, (w + 1) // 2)
            assert (out.y >= 0).all() and torch.isfinite(out.y).all()

    # Real BayesianLoss + Count gradient flow check across ALL branches
    model.train()
    x = torch.randn(2, 3, 128, 128)
    pts = [torch.tensor([[20.0, 30.0], [85.0, 90.0]]), torch.tensor([[64.0, 64.0]])]
    out = model(x)
    loss = bayesian_loss(
        out.y, pts, sigma=8.0, background_ratio=0.05, stride=2,
        canonical_background=True, adaptive_sigma=True, sigma_min=2.0, sigma_max=8.0,
    )
    loss.backward()

    for label, sub in [
        ("coarse_hdc", model.fine_head.coarse_hdc),
        ("coarse_head", model.fine_head.coarse_head),
        ("fine_body", model.fine_head.fine_body),
    ]:
        grads = [p.grad for p in sub.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads), f"Bad grad in {label}"
        assert sum(float(g.abs().sum()) for g in grads) > 0.0, f"Zero grad in {label}"
    assert (model.fine_head.tau is None) == (not model.cfg.temp_softplus)


def test_csf_mr_validator_fail_closed() -> None:
    """Validator rejects incompatible stride_mode or invalid csf_block_stride."""
    base = {
        "model": {
            "output_stride": 2,
            "subpixel_stride2": True,
            "head_type": "csf_mr_subpixel",
            "backbone_stride_mode": "standard",
            "csf_block_stride": 16,
        }
    }
    validate_v3_config(base)

    bad_stride = {"model": {**base["model"], "csf_block_stride": 32}}
    with pytest.raises(ValueError, match="csf_block_stride"):
        validate_v3_config(bad_stride)

    bad_os8 = {"model": {**base["model"], "backbone_stride_mode": "dilated_os8"}}
    with pytest.raises(ValueError, match="backbone_stride_mode='standard'"):
        validate_v3_config(bad_os8)
