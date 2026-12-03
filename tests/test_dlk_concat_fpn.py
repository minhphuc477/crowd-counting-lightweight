"""Unit tests for DecoupledDLKConcatNeck (dlk_concat_fpn) architectural invariants."""
from __future__ import annotations

import io
import numpy as np
import onnxruntime as ort
import torch

from rmr_core.necks import DecoupledDLKConcatNeck
from rmr_v3.model import RMRv3, RMRv3Config
from rmr_v3.optim.builder import build_v3_optimizer


def _make_dlk_model() -> RMRv3:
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
        max_trainable_params=250000,
        backbone_name="mobilenetv4_conv_small.e2400_r224_in1k",
        backbone_stride_mode="standard",
        backbone_max_stage2_blocks=4,
        pretrained=False,
        neck_type="dlk_concat_fpn",
        enable_regional_head=False,
        enable_solver=False,
        solver_mode="direct",
    )
    return RMRv3(cfg)


def test_dlk_concat_shapes_and_param_budget() -> None:
    model = _make_dlk_model().eval()
    assert isinstance(model.fusion, DecoupledDLKConcatNeck)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 225_000, f"Expected <225k params, got {n_params}"
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out = model(x)
    assert out.y.shape == (1, 1, 128, 128)
    assert torch.isfinite(out.y).all()


def test_dlk_concat_wd_exemption_and_zero_init_grad_flow() -> None:
    model = _make_dlk_model().train()
    assert model.fusion.ctx_alpha.ndim == 1
    assert torch.allclose(model.fusion.ctx_alpha, torch.zeros_like(model.fusion.ctx_alpha))

    # Verify ctx_alpha lands in no_decay optimizer group
    opt = build_v3_optimizer(model, {"train": {"weight_decay": 1e-4, "backbone_lr_scale": 0.25}}, lr_init=3e-4)
    no_decay_ids = {
        id(p) for g in opt.param_groups if float(g["weight_decay"]) == 0.0 for p in g["params"]
    }
    assert id(model.fusion.ctx_alpha) in no_decay_ids

    # Step 1: ctx_alpha receives non-zero gradient; Step 2: ctx16 weights receive non-zero gradient
    x = torch.randn(2, 3, 128, 128)
    loss = model(x).y.sum()
    loss.backward()
    assert model.fusion.ctx_alpha.grad is not None
    assert model.fusion.ctx_alpha.grad.abs().sum().item() > 0.0
    opt.step()
    opt.zero_grad()

    loss2 = model(x).y.sum()
    loss2.backward()
    ctx_grad_norm = sum(p.grad.abs().sum().item() for p in model.fusion.ctx16.parameters() if p.grad is not None)
    assert ctx_grad_norm > 0.0


def test_dlk_concat_preserves_dc_amplitude_and_onnx_parity() -> None:
    model = _make_dlk_model().eval()
    torch.manual_seed(0)
    x_low = torch.randn(1, 3, 128, 128) * 0.2
    x_high = torch.randn(1, 3, 128, 128) * 2.0
    with torch.no_grad():
        p4_l = model.fusion(*model.encoder(x_low))[0].abs().mean().item()
        p4_h = model.fusion(*model.encoder(x_high))[0].abs().mean().item()
    # Unlike InstanceNorm (ratio ~1.0), BatchNorm preserves input energy scaling
    assert (p4_h / max(p4_l, 1e-8)) > 2.0

    # ONNX opset-17 export parity
    class _Wrap(torch.nn.Module):
        def __init__(self, m: RMRv3) -> None:
            super().__init__()
            self.m = m

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.m(inp).y

    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        pt_y = model(x).y.numpy()
    buf = io.BytesIO()
    torch.onnx.export(
        _Wrap(model).eval(), x, buf, opset_version=17, input_names=["x"], output_names=["y"],
        do_constant_folding=True, dynamo=False,
    )
    sess = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
    ort_y = sess.run(None, {"x": x.numpy()})[0]
    assert float(np.max(np.abs(pt_y - ort_y))) < 1e-5
