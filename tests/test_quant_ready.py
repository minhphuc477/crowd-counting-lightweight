from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rmr_v3.losses.quant_ready import (
    DualHingeQuantReadyLoss,
    DualHingeQuantReadyLossV2,
    DualHingeQuantReadyLossV3,
    FP32MeasureAnchorLoss,
    KURELoss,
)


class ToyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
        self.conv3 = nn.Conv2d(16, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(F.relu(self.conv2(F.relu(self.conv1(x)))))


def _toy_model(seed: int = 0) -> ToyNet:
    torch.manual_seed(seed)
    model = ToyNet()
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.uniform_(m.weight, -0.1, 0.1)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return model


def test_alias_and_legacy_interface() -> None:
    assert DualHingeQuantReadyLossV2 is DualHingeQuantReadyLoss
    model = _toy_model()
    loss_v2 = DualHingeQuantReadyLoss(model, lambda_w=3.0, lambda_a=3.0, tau_w=2.8, tau_a=2.8)
    total, logs = loss_v2(torch.device("cpu"))
    assert total.item() == 0.0
    assert "loss_qready" in logs
    loss_v2.clear_buffers()
    loss_v2.remove_hooks()


def test_v3_zero_when_compliant() -> None:
    model = _toy_model()
    x = torch.randn(2, 3, 16, 16)
    loss_fn = DualHingeQuantReadyLossV3(model, lambda_w=2.0, lambda_a=2.0, tau_w=1e6, tau_a=1e6)
    _ = model(x)
    total, logs = loss_fn(torch.device("cpu"))
    assert total.item() == 0.0
    assert logs["loss_qr_w"] == 0.0
    assert logs["loss_qr_a"] == 0.0
    assert logs["qready_w_viol_layers"] == 0.0
    assert logs["qready_max_act_ratio"] > 0.0
    # Buffers are cleared after forward.
    assert len(loss_fn._act_losses) == 0
    loss_fn.remove_hooks()


def test_v3_weight_crest_hinge_grad_only_on_violating_channels() -> None:
    model = _toy_model()
    with torch.no_grad():
        model.conv2.weight[0, 0, 0, 0] = 5.0  # huge crest on output channel 0 only
    loss_fn = DualHingeQuantReadyLossV3(model, lambda_w=2.0, lambda_a=0.0, tau_w=2.6, tau_a=2.8)
    total, logs = loss_fn(torch.device("cpu"))
    assert total.item() > 0.0
    assert logs["loss_qr_w"] == total.item()
    assert logs["loss_qr_a"] == 0.0
    assert logs["qready_max_crest"] > 2.6
    assert logs["qready_w_viol_layers"] == 1.0
    total.backward()
    assert model.conv2.weight.grad is not None
    assert model.conv2.weight.grad[0].abs().sum().item() > 0.0
    assert model.conv2.weight.grad[1:].abs().max().item() == 0.0
    assert model.conv1.weight.grad is None
    assert model.conv3.weight.grad is None
    loss_fn.remove_hooks()


def test_v3_activation_hinge_grad_flows_to_input_conv() -> None:
    model = _toy_model()
    with torch.no_grad():
        model.conv1.bias[0] = 50.0  # make channel 0 dominate all input activations
    loss_fn = DualHingeQuantReadyLossV3(model, lambda_w=0.0, lambda_a=2.0, tau_w=2.6, tau_a=2.8)
    x = torch.randn(2, 3, 16, 16)
    _ = model(x)
    assert len(loss_fn._act_losses) == 1  # only conv2 is a non-first/non-last target
    total, logs = loss_fn(torch.device("cpu"))
    assert total.item() > 0.0
    assert logs["loss_qr_a"] == total.item()
    assert logs["loss_qr_w"] == 0.0
    assert logs["qready_max_act_ratio"] > 2.8
    total.backward()
    assert model.conv1.weight.grad is not None
    assert model.conv1.weight.grad[0].abs().sum().item() > 0.0
    assert model.conv1.bias.grad is not None
    assert model.conv1.bias.grad[0].abs().item() > 0.0
    loss_fn.remove_hooks()
    _ = model(x)
    assert len(loss_fn._act_losses) == 0
    assert len(loss_fn._hooks) == 0


def test_v3_layer_aggregation_is_not_diluted() -> None:
    # Adding a second violating target conv must raise the sum+max aggregate by
    # more than a plain equal mean over all target layers would.
    class TwoConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
            self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
            self.conv3 = nn.Conv2d(16, 16, 3, padding=1)
            self.conv4 = nn.Conv2d(16, 1, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            return self.conv4(x)

    torch.manual_seed(1)
    m = TwoConvNet()
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d):
            nn.init.uniform_(mod.weight, -0.1, 0.1)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    with torch.no_grad():
        m.conv2.weight[0, 0, 0, 0] = 5.0
    loss_one, _ = DualHingeQuantReadyLossV3(m, lambda_w=1.0, lambda_a=0.0, tau_w=2.6)(torch.device("cpu"))
    with torch.no_grad():
        m.conv3.weight[0, 0, 0, 0] = 5.0
    loss_two, logs_two = DualHingeQuantReadyLossV3(m, lambda_w=1.0, lambda_a=0.0, tau_w=2.6)(torch.device("cpu"))
    assert loss_one.item() > 0.0
    assert loss_two.item() > loss_one.item()
    assert logs_two["qready_w_viol_layers"] == 2.0


def test_fp32_anchor_zero_on_identical_and_positive_on_change() -> None:
    torch.manual_seed(0)
    cur = (torch.rand(2, 1, 32, 32) * 5.0).requires_grad_(True)
    ref = cur.detach().clone()
    anchor = FP32MeasureAnchorLoss(lambda_anchor=0.5)
    same = anchor(cur, ref)
    assert same.item() < 1e-10

    changed = ref.clone()
    changed[0, 0, 0, 0] += 2.0
    diff = anchor(cur, changed)
    assert diff.item() > 0.0
    diff.backward()
    assert cur.grad is not None
    assert cur.grad.abs().sum().item() > 0.0

    zero_anchor = FP32MeasureAnchorLoss(lambda_anchor=0.0)
    z = zero_anchor(cur, changed)
    assert z.item() == 0.0


def test_fp32_anchor_pool_16_preserves_mass_and_shape() -> None:
    torch.manual_seed(0)
    y = torch.rand(2, 1, 64, 64) * 3.0
    pooled = FP32MeasureAnchorLoss._pool_16(y)
    assert pooled.shape == (2, 1, 16, 16)
    assert torch.allclose(pooled.sum(), y.sum(), atol=1e-4, rtol=1e-5)

    y_odd = torch.rand(1, 1, 50, 50) * 3.0
    pooled_odd = FP32MeasureAnchorLoss._pool_16(y_odd)
    assert pooled_odd.shape == (1, 1, 16, 16)
    assert torch.allclose(pooled_odd.sum(), y_odd.sum(), atol=20.0, rtol=0.05)


def test_kure_matches_kurtosis_formula_and_has_grad() -> None:
    model = _toy_model(3)
    loss_fn = KURELoss(model, lambda_kure=1.0, target_kurt=1.8)
    w = model.conv2.weight.detach().float().reshape(model.conv2.weight.shape[0], -1)
    centered = w - w.mean(dim=1, keepdim=True)
    var = centered.pow(2).mean(dim=1).clamp(min=1e-6)
    kurt = (centered.pow(4).mean(dim=1) / var.pow(2)).clamp(max=100.0)
    expected = (kurt - 1.8).abs().mean()
    total, logs = loss_fn(torch.device("cpu"))
    assert torch.allclose(total, expected, atol=1e-5)
    assert logs["loss_qready"] == float(total.detach().item())
    total.backward()
    assert model.conv2.weight.grad is not None
    assert model.conv2.weight.grad.abs().sum().item() > 0.0
    assert model.conv1.weight.grad is None
    loss_fn.clear_state()
    loss_fn.remove_hooks()
