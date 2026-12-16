"""Spatial geometric, background suppression, and scale alignment prior losses.

Provides:
1. curvature_power_loss: Curvature-preserving square-root power loss for high-density crowds.
2. topk_hard_background_loss: Top-K hard negative background mining loss.
3. physical_scale_alignment_loss: Cross-entropy alignment between predicted scale routing and local crowd density.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def curvature_power_loss(
    y: torch.Tensor,
    target: torch.Tensor,
    eps: float = 0.01,
    threshold: float = 0.0,
    kernel_size: int = 5,
    mode: str = "none",
    smooth_scale: float = 0.02,
    stride: int = 4,
) -> torch.Tensor:
    """Curvature-preserving square-root power loss for high-density crowds (RMR-v11/v12).

    Applies Anscombe variance-stabilizing transform sqrt(y + eps) - sqrt(t + eps)
    in native counting units (people/cell), preventing variance explosion in dense clusters.
    """
    if target.ndim == 2:
        target = target.unsqueeze(0).unsqueeze(0)
    elif target.ndim == 3:
        target = target.unsqueeze(1)
    if y.ndim == 2:
        y = y.unsqueeze(0).unsqueeze(0)
    elif y.ndim == 3:
        y = y.unsqueeze(1)

    work_dtype = y.dtype if y.dtype in (torch.float32, torch.float64) else torch.float32
    y_f = torch.where(y >= 0.0, y, torch.zeros_like(y)).to(dtype=work_dtype)
    t_f = torch.where(target >= 0.0, target, torch.zeros_like(target)).to(dtype=work_dtype)
    if y_f.numel() == 0 or t_f.numel() == 0:
        return (y_f.sum() + t_f.sum()) * 0.0

    diff = torch.sqrt(y_f + float(eps)) - torch.sqrt(t_f + float(eps))
    diff_sq = diff.square()

    if mode == "none" or float(threshold) <= 0.0:
        return torch.mean(diff_sq)

    area_scale = (float(stride) / 4.0) ** 2
    eff_threshold = float(threshold) * area_scale
    eff_smooth_scale = float(smooth_scale) * area_scale
    eff_kernel = int(round(kernel_size * (4.0 / float(stride))))
    if eff_kernel % 2 == 0:
        eff_kernel += 1
    pad = eff_kernel // 2
    local_density = F.avg_pool2d(
        t_f, kernel_size=eff_kernel, stride=1, padding=pad, count_include_pad=False
    )

    if mode == "hard":
        gate = (local_density >= eff_threshold).float()
    elif mode == "soft":
        gate = torch.sigmoid((local_density - eff_threshold) / eff_smooth_scale)
    else:
        raise ValueError(f"Unknown curvature gate mode: '{mode}'. Expected 'none', 'hard', or 'soft'.")

    gate_sum_sample = gate.sum(dim=(-2, -1), keepdim=True)
    has_gate = (gate_sum_sample > 0).float()
    sample_loss = (gate * diff_sq).sum(dim=(-2, -1), keepdim=True) / gate_sum_sample.clamp_min(1.0)
    total_valid = has_gate.sum().clamp_min(1.0)
    return (sample_loss * has_gate).sum() / total_valid


def topk_hard_background_loss(
    y: torch.Tensor,
    target: torch.Tensor,
    ratio: float = 0.05,
    bg_threshold: float = 1e-5,
    stride: int = 4,
) -> torch.Tensor:
    """Top-K Hard Negative Background Mining Loss (RMR-v11).

    Penalizes the top-K highest predicted false alarms on true background cells (target <= bg_threshold).
    """
    if target.ndim == 3:
        target = target.unsqueeze(1)
    elif target.ndim == 2:
        target = target.unsqueeze(0).unsqueeze(0)
    if y.ndim == 3:
        y = y.unsqueeze(1)
    elif y.ndim == 2:
        y = y.unsqueeze(0).unsqueeze(0)

    y_f = y.float()
    t_f = target.float()
    if y_f.numel() == 0 or t_f.numel() == 0:
        return (y_f.sum() + t_f.sum()) * 0.0

    b_size = y_f.shape[0]
    sample_losses = []
    for b in range(b_size):
        y_b = y_f[b : b + 1]
        t_b = t_f[b : b + 1]
        bg_mask = (t_b <= float(bg_threshold))
        if not bg_mask.any():
            sample_losses.append((y_b.sum() + t_b.sum()) * 0.0)
            continue

        bg_preds = torch.clamp_min(y_b[bg_mask], 0.0)
        num_bg = bg_preds.numel()
        k = min(num_bg, max(1, int(float(ratio) * num_bg)))
        if k == 0:
            sample_losses.append((y_b.sum() + t_b.sum()) * 0.0)
            continue
        topk_vals, _ = torch.topk(bg_preds, k=k, largest=True, sorted=False)
        sample_losses.append(torch.mean(topk_vals.square()))

    return torch.stack(sample_losses).mean()


def physical_scale_alignment_loss(
    scale_weights: torch.Tensor,
    target_y: torch.Tensor,
    tau_dense: float = 0.12,
    tau_sparse: float = 0.03,
    kernel_size: int = 5,
    eps: float = 1e-6,
    mask_background: bool = True,
    stride: int = 4,
) -> torch.Tensor:
    """Physical Scale Alignment Loss (RMR-v13 / RMR-v14).

    Guides spatial scale routing weights pi(x, y) to match the physical perspective rule:
    High local crowd density -> smaller box scales; low density -> larger box scales.
    """
    if scale_weights.ndim == 3:
        scale_weights = scale_weights.unsqueeze(0)
    if target_y.ndim == 2:
        target_y = target_y.unsqueeze(0).unsqueeze(0)
    elif target_y.ndim == 3:
        target_y = target_y.unsqueeze(1)
    b, k, h, w = scale_weights.shape
    if k < 2 or scale_weights.numel() == 0 or target_y.numel() == 0:
        return (scale_weights.float().sum() + target_y.float().sum()) * 0.0

    work_dtype = scale_weights.dtype if scale_weights.dtype in (torch.float32, torch.float64) else torch.float32
    t_f = target_y.to(dtype=work_dtype).clamp_min(0.0)
    if scale_weights.shape[-2:] != t_f.shape[-2:]:
        scale_weights = F.interpolate(
            scale_weights, size=t_f.shape[-2:], mode="bilinear", align_corners=False
        )

    area_scale = (float(stride) / 4.0) ** 2
    eff_tau_dense = float(tau_dense) * area_scale
    eff_tau_sparse = float(tau_sparse) * area_scale
    eff_kernel = int(round(kernel_size * (4.0 / float(stride))))
    if eff_kernel % 2 == 0:
        eff_kernel += 1
    pad = eff_kernel // 2
    local_density = F.avg_pool2d(
        t_f, kernel_size=eff_kernel, stride=1, padding=pad, count_include_pad=False
    )

    delta_tau = max(float(eff_tau_dense) - float(eff_tau_sparse), 1e-6)
    s = torch.clamp((local_density - float(eff_tau_sparse)) / delta_tau, 0.0, 1.0)

    u = s * float(k - 1)
    target_pi_list = []
    for scale_idx in range(k):
        center = float(k - 1 - scale_idx)
        weight_k = torch.clamp(1.0 - torch.abs(u - center), min=0.0)
        target_pi_list.append(weight_k)
    target_pi = torch.cat(target_pi_list, dim=1).to(dtype=work_dtype)

    pred_pi = scale_weights.to(dtype=work_dtype).clamp(min=float(eps), max=1.0)
    target_log_target = torch.where(
        target_pi > 1e-6,
        target_pi * torch.log(target_pi.clamp_min(1e-6)),
        torch.zeros_like(target_pi),
    )
    target_log_pred = torch.where(
        target_pi > 1e-6,
        target_pi * torch.log(pred_pi.clamp_min(max(float(eps), 1e-7))),
        torch.zeros_like(target_pi),
    )
    kl_per_pixel = (target_log_target - target_log_pred).sum(dim=1)

    if mask_background:
        fg_mask = (local_density >= float(eff_tau_sparse)).float().squeeze(1)
        fg_sum_sample = fg_mask.sum(dim=(-2, -1), keepdim=True)
        has_fg = (fg_sum_sample > 0).float()
        sample_loss = (kl_per_pixel * fg_mask).sum(dim=(-2, -1), keepdim=True) / fg_sum_sample.clamp_min(1.0)
        return (sample_loss * has_fg).sum() / has_fg.sum().clamp_min(1.0)

    return kl_per_pixel.mean()


def foreground_gating_bce_loss(
    fg_logit: torch.Tensor,
    target_float: torch.Tensor,
) -> torch.Tensor:
    """Foreground gating binary cross entropy loss against dilated GT binary mask."""
    t_bin = (target_float > 0.0).float()
    if t_bin.ndim == 3:
        t_bin = t_bin.unsqueeze(1)
    t_dilated = F.max_pool2d(t_bin, kernel_size=3, stride=1, padding=1)
    fg_pred = fg_logit.float()
    if fg_pred.shape[-2:] != t_dilated.shape[-2:]:
        fg_pred = F.interpolate(fg_pred, size=t_dilated.shape[-2:], mode="bilinear", align_corners=False)
    return F.binary_cross_entropy_with_logits(fg_pred, t_dilated)


def strauss_repulsion_loss(
    y: torch.Tensor,
    radius: int = 1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Strauss Spatial Point Process hard-core repulsion regularizer.

    Penalizes mass overlap within the hard-core radius d_min, enforcing spatial
    dispersion consistent with physical human cranial volume exclusion:
        E_Strauss = sum_u y(u) * (K_hollow * y)(u) / (||y||_1 + eps)
    where K_hollow has 0 at the center and 1 within the exclusion radius.
    """
    if y.ndim == 2:
        y = y.unsqueeze(0).unsqueeze(0)
    elif y.ndim == 3:
        y = y.unsqueeze(1)

    work_dtype = y.dtype if y.dtype in (torch.float32, torch.float64) else torch.float32
    y_f = torch.where(y >= 0.0, y, torch.zeros_like(y)).to(dtype=work_dtype)
    if y_f.numel() == 0:
        return y_f.sum() * 0.0
    total_mass = y_f.sum(dim=(-2, -1), keepdim=True)
    if total_mass.max() < float(eps):
        return y_f.sum() * 0.0

    k_size = 2 * int(radius) + 1
    kernel = torch.ones((1, 1, k_size, k_size), device=y.device, dtype=work_dtype)
    kernel[0, 0, radius, radius] = 0.0  # Hollow center: do not penalize self-interaction

    neighbor_mass = F.conv2d(y_f, kernel, padding=radius)
    overlap_energy = (y_f * neighbor_mass).sum(dim=(-2, -1), keepdim=True)
    normalized_loss = overlap_energy / total_mass.clamp_min(float(eps))
    return normalized_loss.mean()


def radon_nikodym_transport_energy_loss(
    y0: torch.Tensor,
    s_field: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Radon-Nikodym Transport Information Energy Loss.

    Measures the transport work required by the continuous Radon-Nikodym
    derivative S(u) to reconcile the fine carrier measure y0 with regional
    box evidence:
        L_transport = (1 / (int y0 + eps)) * int y0(u) * (S(u) - 1)^2 du

    Properties:
    1. Perfect consistency: S(u) == 1 everywhere -> L_transport == 0.
    2. Background protection: y0(u) == 0 -> zero gradient, no spurious updates.
    3. Self-regulating scale/density alignment without heuristic auxiliary crutches.
    4. Bounded quadratic metric: under trust-damping, (S(u) - 1)^2 <= alpha^2,
       guaranteeing numerical stability under mixed-precision FP16/AMP.
    """
    if y0.ndim == 2:
        y0 = y0.unsqueeze(0).unsqueeze(0)
    elif y0.ndim == 3:
        y0 = y0.unsqueeze(1)
    if s_field.ndim == 2:
        s_field = s_field.unsqueeze(0).unsqueeze(0)
    elif s_field.ndim == 3:
        s_field = s_field.unsqueeze(1)

    work_dtype = y0.dtype if y0.dtype in (torch.float32, torch.float64) else torch.float32
    y0_f = torch.where(y0 >= 0.0, y0, torch.zeros_like(y0)).to(dtype=work_dtype)
    s_f = s_field.to(dtype=work_dtype)
    if y0_f.numel() == 0 or s_f.numel() == 0:
        return (y0_f.sum() + s_f.sum()) * 0.0

    if s_f.shape[-2:] != y0_f.shape[-2:]:
        s_f = F.interpolate(s_f, size=y0_f.shape[-2:], mode="bilinear", align_corners=False)

    diff_sq = (s_f - 1.0).square()
    weighted_work = (y0_f * diff_sq).sum(dim=(-2, -1), keepdim=True)
    total_mass = y0_f.sum(dim=(-2, -1), keepdim=True)
    has_mass = (total_mass > float(eps)).float()
    norm_denom = total_mass.clamp_min(float(eps)).detach()
    sample_loss = (weighted_work / norm_denom) * has_mass
    return sample_loss.mean()


def support_gate_bce_loss(
    support_logit: torch.Tensor,
    target_float: torch.Tensor,
    kernel_size: int = 5,
    pos_weight: float = 2.0,
) -> torch.Tensor:
    """Explicit recall-safe BCE supervision on DSIMR Stride-4 support logit z_s.

    Prevents gradient starvation when intensity y_cell -> 0 on background cells by
    supervising z_s directly against a dilated binary point-support mask.
    """
    if target_float.ndim == 2:
        target_float = target_float.unsqueeze(0).unsqueeze(0)
    elif target_float.ndim == 3:
        target_float = target_float.unsqueeze(1)
    if support_logit.ndim == 2:
        support_logit = support_logit.unsqueeze(0).unsqueeze(0)
    elif support_logit.ndim == 3:
        support_logit = support_logit.unsqueeze(1)

    logit_f = support_logit.float()
    if logit_f.numel() == 0 or target_float.numel() == 0:
        return (logit_f.sum() + target_float.float().sum()) * 0.0

    t_bin = (target_float.float() > 0.0).float()
    ht, wt = t_bin.shape[-2:]
    hs, ws = logit_f.shape[-2:]
    if ht == 2 * hs and wt == 2 * ws:
        t_s = F.max_pool2d(t_bin, kernel_size=2, stride=2)
    elif (ht, wt) != (hs, ws):
        t_s = F.adaptive_max_pool2d(t_bin, output_size=(hs, ws))
    else:
        t_s = t_bin

    k = int(kernel_size)
    t_support = F.max_pool2d(t_s, kernel_size=k, stride=1, padding=k // 2) if k > 1 else t_s
    pw = torch.tensor(float(pos_weight), device=logit_f.device, dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(logit_f, t_support.detach(), pos_weight=pw)


def positive_intensity_anchoring_loss(
    intensity_cell: torch.Tensor,
    target_float: torch.Tensor,
    min_gt: float = 1e-3,
) -> torch.Tensor:
    """Supervise DSIMR Stride-4 intensity branch phi(z_lambda) strictly on positive cells (GT > 0).

    Prevents coupled gradient starvation when support gate sigma(z_s) -> 0 on dense regions,
    without touching empty background cells (preserving S0 specificity and Step-0 calibration).
    """
    if target_float.ndim == 2:
        target_float = target_float.unsqueeze(0).unsqueeze(0)
    elif target_float.ndim == 3:
        target_float = target_float.unsqueeze(1)
    if intensity_cell.ndim == 2:
        intensity_cell = intensity_cell.unsqueeze(0).unsqueeze(0)
    elif intensity_cell.ndim == 3:
        intensity_cell = intensity_cell.unsqueeze(1)

    y_cell = intensity_cell.float()
    if y_cell.numel() == 0 or target_float.numel() == 0:
        return (y_cell.sum() + target_float.float().sum()) * 0.0

    t = target_float.float()
    ht, wt = t.shape[-2:]
    hs, ws = y_cell.shape[-2:]
    if ht == 2 * hs and wt == 2 * ws:
        gt_cell = F.avg_pool2d(t, kernel_size=2, stride=2) * 4.0
    elif (ht, wt) != (hs, ws):
        scale = float(ht * wt) / float(max(1, hs * ws))
        gt_cell = F.adaptive_avg_pool2d(t, output_size=(hs, ws)) * scale
    else:
        gt_cell = t

    pos_mask = gt_cell > float(min_gt)
    if not bool(pos_mask.any()):
        return y_cell.sum() * 0.0
    pred_cell = 4.0 * y_cell
    return F.smooth_l1_loss(pred_cell[pos_mask], gt_cell[pos_mask].detach(), beta=0.5)

