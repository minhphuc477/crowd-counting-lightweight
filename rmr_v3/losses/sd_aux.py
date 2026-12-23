from __future__ import annotations

import torch
import torch.nn.functional as F


def build_support_targets_from_points(
    points: list[torch.Tensor] | None,
    target_y: torch.Tensor,
    h4: int,
    w4: int,
    stride: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact deterministic stride-4 and stride-16 support & count targets.

    Returns:
        m4: (B, 1, H/4, W/4) 3x3 max-pool dilated binary support mask
        m16: (B, 1, H/16, W/16) binary support mask
        c16: (B, 1, H/16, W/16) exact summed GT counts per stride-16 cell
    """
    bsz = target_y.shape[0]
    device = target_y.device

    if points is not None and len(points) == bsz:
        c4_cpu = torch.zeros((bsz, 1, h4, w4), dtype=torch.float32)
        for b, pts in enumerate(points):
            if pts is None or pts.numel() == 0:
                continue
            pts_cpu = pts.detach().to(device="cpu", dtype=torch.float32)
            gx = torch.floor(pts_cpu[:, 0] / float(stride)).long().clamp(0, w4 - 1)
            gy = torch.floor(pts_cpu[:, 1] / float(stride)).long().clamp(0, h4 - 1)
            flat_idx = gy * w4 + gx
            counts = torch.bincount(flat_idx, minlength=h4 * w4).float()
            c4_cpu[b, 0] = counts.view(h4, w4)
        c4 = c4_cpu.to(device=device)
    else:
        c4 = F.adaptive_avg_pool2d(target_y.float(), (h4, w4)) * (
            float(target_y.shape[-2] * target_y.shape[-1]) / float(h4 * w4)
        )

    m4 = F.max_pool2d((c4 > 0.0).float(), kernel_size=3, stride=1, padding=1)
    # Exact 4x4 sum pooling to stride-16 (pad right/bottom if h4/w4 not divisible by 4)
    pad_h = (4 - h4 % 4) % 4
    pad_w = (4 - w4 % 4) % 4
    c4_pad = F.pad(c4, (0, pad_w, 0, pad_h), value=0.0) if (pad_h > 0 or pad_w > 0) else c4
    c16 = F.avg_pool2d(c4_pad, kernel_size=4, stride=4) * 16.0
    m16 = (c16 > 0.0).float()
    return m4, m16, c16


def recall_biased_focal_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: float = 2.0,
    gamma: float = 1.5,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """AMP-safe float32 recall-biased focal BCE loss."""
    logits_f = logits.float()
    target_f = target.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, target_f, reduction="none")
    pt = torch.exp(-bce)
    w = torch.where(target_f > 0.5, float(pos_weight), 1.0)
    loss_map = w * ((1.0 - pt) ** float(gamma)) * bce
    if valid_mask is not None:
        mask_f = valid_mask.float()
        return (loss_map * mask_f).sum() / mask_f.sum().clamp_min(1.0)
    return loss_map.mean()


def anscombe_cell_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """AMP-safe float32 Anscombe L1 loss on stride-16 cell counts."""
    p_f = pred.float().clamp_min(0.0)
    t_f = target.float().clamp_min(0.0)
    diff = torch.abs(2.0 * torch.sqrt(p_f + 0.375) - 2.0 * torch.sqrt(t_f + 0.375))
    if valid_mask is not None:
        mask_f = valid_mask.float()
        return (diff * mask_f).sum() / mask_f.sum().clamp_min(1.0)
    return diff.mean()


def compute_sd_count_aux_loss(
    z_s: torch.Tensor | None,
    z_s16: torch.Tensor | None,
    d_16: torch.Tensor | None,
    target_y: torch.Tensor,
    points: list[torch.Tensor] | None = None,
    pos_weight: float = 2.0,
    focal_gamma: float = 1.5,
) -> dict[str, torch.Tensor]:
    """Compute SD-Count explicit support (HSI + ToCA) and stride-16 Anscombe losses."""
    ref = z_s if z_s is not None else (z_s16 if z_s16 is not None else target_y)
    zero = torch.zeros((), device=ref.device, dtype=torch.float32)

    if z_s is None and (z_s16 is None or d_16 is None):
        return {"sd_sup": zero, "sd_aux": zero}

    h4, w4 = (z_s.shape[-2], z_s.shape[-1]) if z_s is not None else ((target_y.shape[-2] + 1) // 2, (target_y.shape[-1] + 1) // 2)
    m4, m16, c16 = build_support_targets_from_points(points, target_y, h4, w4, stride=4)

    sd_sup = zero
    if z_s is not None:
        sd_sup = sd_sup + recall_biased_focal_bce(z_s, m4, pos_weight=pos_weight, gamma=focal_gamma)
    if z_s16 is not None:
        if m16.shape[-2:] != z_s16.shape[-2:]:
            m16_use = F.interpolate(m16, size=z_s16.shape[-2:], mode="nearest")
        else:
            m16_use = m16
        sd_sup = sd_sup + 0.5 * recall_biased_focal_bce(z_s16, m16_use, pos_weight=pos_weight, gamma=focal_gamma)

    sd_aux = zero
    if d_16 is not None:
        if c16.shape[-2:] != d_16.shape[-2:]:
            c16_use = F.interpolate(c16, size=d_16.shape[-2:], mode="nearest")
        else:
            c16_use = c16
        sd_aux = anscombe_cell_loss(d_16, c16_use)

    return {"sd_sup": sd_sup, "sd_aux": sd_aux}
