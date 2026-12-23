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
    """Build exact deterministic stride-4 and stride-16 count & support targets.

    Returns:
        c4: (B, 1, H/4, W/4) exact summed GT counts per stride-4 cell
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

    pad_h = (4 - h4 % 4) % 4
    pad_w = (4 - w4 % 4) % 4
    c4_pad = F.pad(c4, (0, pad_w, 0, pad_h), value=0.0) if (pad_h > 0 or pad_w > 0) else c4
    c16 = F.avg_pool2d(c4_pad, kernel_size=4, stride=4) * 16.0
    m16 = (c16 > 0.0).float()
    return c4, m16, c16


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
    pt = torch.exp(-bce.clamp(max=20.0))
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
    ignore_halo_kernel: int = 5,
    use_sup4: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute SD-Count-Clean explicit support (Ternary Ignore-Halo z_s + ToCA z_s16) and Anscombe loss."""
    ref = z_s if z_s is not None else (z_s16 if z_s16 is not None else target_y)
    zero = torch.zeros((), device=ref.device, dtype=torch.float32)

    if (not use_sup4 or z_s is None) and z_s16 is None and d_16 is None:
        return {"sd_sup4": zero, "sd_sup16": zero, "sd_aux": zero}

    h4, w4 = (
        (z_s.shape[-2], z_s.shape[-1])
        if z_s is not None
        else ((target_y.shape[-2] + 1) // 2, (target_y.shape[-1] + 1) // 2)
    )
    c4, m16, c16 = build_support_targets_from_points(points, target_y, h4, w4, stride=4)

    sd_sup4 = zero
    if use_sup4 and z_s is not None:
        pos_s4 = (c4 > 0.0).float()
        k = int(ignore_halo_kernel)
        halo = F.max_pool2d(pos_s4, kernel_size=k, stride=1, padding=k // 2) if k > 1 else pos_s4
        sup4_mask = (pos_s4 + (1.0 - halo)).clamp(max=1.0)
        sd_sup4 = recall_biased_focal_bce(
            z_s, pos_s4, pos_weight=pos_weight, gamma=focal_gamma, valid_mask=sup4_mask
        )

    sd_sup16 = zero
    if z_s16 is not None:
        m16_use = F.interpolate(m16, size=z_s16.shape[-2:], mode="nearest") if m16.shape[-2:] != z_s16.shape[-2:] else m16
        sd_sup16 = recall_biased_focal_bce(z_s16, m16_use, pos_weight=pos_weight, gamma=focal_gamma)

    sd_aux = zero
    if d_16 is not None:
        c16_use = F.interpolate(c16, size=d_16.shape[-2:], mode="nearest") if c16.shape[-2:] != d_16.shape[-2:] else c16
        sd_aux = anscombe_cell_loss(d_16, c16_use)

    return {"sd_sup4": sd_sup4, "sd_sup16": sd_sup16, "sd_aux": sd_aux}
