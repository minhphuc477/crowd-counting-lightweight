from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

DOWN_SCALE_SPECS = {
    0.5: (256, 32),   # (target_img_size, grid_size -> 16x16 orig px/cell)
    0.75: (384, 32),
}
UP_SCALE_SPECS = {
    1.5: (320, 480, 20),  # (sub_window_size, target_img_size, grid_size)
    2.0: (256, 512, 16),
}


def default_extract_dmap(model_out: Union[torch.Tensor, Dict, Tuple, List]) -> torch.Tensor:
    if isinstance(model_out, torch.Tensor):
        return model_out
    if isinstance(model_out, dict):
        for key in ("y", "density_map", "pred_density", "density", "y_hat", "out"):
            if key in model_out and isinstance(model_out[key], torch.Tensor):
                return model_out[key]
        raise KeyError(f"No density map key found in output dict: {list(model_out.keys())}")
    if isinstance(model_out, (tuple, list)):
        return model_out[0]
    raise TypeError(f"Unsupported model output type: {type(model_out)}")


@contextmanager
def preserve_bn_running_stats(model: nn.Module, enabled: bool = True):
    """Freeze BN running stats during aux-scale forward without in-place buffer mutation."""
    if not enabled:
        yield
        return
    saved = []
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            saved.append((m, m.training))
            m.eval()
    try:
        yield
    finally:
        for m, was_training in saved:
            m.train(was_training)


def exact_sum_pool_to_grid(dmap: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
    b, c, h, w = dmap.shape
    assert h % grid_h == 0 and w % grid_w == 0, f"dmap {(h, w)} not divisible by grid {(grid_h, grid_w)}"
    return dmap.reshape(b, c, grid_h, h // grid_h, grid_w, w // grid_w).sum(dim=(3, 5))


def anscombe_l1(pred: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    diff = torch.abs(
        2.0 * torch.sqrt(pred.float().clamp(min=0.0) + 0.375)
        - 2.0 * torch.sqrt(target.float().clamp(min=0.0) + 0.375)
    )
    return diff if reduction == "none" else diff.mean()


def count_points_in_box(
    points_list: Sequence[torch.Tensor],
    box_yx: Optional[Tuple[int, int, int, int]],
    device: torch.device,
    point_order: str = "xy",
) -> torch.Tensor:
    counts = []
    for pts in points_list:
        if pts is None or pts.numel() == 0:
            counts.append(0.0)
            continue
        if box_yx is None:
            counts.append(float(pts.shape[0]))
            continue
        y0, x0, hb, wb = box_yx
        pts_f = pts.detach().to(device="cpu", dtype=torch.float32)
        px, py = (pts_f[:, 0], pts_f[:, 1]) if point_order == "xy" else (pts_f[:, 1], pts_f[:, 0])
        inside = (px >= float(x0)) & (px < float(x0 + wb)) & (py >= float(y0)) & (py < float(y0 + hb))
        counts.append(float(inside.sum().item()))
    return torch.tensor(counts, dtype=torch.float32, device=device)


def sample_aligned_subwindow(
    img_h: int, img_w: int, win_h: int, win_w: int, align_step: int = 16
) -> Tuple[int, int, int, int]:
    max_y = (img_h - win_h) // align_step
    max_x = (img_w - win_w) // align_step
    assert max_y >= 0 and max_x >= 0, f"Image {(img_h, img_w)} smaller than window {(win_h, win_w)}"
    iy = int(torch.randint(0, max_y + 1, (1,)).item())
    ix = int(torch.randint(0, max_x + 1, (1,)).item())
    return iy * align_step, ix * align_step, win_h, win_w


class SLICEScaleInvarianceLoss(nn.Module):
    """SLICE (NeurIPS 2026) symmetric scalar count consistency across scales."""

    def __init__(
        self,
        lambda_si: float = 0.5,
        down_scales: Sequence[float] = (0.5, 0.75),
        up_scales: Sequence[float] = (1.5, 2.0),
        use_anscombe: bool = True,
        warmup_epochs: int = 15,
        rampup_epochs: int = 30,
        freeze_bn_stats_on_aux: bool = True,
        extract_dmap_fn: Callable = default_extract_dmap,
    ):
        super().__init__()
        self.lambda_si = float(lambda_si)
        self.down_scales = tuple(down_scales)
        self.up_scales = tuple(up_scales)
        self.use_anscombe = bool(use_anscombe)
        self.warmup_epochs = int(warmup_epochs)
        self.rampup_epochs = int(rampup_epochs)
        self.freeze_bn_stats_on_aux = bool(freeze_bn_stats_on_aux)
        self.extract_dmap_fn = extract_dmap_fn
        self._step = 0

    def _schedule_weight(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            return 0.0
        if self.rampup_epochs <= 0:
            return self.lambda_si
        return self.lambda_si * min(1.0, float(epoch - self.warmup_epochs + 1) / float(self.rampup_epochs))

    def forward(
        self, model: nn.Module, images: torch.Tensor, dmap_1x: torch.Tensor,
        points_list: Sequence[torch.Tensor], epoch: int, amp_enabled: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        del points_list
        w = self._schedule_weight(epoch)
        device = dmap_1x.device
        if w <= 0.0:
            return torch.zeros((), dtype=torch.float32, device=device), {"loss_slice_si": 0.0}

        h, w_img = images.shape[-2:]
        assert h == 512 and w_img == 512, f"Expected 512x512 crops, got {(h, w_img)}"
        do_down = (self._step % 2 == 0)
        self._step += 1

        if do_down:
            s = self.down_scales[(self._step // 2) % len(self.down_scales)]
            tgt_sz, _ = DOWN_SCALE_SPECS[s]
            img_aux = F.interpolate(images, size=(tgt_sz, tgt_sz), mode="bilinear", align_corners=False)
            dmap_ref = dmap_1x
        else:
            s = self.up_scales[(self._step // 2) % len(self.up_scales)]
            win_sz, tgt_sz, _ = UP_SCALE_SPECS[s]
            y0, x0, wh, ww = sample_aligned_subwindow(h, w_img, win_sz, win_sz, align_step=16)
            img_aux = F.interpolate(
                images[:, :, y0 : y0 + wh, x0 : x0 + ww], size=(tgt_sz, tgt_sz),
                mode="bilinear", align_corners=False,
            )
            dmap_ref = dmap_1x[:, :, y0 // 2 : (y0 + wh) // 2, x0 // 2 : (x0 + ww) // 2]

        with preserve_bn_running_stats(model, enabled=self.freeze_bn_stats_on_aux):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                dmap_aux = self.extract_dmap_fn(model(img_aux))

        with torch.amp.autocast(device_type=device.type, enabled=False):
            c_ref = dmap_ref.float().sum(dim=(1, 2, 3))
            c_aux = dmap_aux.float().sum(dim=(1, 2, 3))
            loss_si = anscombe_l1(c_aux, c_ref) if self.use_anscombe else (
                F.l1_loss(c_aux, c_ref) / c_ref.detach().mean().clamp(min=1.0)
            )
            return w * loss_si, {"loss_slice_si": float(loss_si.detach().item())}


class ASPFScaleEquivarianceLoss(nn.Module):
    """Asymmetric Spatial Passband Flattening (GT-anchored Winner-Take-Teacher on 16x16px grid)."""

    def __init__(
        self,
        lambda_spatial: float = 0.50,
        lambda_count_cons: float = 0.25,
        lambda_aux_gt: float = 0.25,
        down_scales: Sequence[float] = (0.5, 0.75),
        up_scales: Sequence[float] = (1.5, 2.0),
        warmup_epochs: int = 15,
        rampup_epochs: int = 30,
        point_order: str = "xy",
        freeze_bn_stats_on_aux: bool = True,
        extract_dmap_fn: Callable = default_extract_dmap,
    ):
        super().__init__()
        self.lambda_spatial = float(lambda_spatial)
        self.lambda_count_cons = float(lambda_count_cons)
        self.lambda_aux_gt = float(lambda_aux_gt)
        self.down_scales = tuple(down_scales)
        self.up_scales = tuple(up_scales)
        self.warmup_epochs = int(warmup_epochs)
        self.rampup_epochs = int(rampup_epochs)
        self.point_order = point_order
        self.freeze_bn_stats_on_aux = bool(freeze_bn_stats_on_aux)
        self.extract_dmap_fn = extract_dmap_fn
        self._step = 0

    def _ramp_factor(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            return 0.0
        if self.rampup_epochs <= 0:
            return 1.0
        return min(1.0, float(epoch - self.warmup_epochs + 1) / float(self.rampup_epochs))

    def forward(
        self, model: nn.Module, images: torch.Tensor, dmap_1x: torch.Tensor,
        points_list: Sequence[torch.Tensor], epoch: int, amp_enabled: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ramp = self._ramp_factor(epoch)
        device = dmap_1x.device
        if ramp <= 0.0:
            return torch.zeros((), dtype=torch.float32, device=device), {"loss_aspf_total": 0.0}

        h, w_img = images.shape[-2:]
        assert h == 512 and w_img == 512, f"Expected 512x512 crops, got {(h, w_img)}"
        do_down = (self._step % 2 == 0)
        self._step += 1

        if do_down:
            s = self.down_scales[(self._step // 2) % len(self.down_scales)]
            tgt_sz, grid_sz = DOWN_SCALE_SPECS[s]
            img_aux = F.interpolate(images, size=(tgt_sz, tgt_sz), mode="bilinear", align_corners=False)
            dmap_ref = dmap_1x
            box_yx = None
        else:
            s = self.up_scales[(self._step // 2) % len(self.up_scales)]
            win_sz, tgt_sz, grid_sz = UP_SCALE_SPECS[s]
            y0, x0, wh, ww = sample_aligned_subwindow(h, w_img, win_sz, win_sz, align_step=16)
            img_aux = F.interpolate(
                images[:, :, y0 : y0 + wh, x0 : x0 + ww], size=(tgt_sz, tgt_sz),
                mode="bilinear", align_corners=False,
            )
            dmap_ref = dmap_1x[:, :, y0 // 2 : (y0 + wh) // 2, x0 // 2 : (x0 + ww) // 2]
            box_yx = (y0, x0, wh, ww)

        with preserve_bn_running_stats(model, enabled=self.freeze_bn_stats_on_aux):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                dmap_aux = self.extract_dmap_fn(model(img_aux))

        with torch.amp.autocast(device_type=device.type, enabled=False):
            m_ref = exact_sum_pool_to_grid(dmap_ref.float(), grid_sz, grid_sz)
            m_aux = exact_sum_pool_to_grid(dmap_aux.float(), grid_sz, grid_sz)
            c_ref = m_ref.sum(dim=(1, 2, 3))
            c_aux = m_aux.sum(dim=(1, 2, 3))
            c_gt = count_points_in_box(points_list, box_yx, device=device, point_order=self.point_order)

            with torch.no_grad():
                ref_wins = (torch.abs(c_ref - c_gt) <= torch.abs(c_aux - c_gt)).float()
                aux_wins = 1.0 - ref_wins

            rw4, aw4 = ref_wins.view(-1, 1, 1, 1), aux_wins.view(-1, 1, 1, 1)
            loss_spatial = (
                rw4 * anscombe_l1(m_aux, m_ref.detach(), reduction="none")
                + aw4 * anscombe_l1(m_ref, m_aux.detach(), reduction="none")
            ).mean()
            loss_cnt = (
                ref_wins * anscombe_l1(c_aux, c_ref.detach(), reduction="none")
                + aux_wins * anscombe_l1(c_ref, c_aux.detach(), reduction="none")
            ).mean()
            loss_aux_gt = anscombe_l1(c_aux, c_gt)
            loss_total = ramp * (
                self.lambda_spatial * loss_spatial
                + self.lambda_count_cons * loss_cnt
                + self.lambda_aux_gt * loss_aux_gt
            )
            return loss_total, {
                "loss_aspf_total": float(loss_total.detach().item()),
                "aspf_aux_win_rate": float(aux_wins.mean().item()),
            }


def build_scale_equivariance_loss(loss_cfg) -> Optional[nn.Module]:
    mode = str(getattr(loss_cfg, "scale_equiv_mode", "none") or "none").lower()
    if mode == "none":
        return None
    if mode == "slice_si":
        return SLICEScaleInvarianceLoss(
            lambda_si=float(getattr(loss_cfg, "lambda_slice_si", 0.50)),
            warmup_epochs=int(getattr(loss_cfg, "scale_equiv_warmup_epochs", 15)),
            rampup_epochs=int(getattr(loss_cfg, "scale_equiv_rampup_epochs", 30)),
        )
    if mode == "aspf":
        return ASPFScaleEquivarianceLoss(
            lambda_spatial=float(getattr(loss_cfg, "lambda_aspf_spatial", 0.50)),
            lambda_count_cons=float(getattr(loss_cfg, "lambda_aspf_cnt_cons", 0.25)),
            lambda_aux_gt=float(getattr(loss_cfg, "lambda_aspf_aux_gt", 0.25)),
            warmup_epochs=int(getattr(loss_cfg, "scale_equiv_warmup_epochs", 15)),
            rampup_epochs=int(getattr(loss_cfg, "scale_equiv_rampup_epochs", 30)),
        )
    raise ValueError(f"Unsupported scale_equiv_mode: {mode!r} (none|slice_si|aspf)")
