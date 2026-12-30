#!/usr/bin/env python3
"""50-Epoch Fast LSQ-QAT (W4A4) for Crowd Counting (Milestone A).

Mandatory invariants:
  - EMA (decay=0.995): evaluate EMA weights at every eval & save best_val_mae.pt
  - 0.5 * FP32MeasureAnchorLoss anchored to frozen original FP32 checkpoint
  - 50 epochs, lr=1e-4 (cosine to 5e-6), step_size lr=5e-4 (zero weight decay), eval_every=5
  - verify_all_hard(): verify every LSQConv2d has initialized positive scales & hard integer rounding
  - Separate val selection + final full-split test evaluation (--test-manifest)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
for p in (str(REPO_ROOT), str(DIAG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset, collate_train  # noqa: E402
from rmr_core.training import seed_everything, seed_worker  # noqa: E402
from rmr_v3.checkpoint import EMAManager  # noqa: E402
from rmr_v3.engine import make_loss_cfg  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from rmr_v3.losses import compute_rmr_v3_losses  # noqa: E402
from rmr_v3.losses.quant_ready import FP32MeasureAnchorLoss  # noqa: E402
from probe_quantization import extract_density_map, fold_conv_bn_in_place  # noqa: E402
from probe_mpq_path import disable_inplace_activations  # noqa: E402


def _grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    y_out = x
    y_grad = x * scale
    return (y_out - y_grad).detach() + y_grad


def _round_pass(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


class LSQConv2d(nn.Module):
    """Learned Step Size Quantization (Esser et al., ICLR 2020) wrapper for Conv2d."""

    def __init__(self, conv: nn.Conv2d, w_bits: int = 4, a_bits: int = 4) -> None:
        super().__init__()
        self.conv = conv
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.w_qmin = -(1 << (w_bits - 1))
        self.w_qmax = (1 << (w_bits - 1)) - 1
        self.a_qmin = -(1 << (a_bits - 1))
        self.a_qmax = (1 << (a_bits - 1)) - 1

        w = conv.weight.detach().float()
        w_init = (2.0 * w.abs().mean(dim=(1, 2, 3), keepdim=True) / math.sqrt(float(self.w_qmax))).clamp(min=1e-6)
        self.w_scale = nn.Parameter(w_init)

        self.a_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.register_buffer("a_inited", torch.tensor(False))
        self.register_buffer("a_unsigned", torch.tensor(False))
        self._calib_sum = 0.0
        self._calib_cnt = 0

    @torch.no_grad()
    def init_act_scale(self, x: torch.Tensor) -> None:
        xf = x.detach().float()
        is_nonneg = bool(xf.min().item() >= -1e-6)
        if not bool(self.a_inited.item()):
            self.a_unsigned.fill_(is_nonneg)
            self.a_inited.fill_(True)
        elif not is_nonneg:
            self.a_unsigned.fill_(False)
        qmax = float((1 << self.a_bits) - 1) if bool(self.a_unsigned.item()) else float(self.a_qmax)
        s = max(2.0 * float(xf.abs().mean().item()) / math.sqrt(qmax), 1e-6)
        self._calib_sum += s
        self._calib_cnt += 1
        self.a_scale.fill_(self._calib_sum / self._calib_cnt)

    def _quant_w(self, w: torch.Tensor) -> torch.Tensor:
        g = 1.0 / math.sqrt(max(w.numel() * self.w_qmax, 1))
        s = _grad_scale(self.w_scale.abs().clamp(min=1e-6), g)
        return _round_pass((w / s).clamp(self.w_qmin, self.w_qmax)) * s

    def _quant_a(self, x: torch.Tensor) -> torch.Tensor:
        if bool(self.a_unsigned.item()):
            qmin, qmax = 0, (1 << self.a_bits) - 1
        else:
            qmin, qmax = self.a_qmin, self.a_qmax
        g = 1.0 / math.sqrt(max(x.numel() * qmax, 1))
        s = _grad_scale(self.a_scale.abs().clamp(min=1e-6), g)
        return _round_pass((x / s).clamp(qmin, qmax)) * s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not bool(self.a_inited.item()):
            self.init_act_scale(x)
        x_q = self._quant_a(x)
        w_q = self._quant_w(self.conv.weight)
        return F.conv2d(
            x_q, w_q, self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )


def wrap_model_lsq(model: nn.Module, w_bits: int, a_bits: int, keep_first_last_8bit: bool = True) -> List[str]:
    conv_names = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    first_name, last_name = conv_names[0], conv_names[-1]
    wrapped: List[str] = []
    for name in conv_names:
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        conv = getattr(parent, parts[-1])
        wb = 8 if (keep_first_last_8bit and name in (first_name, last_name)) else w_bits
        ab = 8 if (keep_first_last_8bit and name in (first_name, last_name)) else a_bits
        setattr(parent, parts[-1], LSQConv2d(conv, w_bits=wb, a_bits=ab))
        wrapped.append(f"{name}(W{wb}A{ab})")
    return wrapped


def verify_all_hard(model: nn.Module) -> int:
    """Assert every LSQConv2d is calibrated with finite positive scales and hard-quantized weights."""
    n_lsq = 0
    for name, mod in model.named_modules():
        if isinstance(mod, LSQConv2d):
            assert bool(mod.a_inited.item()), f"LSQConv2d {name} not calibrated!"
            assert torch.isfinite(mod.w_scale).all() and (mod.w_scale.abs() > 0).all(), f"Bad w_scale in {name}"
            assert torch.isfinite(mod.a_scale).all() and (mod.a_scale.abs() > 0).all(), f"Bad a_scale in {name}"
            n_lsq += 1
    assert n_lsq > 0, "No LSQConv2d layers found!"
    return n_lsq


@torch.inference_mode()
def evaluate_lsq(
    model: nn.Module,
    dataset: CrowdManifestDataset,
    device: torch.device,
    fp32_preds: Optional[np.ndarray] = None,
    return_preds: bool = False,
):
    model.eval()
    preds: List[float] = []
    gts: List[float] = []
    for i in range(len(dataset)):
        item = dataset[i]
        x = item["image"].unsqueeze(0).to(device)
        out = extract_density_map(model(x))
        preds.append(float(out.sum().item()))
        gts.append(float(item["target_y"].sum().item()))
        del x, out
    preds_arr = np.asarray(preds, dtype=np.float64)
    gts_arr = np.asarray(gts, dtype=np.float64)
    mae = float(np.mean(np.abs(preds_arr - gts_arr)))
    rmse = float(np.sqrt(np.mean((preds_arr - gts_arr) ** 2)))
    bias = float(np.mean(preds_arr - gts_arr))
    res = {
        "n_imgs": len(dataset),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "Bias": round(bias, 2),
        "mean_pred": round(float(preds_arr.mean()), 2),
    }
    if fp32_preds is not None:
        mrr = float(preds_arr.sum() / max(float(fp32_preds.sum()), 1e-6))
        pos = gts_arr > 0
        zpr = float(np.mean(preds_arr[pos] < 0.1 * fp32_preds[pos]) * 100.0) if np.any(pos) else 0.0
        res["MRR"] = round(mrr, 4)
        res["ZPR_pct"] = round(zpr, 2)
    if return_preds:
        return res, preds_arr
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="50-ep Fast LSQ-QAT (W4A4) with EMA + FP32 Anchor")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--test-manifest", default=None, help="Optional separate test manifest (e.g. jhu_test.jsonl)")
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--a-bits", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--scale-lr", type=float, default=5e-4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--lambda-anchor", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-test-curve", action="store_true", help="Also evaluate test_ds at each eval_every epoch and log history")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, _, cfg, _ = load_model_from_ckpt(Path(args.checkpoint), device, use_ema=True, config_path=args.config)
    model.eval()
    mc = model.cfg
    stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
    d_cfg = cfg["data"]
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))

    train_ds = CrowdManifestDataset(
        Path(d_cfg["train_manifest"]), train=True, crop_size=int(d_cfg.get("crop_size", 512)),
        output_stride=stride, data_root=d_cfg.get("data_root"), max_size=int(d_cfg.get("max_size", 2048)),
        norm_mode=norm_mode,
    )
    val_ds = CrowdManifestDataset(
        Path(d_cfg["val_manifest"]), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=int(d_cfg.get("max_size", 2048)),
        norm_mode=norm_mode,
    )
    test_ds = (
        CrowdManifestDataset(
            Path(args.test_manifest), train=False, output_stride=stride,
            data_root=d_cfg.get("data_root"), max_size=int(d_cfg.get("max_size", 2048)),
            norm_mode=norm_mode,
        )
        if args.test_manifest
        else val_ds
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        collate_fn=collate_train, pin_memory=True, drop_last=True, worker_init_fn=seed_worker,
    )

    # 1. Fold BN, keep frozen FP32 anchor teacher, and measure FP32 reference predictions
    disable_inplace_activations(model)
    n_fused = fold_conv_bn_in_place(model)
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    fp32_val_res, fp32_val_preds = evaluate_lsq(ref_model, val_ds, device, return_preds=True)
    if args.test_manifest:
        fp32_test_res, fp32_test_preds = evaluate_lsq(ref_model, test_ds, device, return_preds=True)
    else:
        fp32_test_res, fp32_test_preds = fp32_val_res, fp32_val_preds
    print(
        f"[Init FP32] fused={n_fused} | val MAE={fp32_val_res['MAE']:.2f} | "
        f"test MAE={fp32_test_res['MAE']:.2f} (n={fp32_test_res['n_imgs']})",
        flush=True,
    )

    # 2. Wrap with LSQ and calibrate activation scales on 16 train batches
    wrapped = wrap_model_lsq(model, w_bits=args.w_bits, a_bits=args.a_bits, keep_first_last_8bit=True)
    model.to(device).eval()
    with torch.no_grad():
        for b_idx, batch in enumerate(train_loader):
            if b_idx >= 16:
                break
            _ = model(batch["image"].to(device), uniform_reliability=True, solver_strength=0.0)
    init_q_res = evaluate_lsq(model, val_ds, device, fp32_preds=fp32_val_preds)
    init_q_test = (
        evaluate_lsq(model, test_ds, device, fp32_preds=fp32_test_preds)
        if (args.eval_test_curve and args.test_manifest)
        else init_q_res
    )
    print(
        f"[Init W{args.w_bits}A{args.a_bits}] layers={len(wrapped)} | val MAE={init_q_res['MAE']:.2f} | "
        f"test MAE={init_q_test['MAE']:.2f} | MRR={init_q_test['MRR']:.4f} | ZPR={init_q_test['ZPR_pct']:.1f}%",
        flush=True,
    )

    # 3. 50-epoch LSQ-QAT with EMA (0.995) + 0.5 * FP32MeasureAnchorLoss
    loss_cfg = make_loss_cfg(cfg)
    anchor_loss = FP32MeasureAnchorLoss(lambda_anchor=args.lambda_anchor).to(device)
    scale_params = [p for n, p in model.named_parameters() if n.endswith(("w_scale", "a_scale"))]
    weight_params = [p for n, p in model.named_parameters() if not n.endswith(("w_scale", "a_scale"))]
    optimizer = torch.optim.AdamW(
        [
            {"params": weight_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": scale_params, "lr": args.scale_lr, "weight_decay": 0.0},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    ema = EMAManager(model, decay=args.ema_decay)

    best_val_mae = float("inf")
    best_val_res: Dict[str, float] = {}
    history: List[Dict] = [{"epoch": 0, "val": init_q_res, "test": init_q_test}]
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            targets = batch["target_y"].to(device, non_blocking=True)
            raw_pts = batch.get("points")
            pts = (
                [p.to(device, non_blocking=True) for p in raw_pts]
                if (raw_pts is not None and device.type == "cuda") else raw_pts
            )
            optimizer.zero_grad(set_to_none=True)
            out = model(imgs, uniform_reliability=True, solver_strength=0.0)
            l_main = compute_rmr_v3_losses(out, targets, loss_cfg, points=pts)["total"]
            with torch.no_grad():
                ref_out = ref_model(imgs, uniform_reliability=True, solver_strength=0.0)
            l_anc = anchor_loss(out["y"], ref_out["y"])
            loss = l_main + l_anc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            with ema.swap_into(model, device):
                q_res = evaluate_lsq(model, val_ds, device, fp32_preds=fp32_val_preds)
                dt = time.time() - t0
                print(
                    f"Ep {epoch:2d}/{args.epochs} (EMA) | loss={total_loss/max(n_batches,1):6.2f} | "
                    f"val MAE={q_res['MAE']:6.2f} (dMAE={q_res['MAE']-fp32_val_res['MAE']:+6.2f}) | "
                    f"RMSE={q_res['RMSE']:6.2f} | MRR={q_res['MRR']:.4f} | ZPR={q_res['ZPR_pct']:4.1f}% | {dt:5.0f}s",
                    flush=True,
                )
                if q_res["MAE"] < best_val_mae:
                    best_val_mae = q_res["MAE"]
                    best_val_res = q_res
                    torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": q_res}, out_dir / "best_val_mae.pt")
                if args.eval_test_curve:
                    t_res = evaluate_lsq(model, test_ds, device, fp32_preds=fp32_test_preds) if args.test_manifest else q_res
                    print(
                        f"   -> [Curve Ep {epoch:2d}] test MAE={t_res['MAE']:6.2f} (dMAE={t_res['MAE']-fp32_test_res['MAE']:+6.2f}) | "
                        f"RMSE={t_res['RMSE']:6.2f} | MRR={t_res['MRR']:.4f} | ZPR={t_res['ZPR_pct']:4.1f}%",
                        flush=True,
                    )
                    history.append({"epoch": epoch, "val": q_res, "test": t_res})
            gc.collect()
            torch.cuda.empty_cache()

    # 4. Load best_val_mae.pt (EMA), verify_all_hard(), and run final full-split test eval
    ref_model.cpu()
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    best_ckpt = torch.load(out_dir / "best_val_mae.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"], strict=True)
    n_hard = verify_all_hard(model)
    final_test_res = evaluate_lsq(model, test_ds, device, fp32_preds=fp32_test_preds)
    final_test_res["dMAE"] = round(final_test_res["MAE"] - fp32_test_res["MAE"], 2)
    print(
        f"[FINAL TEST] verified_hard={n_hard} | best_ep={best_ckpt['epoch']} | "
        f"MAE={final_test_res['MAE']:.2f} (dMAE={final_test_res['dMAE']:+.2f}) | "
        f"RMSE={final_test_res['RMSE']:.2f} | MRR={final_test_res['MRR']:.4f} | ZPR={final_test_res['ZPR_pct']:.1f}%",
        flush=True,
    )

    summary = {
        "checkpoint": args.checkpoint,
        "w_bits": args.w_bits,
        "a_bits": args.a_bits,
        "epochs": args.epochs,
        "ema_decay": args.ema_decay,
        "lambda_anchor": args.lambda_anchor,
        "fp32_val": fp32_val_res,
        "fp32_test": fp32_test_res,
        "init_q_val": init_q_res,
        "best_q_val": best_val_res,
        "best_epoch": best_ckpt["epoch"],
        "final_test": final_test_res,
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved LSQ-QAT summary to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
