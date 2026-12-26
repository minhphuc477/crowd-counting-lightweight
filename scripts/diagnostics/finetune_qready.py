#!/usr/bin/env python3
"""80-epoch Quantization-Ready (Q-Ready) Fine-Tuning from an existing FP32 checkpoint.
Uses DualHingeQuantReadyLoss (0 extra params/FLOPs at inference) to suppress
Weight CrestMax (21 -> <=2.5) and Activation Channel Outliers (15x -> <=2.5x).
Saves best_val_mae.pt + resolved_config.yaml compatible with probe_quant_anatomy.py / probe_incoherence_ptq.py.
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rmr_core.data import CrowdManifestDataset, collate_eval, collate_train  # noqa: E402
from rmr_core.training import seed_everything, seed_worker  # noqa: E402
from rmr_v3.checkpoint import EMAManager  # noqa: E402
from rmr_v3.engine import evaluate_v3, make_loss_cfg  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from rmr_v3.losses import compute_rmr_v3_losses  # noqa: E402
from rmr_v3.losses.quant_ready import DualHingeQuantReadyLoss  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Q-Ready Dual-Hinge Fine-Tuning (80 epochs)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--backbone-lr-scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lambda-w", type=float, default=3.0)
    parser.add_argument("--lambda-a", type=float, default=3.0)
    parser.add_argument("--tau-w", type=float, default=2.8)
    parser.add_argument("--tau-a", type=float, default=2.8)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _, cfg, _ = load_model_from_ckpt(Path(args.checkpoint), device, use_ema=True, config_path=args.config)
    model.to(device)
    mc = model.cfg
    subpix = bool(getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False))
    eff_stride = 2 if subpix else int(mc.output_stride)

    d_cfg = cfg.get("data", {})
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))

    train_ds = CrowdManifestDataset(
        Path(d_cfg["train_manifest"]),
        train=True,
        output_stride=eff_stride,
        crop_size=int(d_cfg.get("crop_size", 512)),
        scale_range=tuple(d_cfg.get("scale_range", (0.7, 1.3))),
        hflip_prob=float(d_cfg.get("hflip_prob", 0.5)),
        data_root=d_cfg.get("data_root"),
        max_size=int(d_cfg.get("max_size", 2048)),
        norm_mode=norm_mode,
        crowd_aware_crop=bool(d_cfg.get("crowd_aware_crop", False)),
        crowd_aware_prob=float(d_cfg.get("crowd_aware_prob", 0.0)),
    )
    val_ds = CrowdManifestDataset(
        Path(d_cfg["val_manifest"]),
        train=False,
        output_stride=eff_stride,
        data_root=d_cfg.get("data_root"),
        max_size=int(d_cfg.get("max_size", 2048)),
        norm_mode=norm_mode,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        collate_fn=collate_train, pin_memory=True, drop_last=False, worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=args.workers,
        collate_fn=collate_eval, pin_memory=False,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_cfg = copy.deepcopy(cfg)
    save_cfg["output_dir"] = str(out_dir)
    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(save_cfg, sort_keys=False))

    loss_cfg = make_loss_cfg(cfg)
    qready_loss = DualHingeQuantReadyLoss(
        model,
        lambda_w=args.lambda_w,
        lambda_a=args.lambda_a,
        tau_w=args.tau_w,
        tau_a=args.tau_a,
        skip_first_last=True,
    ).to(device)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "encoder." in name or "backbone." in name:
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * args.backbone_lr_scale},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=float(cfg.get("train", {}).get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)
    ema = EMAManager(model, decay=args.ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_mae = float("inf")
    best_qready_mae = float("inf")
    t0 = time.time()
    print(f"Starting Q-Ready fine-tune: {args.epochs} epochs | lr={args.lr} | lambda_w={args.lambda_w}, lambda_a={args.lambda_a} | tau=({args.tau_w}, {args.tau_a})", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        qready_loss.clear_state()
        main_sum, qr_sum, max_crest, max_act, steps = 0.0, 0.0, 0.0, 0.0, 0

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target_y"].to(device, non_blocking=True)
            raw_pts = batch.get("points")
            points = [p.to(device, non_blocking=True) for p in raw_pts] if (raw_pts is not None and device.type == "cuda") else raw_pts
            qready_loss.clear_state()
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                outputs = model(images, uniform_reliability=True, solver_strength=0.0)
                losses = compute_rmr_v3_losses(outputs, targets, loss_cfg, points=points)
                l_main = losses["total"]

            l_qr, qr_logs = qready_loss(device)
            total_loss = l_main + l_qr

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            main_sum += float(l_main.detach().item())
            qr_sum += qr_logs["loss_qready"]
            max_crest = max(max_crest, qr_logs["qready_max_crest"])
            max_act = max(max_act, qr_logs["qready_max_act_ratio"])
            steps += 1

        scheduler.step()
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            qready_loss.clear_state()
            with ema.swap_into(model, device):
                metrics = evaluate_v3(model, val_loader, device, run_tiling=False, uniform_reliability=True)
            mae = float(metrics["MAE"])
            rmse = float(metrics.get("RMSE", float("nan")))
            print(
                f"Ep {epoch:3d}/{args.epochs} | main={main_sum/max(steps,1):6.2f} | qr={qr_sum/max(steps,1):5.2f} | "
                f"crest={max_crest:5.2f} | act={max_act:5.2f}x | val_MAE={mae:6.2f} | RMSE={rmse:6.2f} | {time.time()-t0:5.0f}s",
                flush=True,
            )
            ckpt = {
                "epoch": epoch,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema_model": {k: v.detach().cpu() for k, v in ema.state.items()} if ema.state else None,
                "ema_updates": ema.num_updates,
                "config": save_cfg,
                "val_mae": mae,
            }
            torch.save(ckpt, out_dir / "last.pt")
            if mae < best_mae:
                best_mae = mae
                torch.save(ckpt, out_dir / "best_val_mae.pt")
                print(f"  -> New best val_MAE={best_mae:.2f} saved to {out_dir / 'best_val_mae.pt'}", flush=True)
            if max_crest < 4.5 and max_act < 4.5 and mae < best_qready_mae:
                best_qready_mae = mae
                torch.save(ckpt, out_dir / "best_qready.pt")
                print(f"  -> New best_qready val_MAE={best_qready_mae:.2f} (crest={max_crest:.2f}, act={max_act:.2f}x)", flush=True)

    qready_loss.remove_hooks()
    print(f"Done. Best val_MAE={best_mae:.2f} | Output: {out_dir}")


if __name__ == "__main__":
    main()
