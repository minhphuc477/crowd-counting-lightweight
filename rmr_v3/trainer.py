from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from rmr_core.data import CrowdManifestDataset, collate_eval, collate_train, compute_manifest_density
from rmr_core.training import (
    get_git_info, load_rng_state, make_generator, safe_torch_load, seed_everything, seed_worker, trim_host_memory,
)
from rmr_v3.checkpoint import CheckpointManager, EMAManager
from rmr_v3.config import compute_config_hash, validate_resume_compatibility, validate_v3_config
from rmr_v3.engine import evaluate_v3, make_loss_cfg, make_model, train_one_epoch
from rmr_v3.optim import build_v3_optimizer, build_v3_scheduler, maybe_run_safe_lr_finder
from rmr_v3.reporting import TRAIN_LOG_FIELDNAMES, format_epoch_row, format_eval_block
from rmr_v3.tracking import format_dynamic_training_banner


def _get_lr(optimizer: torch.optim.Optimizer, group_name: str, fallback_idx: int) -> float:
    for g in optimizer.param_groups:
        if g.get("name") == group_name:
            return float(g["lr"])
    idx = fallback_idx if fallback_idx < len(optimizer.param_groups) else -1
    return float(optimizer.param_groups[idx]["lr"])


def run_training_loop(cfg: dict[str, Any], args: Any) -> None:
    """Orchestrate dataset loading, model initialization, optimization, and training loop."""
    validate_v3_config(cfg)

    seed = int(cfg.get("seed", 42))
    if getattr(args, "non_deterministic", False):
        deterministic = False
    elif getattr(args, "deterministic", False):
        deterministic = True
    else:
        deterministic = bool(cfg.get("train", {}).get("deterministic", True))
    cfg.setdefault("train", {})["deterministic"] = deterministic
    seed_everything(seed, deterministic=deterministic)

    num_threads = cfg.get("train", {}).get("num_threads")
    # Default to 2 threads to prevent thread pool explosion and glibc arena bloat across multiple runs
    eff_threads = int(num_threads) if (num_threads is not None and int(num_threads) > 0) else 2
    torch.set_num_threads(eff_threads)
    try:
        torch.set_num_interop_threads(max(1, eff_threads // 2))
    except RuntimeError:
        pass

    m_cfg = cfg.setdefault("model", {})
    subpix = bool(m_cfg.get("subpixel_stride2", False) or m_cfg.get("subpixel_dm", False))
    eff_stride = 2 if subpix else int(m_cfg.get("output_stride", 4))
    if "train_manifest" in cfg.get("data", {}):
        manifest_p = cfg["data"]["train_manifest"]
        if "init_m0" not in m_cfg or m_cfg.get("init_m0") in (None, "auto"):
            m_cfg["init_m0"] = compute_manifest_density(
                manifest_p, output_stride=4, data_root=cfg["data"].get("data_root"),
                max_size=cfg["data"].get("max_size", 2048),
            )

    run_config_hash = compute_config_hash(cfg)

    resume_ckpt = None
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.is_dir():
            for cand in ["last.pt", "best_val_mae.pt"]:
                if (resume_path / cand).is_file():
                    resume_path = resume_path / cand
                    break
            else:
                raise FileNotFoundError(
                    f"--resume was given directory '{args.resume}', but neither "
                    "'last.pt' nor 'best_val_mae.pt' was found inside it."
                )
        resume_ckpt = safe_torch_load(resume_path, map_location="cpu", weights_only=True)
        current_commit, _ = get_git_info()
        ckpt_commit = str(resume_ckpt.get("git_commit", resume_ckpt.get("provenance", {}).get("git_commit", "unknown")))
        validate_resume_compatibility(
            resume_ckpt.get("config", {}),
            cfg,
            ckpt_hash=resume_ckpt.get("config_hash"),
            incoming_hash=run_config_hash,
            ckpt_commit=ckpt_commit,
            current_commit=current_commit,
            allow_cross_commit=bool(
                getattr(args, "allow_cross_commit_resume", False) or getattr(args, "force_resume", False)
            ),
            allow_config_mismatch=bool(
                getattr(args, "allow_config_mismatch", False) or getattr(args, "force_resume", False)
            ),
        )

    out_dir = Path(cfg["output_dir"])
    if out_dir.exists() and not args.resume:
        existing = list(out_dir.iterdir())
        if existing:
            if not args.overwrite:
                raise RuntimeError(
                    f"Output directory '{out_dir}' already exists with artifacts: "
                    f"{[f.name for f in existing[:10]]}. Use --overwrite or --resume."
                )
            import shutil
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    d_cfg = cfg.get("data", {})
    workers = int(cfg.get("train", {}).get("workers", 0))
    norm_mode = CrowdManifestDataset.resolve_norm(m_cfg.get("backbone_name"), d_cfg.get("norm_mode", "auto"))
    train_ds = CrowdManifestDataset(
        d_cfg["train_manifest"],
        train=True,
        output_stride=eff_stride,
        crop_size=d_cfg.get("crop_size", 512),
        scale_range=tuple(d_cfg.get("scale_range", [0.75, 1.25])),
        hflip_prob=float(d_cfg.get("hflip_prob", 0.5)),
        brightness_jitter=float(d_cfg.get("brightness_jitter", 0.0)),
        contrast_jitter=float(d_cfg.get("contrast_jitter", 0.0)),
        gamma_jitter=tuple(d_cfg.get("gamma_jitter", [1.0, 1.0])),
        random_invert_prob=float(d_cfg.get("random_invert_prob", 0.0)),
        data_root=d_cfg.get("data_root"),
        cache_images=bool(d_cfg.get("cache_images", workers == 0)),
        preload=bool(d_cfg.get("preload", False)),
        pad_small_images=bool(d_cfg.get("pad_small_images", False)),
        boundary_margin=float(d_cfg.get("boundary_margin", 0.0)),
        max_size=int(d_cfg.get("max_size", 2048)),
        saturation_jitter=float(d_cfg.get("saturation_jitter", 0.0)),
        grayscale_prob=float(d_cfg.get("grayscale_prob", d_cfg.get("random_grayscale", 0.0))),
        random_erasing_prob=float(d_cfg.get("random_erasing_prob", 0.0)),
        erasing_scale=tuple(d_cfg.get("erasing_scale", [0.005, 0.03])),
        erasing_ratio=tuple(d_cfg.get("erasing_ratio", [0.5, 2.0])),
        erasing_max_patches=int(d_cfg.get("erasing_max_patches", 2)),
        erasing_drop_points=bool(d_cfg.get("erasing_drop_points", False)),
        crowd_aware_crop=bool(d_cfg.get("crowd_aware_crop", True)),
        crowd_aware_prob=float(d_cfg.get("crowd_aware_prob", 0.50)),
        stratified_crowd_crop=bool(d_cfg.get("stratified_crowd_crop", False)),
        norm_mode=norm_mode,
    )
    val_manifest = d_cfg.get("val_manifest")
    val_ds = None if not val_manifest else CrowdManifestDataset(
        val_manifest,
        train=False,
        output_stride=eff_stride,
        data_root=d_cfg.get("data_root"),
        cache_images=bool(d_cfg.get("cache_val_images", False)),
        preload=bool(d_cfg.get("preload", False)),
        max_size=int(d_cfg.get("max_size", 2048)),
        norm_mode=norm_mode,
    )

    dev_req = cfg.get("train", {}).get("device")
    if dev_req and (torch.cuda.is_available() or "cpu" in str(dev_req)):
        device = torch.device(dev_req)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = not deterministic
        torch.backends.cudnn.allow_tf32 = not deterministic
        if not deterministic and bool(cfg.get("train", {}).get("cudnn_benchmark", True)):
            torch.backends.cudnn.benchmark = True
    pin_mem = bool(cfg.get("train", {}).get("pin_memory", device.type == "cuda"))
    gen = make_generator(seed) if deterministic else None
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("train", {}).get("batch_size", 8)),
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_mem,
        persistent_workers=bool(workers > 0),
        prefetch_factor=2 if workers > 0 else None,
        collate_fn=collate_train,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=gen,
    )
    val_loader = None if val_ds is None else DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_eval,
    )

    model, uniform_reliability = make_model(cfg)
    model.to(device)

    # EMA Tracking setup
    ema_decay = float(cfg.get("train", {}).get("ema_decay", cfg.get("model", {}).get("ema_decay", 0.0)))
    ema_manager = EMAManager(model, decay=ema_decay)
    if ema_manager.state:
        print(f"EMA enabled: decay={ema_decay:.4f}")


    epochs = int(cfg.get("train", {}).get("epochs", 1000))
    lr_init = float(cfg.get("train", {}).get("lr", 1e-4))
    bs = int(cfg.get("train", {}).get("batch_size", 8))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(
        "\n"
        + format_dynamic_training_banner(
            model=model,
            cfg=cfg,
            run_id=args.run_id,
            n_params=n_params,
            device=device,
            epochs=epochs,
            bs=bs,
            lr_init=lr_init,
            out_dir=out_dir,
        ),
        flush=True,
    )

    optimizer = build_v3_optimizer(model, cfg, lr_init)
    loss_cfg = make_loss_cfg(cfg)
    if resume_ckpt is None:
        maybe_run_safe_lr_finder(model, optimizer, train_loader, loss_cfg, cfg, device)
    scheduler = build_v3_scheduler(optimizer, cfg, epochs)
    amp = bool(cfg.get("train", {}).get("amp", True) and device.type == "cuda")
    scaler_init_scale = float(cfg.get("train", {}).get("grad_scaler_init_scale", 1024.0))
    scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu", enabled=amp, init_scale=scaler_init_scale)
    grad_clip = float(cfg.get("train", {}).get("grad_clip", 1.0))
    grad_accum = max(1, int(cfg.get("train", {}).get("gradient_accumulation_steps", 1)))
    eval_every = int(cfg.get("train", {}).get("eval_every", 5))
    density_bins = tuple(float(x) for x in cfg.get("eval", {}).get("density_bins", [100.0, 500.0]))
    patience = int(cfg.get("train", {}).get("patience", 0)) if cfg.get("train", {}).get("early_stopping", False) else 0

    solver_warmup_epochs = int(cfg.get("train", {}).get("solver_warmup_epochs", 5))
    solver_ramp_epochs = int(cfg.get("train", {}).get("solver_ramp_epochs", 5))
    freeze_bn_epoch = int(cfg.get("train", {}).get("freeze_bn_after_epoch", -1))
    eval_cfg = cfg.get("eval", {})
    eval_run_tiling = bool(eval_cfg.get("run_tiling", eval_cfg.get("tiling", False)))

    start_epoch = 0
    best_mae = float("inf")
    epochs_without_improvement = 0

    if resume_ckpt is not None:
        ckpt = resume_ckpt
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        if "rng_state" in ckpt:
            load_rng_state(ckpt["rng_state"], generator=gen, strict=deterministic)
            print("Restored exact RNG states (random, numpy, torch, cuda, generator)")
        if ema_manager.restore(ckpt):
            print(f"Restored EMA shadow state from checkpoint ({len(ema_manager.state)} tensors).")
        start_epoch = int(ckpt.get("epoch", 0))
        best_mae = float(ckpt.get("best_mae", float("inf")))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0)) if patience > 0 else 0
        print(
            f"Resumed from epoch index {start_epoch} (next display: epoch {start_epoch + 1}), "
            f"best MAE: {best_mae:.2f}"
        )

    ckpt_manager = CheckpointManager(
        out_dir=out_dir,
        cfg=cfg,
        config_hash=run_config_hash,
        patience=patience,
        solver_warmup_epochs=solver_warmup_epochs,
        solver_ramp_epochs=solver_ramp_epochs,
        best_mae=best_mae,
        epochs_without_improvement=epochs_without_improvement,
        generator=gen,
    )

    log_csv = out_dir / "train_log.csv"
    if not log_csv.exists() or start_epoch == 0:
        with open(log_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TRAIN_LOG_FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
    else:
        try:
            with open(log_csv, "r", newline="") as f:
                reader = csv.DictReader(f)
                rows_to_keep = [r for r in reader if int(r.get("epoch", 0)) <= start_epoch]
            with open(log_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=TRAIN_LOG_FIELDNAMES, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows_to_keep)
        except Exception as e:
            print(f"Warning: could not filter train_log.csv on resume ({e}), proceeding with append.")

    for epoch in range(start_epoch, epochs):
        if epoch < solver_warmup_epochs:
            solver_strength = 0.0
        else:
            solver_strength = min(1.0, float(epoch - solver_warmup_epochs + 1) / max(1.0, float(solver_ramp_epochs)))
        model.set_solver_strength(solver_strength)

        cur_lr_bb = _get_lr(optimizer, "backbone_decay", 0)
        cur_lr_main = _get_lr(optimizer, "main_decay", 2)

        loss_avgs, diag_summary = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            loss_cfg=loss_cfg,
            device=device,
            amp=amp,
            grad_clip=grad_clip,
            uniform_reliability=uniform_reliability,
            solver_strength=solver_strength,
            ema_manager=ema_manager,
            freeze_bn=(freeze_bn_epoch >= 0 and epoch >= freeze_bn_epoch),
            grad_accum_steps=grad_accum,
            epoch=epoch,
        )
        if hasattr(optimizer, "eval"):
            optimizer.eval()

        row_log: dict[str, Any] = {
            "epoch": epoch + 1, "lr_backbone": cur_lr_bb, "lr_main": cur_lr_main,
            "solver_strength": solver_strength, **diag_summary,
        }
        train_loss_keys = (
            "total", "count", "count_l1", "allocation", "cell", "region_nb", "hurdle_bce",
            "trunc_nb", "curvature", "hard_bg", "fg_bce", "scale_align", "spectral",
            "spectral_dc", "spectral_ac", "cell_carrier", "cell_fine", "radon_ot", "bayesian",
        )
        for k in train_loss_keys:
            row_log[f"train_{k}"] = loss_avgs.get(k, 0.0)
        row_log["train_flat_dm16"] = loss_avgs.get("allocation", 0.0)
        default_dm16 = loss_avgs.get("allocation", 0.0) if "dm_32" not in loss_avgs else 0.0
        row_log["train_dm16"] = loss_avgs.get("dm_16", default_dm16)
        row_log["train_dm32"] = loss_avgs.get("dm_32", 0.0)
        row_log["train_dm64"] = loss_avgs.get("dm_64", 0.0)

        # Periodic evaluation
        is_eval_epoch = (epoch + 1) % eval_every == 0 or (epoch + 1) == epochs
        if is_eval_epoch and val_loader is not None:
            with ema_manager.swap_into(model, device):
                val_metrics, val_rows = evaluate_v3(
                    model, val_loader, device,
                    uniform_reliability=uniform_reliability, density_bins=density_bins,
                    run_tiling=eval_run_tiling, return_rows=True,
                )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            trim_host_memory()

            eval_map = {
                "val_mae": "MAE", "val_rmse": "RMSE", "val_nae": "NAE", "val_bias": "Bias",
                "val_game0": "GAME0", "val_game1": "GAME1", "val_game2": "GAME2", "val_game3": "GAME3",
                "val_mae_sparse": "mae_sparse", "val_mae_moderate": "mae_moderate", "val_mae_dense": "mae_dense",
            }
            extra_keys = (
                "pearson_rate_var_error", "spearman_rate_var_error", "spearman_weight_error",
                "spearman_pred_weight_error", "spearman_rate_var_error_16", "spearman_rate_var_error_32",
                "spearman_rate_var_error_64", "spearman_rate_var_error_128",
                "spearman_rate_var_error_band_0", "spearman_rate_var_error_band_1", "spearman_rate_var_error_band_2",
                "spearman_rate_var_error_band_3", "spearman_rate_var_error_band_4", "mean_std_residual",
                "coverage_50", "coverage_80", "coverage_95", "calib_gap_50", "calib_gap_80", "calib_gap_95",
                "dispersion_sat_low_fraction", "dispersion_sat_high_fraction", "solver_help_fraction",
                "solver_harm_fraction", "energy_monotonic_fraction", "mae_reg_y0", "mae_reg_y1", "mae_reg_y2",
            )
            for lk, vk in eval_map.items():
                row_log[lk] = float(val_metrics.get(vk, 0.0))
            for k in extra_keys:
                row_log[k] = float(val_metrics.get(k, 1.0 if k == "energy_monotonic_fraction" else 0.0))
            has_curv = (
                getattr(model.fine_head, "density_curvature", False)
                and hasattr(model.fine_head, "curvature_alpha")
            )
            row_log["curvature_alpha"] = float(model.fine_head.curvature_alpha.item()) if has_curv else 0.0
            curv_eff = float(F.softplus(model.fine_head.curvature_alpha).item()) if has_curv else 0.0
            row_log["effective_curvature"] = curv_eff

            cur_mae = float(val_metrics["MAE"])
            is_best, status_tag = ckpt_manager.evaluate_and_save_best(
                epoch=epoch + 1,
                cur_mae=cur_mae,
                val_metrics=val_metrics,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                solver_strength=solver_strength,
                ema_manager=ema_manager,
                eval_every=eval_every,
                val_rows=val_rows,
            )

            print(
                format_eval_block(
                    epoch=epoch,
                    epochs=epochs,
                    row_log=row_log,
                    val_metrics=val_metrics,
                    cur_mae=cur_mae,
                    best_mae=ckpt_manager.best_mae,
                    status_tag=status_tag,
                    solver_strength=solver_strength,
                    diag_summary=diag_summary,
                    loss_avgs=loss_avgs,
                    loss_cfg=loss_cfg,
                    enable_regional_head=(model.region_head is not None),
                ),
                flush=True,
            )
        else:
            print(format_epoch_row(
                epoch=epoch, epochs=epochs, row_log=row_log,
                loss_avgs=loss_avgs, loss_cfg=loss_cfg, solver_strength=solver_strength,
                enable_regional_head=(model.region_head is not None),
            ), flush=True)

        ckpt_manager.save_last(
            epoch=epoch + 1, model=model, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, solver_strength=solver_strength,
            ema_manager=ema_manager,
        )

        with open(log_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TRAIN_LOG_FIELDNAMES, extrasaction="ignore")
            writer.writerow(row_log)

        if is_eval_epoch and val_loader is not None and ckpt_manager.should_stop_early:
            print(
                f"\n[Early Stopping] No validation MAE improvement for "
                f"{ckpt_manager.epochs_without_improvement} epochs (patience={patience}). "
                f"Terminating training at epoch {epoch + 1}.",
                flush=True,
            )
            break


if __name__ == "__main__":
    from rmr_v3.train import main
    main()
