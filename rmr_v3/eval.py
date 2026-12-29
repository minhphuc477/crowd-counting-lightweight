from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path
import yaml

# Ensure repository root is on sys.path and remove script dir to prevent shadowing stdlib modules (e.g. profile)
_script_dir = str(Path(__file__).resolve().parent)
while _script_dir in sys.path:
    sys.path.remove(_script_dir)

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Windows stdout encoding safety
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch
from torch.utils.data import DataLoader

from rmr_core.data import CrowdManifestDataset, collate_eval
from rmr_core.evaluation import evaluate_dataset, save_evaluation_artifacts
from rmr_core.training import compute_file_sha256, get_git_info, safe_torch_load
from rmr_v3.diagnostics import (
    compute_dispersion_saturation,
    compute_nb_interval_coverage,
    compute_reliability_correlations,
    compute_solver_trajectory_diagnostics,
    compute_uncertainty_calibration_bins,
    regional_reliability_rows,
)
from rmr_v3.model import RMRv3, RMRv3Config


def load_model_from_ckpt(
    ckpt_path: Path,
    device: torch.device,
    use_ema: bool = True,
    config_path: Path | str | None = None,
) -> tuple[RMRv3, bool, dict, dict]:
    ckpt_path = Path(ckpt_path)
    if ckpt_path.is_dir():
        for cand in ["best_val_mae.pt", "best_model.pt", "last.pt"]:
            if (ckpt_path / cand).is_file():
                ckpt_path = ckpt_path / cand
                break
        else:
            raise FileNotFoundError(
                f"Directory '{ckpt_path}' does not contain 'best_val_mae.pt', 'best_model.pt', or 'last.pt'."
            )
    elif not ckpt_path.exists():
        # Fallback between best_model.pt and best_val_mae.pt
        if ckpt_path.name == "best_model.pt" and (ckpt_path.parent / "best_val_mae.pt").is_file():
            ckpt_path = ckpt_path.parent / "best_val_mae.pt"
        elif ckpt_path.name == "best_val_mae.pt" and (ckpt_path.parent / "best_model.pt").is_file():
            ckpt_path = ckpt_path.parent / "best_model.pt"
        else:
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    ckpt = safe_torch_load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    if config_path is not None:
        c_path = Path(config_path)
        if c_path.is_file():
            with open(c_path, "r", encoding="utf-8") as f:
                file_cfg = yaml.safe_load(f) or {}
            for k, v in file_cfg.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
    m_cfg = cfg.get("model", {})

    config = RMRv3Config.from_dict(m_cfg, pretrained=False)
    uniform_reliability = bool(m_cfg.get("uniform_reliability", False))
    model = RMRv3(config)

    # Prefer EMA weights if saved (higher quality than live weights)
    if use_ema and "ema_model" in ckpt:
        # EMA state is float32; cast to model dtype (may be fp16 on GPU)
        ema_sd = ckpt["ema_model"]
        live_sd = model.state_dict()
        if any(k not in ema_sd for k in live_sd) and "model" not in ckpt:
            model.switch_to_deploy()
            live_sd = model.state_dict()
        cast_sd = {k: ema_sd[k].to(dtype=live_sd[k].dtype) for k in live_sd if k in ema_sd}
        # Fill any missing keys from live checkpoint (shouldn't happen)
        for k in live_sd:
            if k not in cast_sd:
                cast_sd[k] = ckpt["model"][k] if "model" in ckpt else live_sd[k]
        model.load_state_dict(cast_sd, strict=True)
        print("Loaded EMA weights from checkpoint (ema_model key found).")
    elif "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        if not use_ema and "ema_model" in ckpt:
            print("Loaded live weights from checkpoint (--use-live-weights specified).")
    else:
        model.load_state_dict(ckpt)
        print("Loaded raw state_dict from checkpoint.")

    model.switch_to_deploy()
    enable_solver = bool(m_cfg.get("enable_solver", True))
    solver_strength = 1.0 if enable_solver else 0.0
    model.set_solver_strength(solver_strength)
    model.to(device).eval()
    return model, uniform_reliability, cfg, ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate RMR-v3 checkpoint")
    ap.add_argument("--checkpoint", "--ckpt", required=True, help="Path to .pt checkpoint")
    ap.add_argument("--manifest", default=None, help="Path to eval manifest jsonl")
    ap.add_argument(
        "--output-dir", "--output_dir", "--save-dir", "--save_dir", dest="output_dir",
        default=None, help="Directory to save evaluation artifacts",
    )
    ap.add_argument("--device", default=None, help="Device to run evaluation on (e.g. cuda, cuda:0, cpu)")
    ap.add_argument(
        "--uniform-reliability", dest="uniform_reliability", action="store_true",
        default=None, help="Force uniform reliability (W=I)",
    )
    ap.add_argument(
        "--weighted-reliability", dest="uniform_reliability", action="store_false",
        help="Force weighted reliability (W=diag(w_R))",
    )
    ap.add_argument(
        "--tiling", dest="tiling", action="store_true", default=None,
        help="Enable tiled prediction (default: read from config or True)",
    )
    ap.add_argument("--no-tiling", dest="tiling", action="store_false", help="Disable tiled prediction")
    ap.add_argument(
        "--tta", dest="tta", action="store_true", default=False,
        help="Enable Horizontal Flip Test-Time Augmentation (TTA)",
    )
    ap.add_argument("--enable-tta", dest="enable_tta", action="store_true", default=False, help="Alias for --tta")
    ap.add_argument(
        "--dataset", default=None,
        help="Dataset identifier (e.g. sha_a, sha_b, qnrf) to resolve data/<dataset>_<split>.jsonl",
    )
    ap.add_argument("--split", default="test", help="Dataset split (default: test, e.g. test, val, train)")
    ap.add_argument(
        "--config", default=None,
        help="Optional config YAML path (overrides checkpoint config if provided)",
    )
    ap.add_argument(
        "--use-live-weights", dest="use_ema", action="store_false", default=True,
        help="Evaluate live checkpoint weights instead of EMA weights",
    )
    ap.add_argument(
        "--eval-localization", dest="eval_localization", action="store_true", default=False,
        help="Compute canonical point localization Precision/Recall/F1 (@4px, @8px)",
    )
    ap.add_argument(
        "--max-size", dest="max_size", type=int, default=None,
        help="Override maximum evaluation image dimension (e.g. 4096 for high-res QNRF/NWPU)",
    )
    ap.add_argument(
        "--density-bins", dest="density_bins", nargs=2, type=float, default=None,
        help="Override density stratification thresholds (e.g. --density-bins 50 150 for SHB)",
    )
    ap.add_argument(
        "--tile-blend", dest="tile_blend", choices=("core", "hann"), default=None,
        help="Tiled overlap assembly mode ('hann' Partition-of-Unity or 'core' hard crop)",
    )
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model, ckpt_uniform, cfg, ckpt = load_model_from_ckpt(
        ckpt_path, device, use_ema=args.use_ema, config_path=args.config
    )
    uniform_reliability = ckpt_uniform if args.uniform_reliability is None else args.uniform_reliability

    if args.manifest is not None:
        manifest_path = Path(args.manifest)
    elif args.dataset is not None:
        cand_manifest = Path(f"data/{args.dataset}_{args.split}.jsonl")
        if not cand_manifest.exists() and Path(f"data/{args.dataset}_val.jsonl").exists() and args.split == "test":
            cand_manifest = Path(f"data/{args.dataset}_val.jsonl")
        manifest_path = cand_manifest
    else:
        manifest = cfg.get("data", {}).get("val_manifest", "data/sha_a_test.jsonl")
        manifest_path = Path(manifest)

    eval_cfg = cfg.get("eval", {})
    default_tiling = bool(eval_cfg.get("run_tiling", eval_cfg.get("tiling", False)))
    use_tiling = default_tiling if args.tiling is None else bool(args.tiling)
    use_tta = bool(args.tta or args.enable_tta)
    mode_tag = "uniform" if uniform_reliability else "weighted"
    tiling_tag = "_tiled" if use_tiling else ""
    tta_tag = "_tta" if use_tta else ""
    default_dir_name = f"eval_{manifest_path.stem}_{mode_tag}{tiling_tag}{tta_tag}"
    ckpt_dir = ckpt_path if ckpt_path.is_dir() else ckpt_path.parent
    out_dir = Path(args.output_dir) if args.output_dir else ckpt_dir / default_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = getattr(model, "cfg", None)
    if getattr(model_cfg, "subpixel_stride2", False) or getattr(model_cfg, "subpixel_dm", False):
        stride = 2
    else:
        stride = int(getattr(model_cfg, "output_stride", cfg.get("model", {}).get("output_stride", 4)))
    d_cfg = cfg.get("data", {})
    eff_max_size = int(args.max_size) if args.max_size is not None else int(d_cfg.get("max_size", 2048))
    norm_mode = CrowdManifestDataset.resolve_norm(
        getattr(model_cfg, "backbone_name", cfg.get("model", {}).get("backbone_name")),
        d_cfg.get("norm_mode", "auto"),
    )
    dataset = CrowdManifestDataset(
        manifest_path,
        train=False,
        output_stride=stride,
        data_root=d_cfg.get("data_root"),
        max_size=eff_max_size,
        norm_mode=norm_mode,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_eval)

    scale_map = None
    if getattr(model.cfg, "use_park", False):
        n_bands = int(getattr(model.cfg, "park_altitude_bands", 3))
        scale_map = {sid: f"band_{sid}" for sid in range(n_bands)}
    elif hasattr(model.cfg, "region_sizes_px"):
        scale_sizes = tuple(model.cfg.region_sizes_px)
        scale_map = {sid: int(s if isinstance(s, int) else s[0]) for sid, s in enumerate(scale_sizes)}

    diag_rows: list[dict] = []
    traj_rows: list[dict] = []

    def sample_callback(sample: dict, out: dict, y: torch.Tensor, row: dict) -> dict:
        if "regions" not in out:
            return {}
        target = sample["target_y"].to(device)
        d_rows = regional_reliability_rows(out, target.unsqueeze(0), max_regions=300)
        for r in d_rows:
            r["sample_index"] = row["index"]
            r["sample_id"] = row["id"]
        diag_rows.extend(d_rows)

        t_diag = compute_solver_trajectory_diagnostics(out, target.unsqueeze(0), scale_map=scale_map)
        if t_diag:
            traj_rows.append(t_diag)

        extra = {}
        if "iterates" in out and len(out["iterates"]) >= 3:
            gt = float(row["gt"])
            pred_y0 = float(out["iterates"][0].sum().item())
            pred_y1 = float(out["iterates"][1].sum().item())
            pred_y2 = float(out["iterates"][2].sum().item())
            extra["pred_y0"] = pred_y0
            extra["pred_y1"] = pred_y1
            extra["pred_y2"] = pred_y2
            extra["ae_y0"] = abs(pred_y0 - gt)
            extra["ae_y1"] = abs(pred_y1 - gt)
            extra["ae_y2"] = abs(pred_y2 - gt)
        return extra

    print(f"Evaluating {ckpt_path.name} on {manifest_path} ({len(dataset)} samples)...", flush=True)

    raw_bins = args.density_bins if args.density_bins is not None else eval_cfg.get("density_bins", [100.0, 500.0])
    density_bins = (float(raw_bins[0]), float(raw_bins[1]))
    tile_blend = str(args.tile_blend if args.tile_blend is not None else eval_cfg.get("tile_blend_mode", "hann"))

    is_direct_no_reg = (
        getattr(model, "region_head", None) is None
        and not getattr(model.cfg, "enable_solver", True)
    )
    rows, summary = evaluate_dataset(
        model=model,
        loader=loader,
        device=device,
        output_stride=stride,
        run_tiling=use_tiling,
        forward_kwargs={"uniform_reliability": uniform_reliability},
        extra_sample_callback=None if is_direct_no_reg else sample_callback,
        enforce_gt_consistency=True,
        density_bins=density_bins,
        use_tta=use_tta,
        eval_localization=bool(args.eval_localization or eval_cfg.get("eval_localization", False)),
        tile_blend_mode=tile_blend,
    )

    corrs = compute_reliability_correlations(diag_rows, scale_map=scale_map)
    summary.update(corrs)

    calib = compute_uncertainty_calibration_bins(diag_rows, scale_map=scale_map)
    summary["calibration"] = calib

    disp_min = float(model.cfg.dispersion_min)
    disp_max = float(model.cfg.dispersion_max)
    sat = compute_dispersion_saturation(diag_rows, disp_min=disp_min, disp_max=disp_max)
    summary.update(sat)

    nb_cov = compute_nb_interval_coverage(diag_rows, scale_map=scale_map)
    summary["nb_interval_coverage"] = nb_cov
    summary.update(nb_cov)

    if traj_rows:
        traj_summary: dict[str, float] = {}
        for k in traj_rows[0].keys():
            vals = [tr[k] for tr in traj_rows if k in tr]
            traj_summary[k] = float(np.mean(vals)) if vals else 0.0
        summary["solver_trajectory"] = traj_summary
        summary["solver_help_fraction"] = traj_summary.get("solver_help_fraction", 0.0)
        summary["solver_harm_fraction"] = traj_summary.get("solver_harm_fraction", 0.0)
        summary["energy_monotonic_fraction"] = traj_summary.get("energy_monotonic_fraction", 1.0)
        for t in range(3):
            if f"mae_reg_y{t}" in traj_summary:
                summary[f"mae_reg_y{t}"] = traj_summary[f"mae_reg_y{t}"]

    if rows and "ae_y0" in rows[0]:
        summary["mae_y0"] = float(np.mean([r["ae_y0"] for r in rows]))
        summary["mae_y1"] = float(np.mean([r["ae_y1"] for r in rows]))
        summary["mae_y2"] = float(np.mean([r["ae_y2"] for r in rows]))

    # Weight distribution statistics
    weights = np.array([r["weight"] for r in diag_rows]) if diag_rows else np.array([1.0])
    solver_weights = (
        np.array([r.get("solver_weight", r["weight"]) for r in diag_rows])
        if diag_rows else np.array([1.0])
    )

    summary["weight_mean"] = float(np.mean(weights))
    summary["weight_std"] = float(np.std(weights))
    summary["weight_min"] = float(np.min(weights))
    summary["weight_max"] = float(np.max(weights))
    summary["solver_weight_mean"] = float(np.mean(solver_weights))
    summary["solver_weight_std"] = float(np.std(solver_weights))
    eval_commit, eval_dirty = get_git_info()
    resolved_cfg_file = ckpt_path.parent / "resolved_config.yaml"
    if resolved_cfg_file.exists():
        cfg_sha = compute_file_sha256(resolved_cfg_file)
    else:
        cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()

    summary["provenance"] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "evaluation_commit": eval_commit,
        "git_dirty": eval_dirty,
        "training_commit": str(ckpt.get("git_commit", ckpt.get("provenance", {}).get("git_commit", "unknown"))),
        "training_git_dirty": ckpt.get("git_dirty", ckpt.get("provenance", {}).get("git_dirty")),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": compute_file_sha256(ckpt_path),
        "manifest_path": str(dataset.manifest),
        "manifest_sha256": compute_file_sha256(dataset.manifest),
        "resolved_config_sha256": cfg_sha,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "mode": mode_tag,
        "tiling": use_tiling,
    }

    save_evaluation_artifacts(out_dir, rows, summary)

    # Save reliability_diagnostics.csv
    if diag_rows:
        with open(out_dir / "reliability_diagnostics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
            writer.writeheader()
            writer.writerows(diag_rows)

    print("\nEvaluation Results:")
    print(
        f"  MAE: {summary['MAE']:.2f} | RMSE: {summary['RMSE']:.2f} | "
        f"NAE: {summary['NAE']:.3f} | Bias: {summary['Bias']:+.2f}"
    )
    if "mae_y0" in summary:
        print(
            f"  Iterates Full-Image MAE: Y0={summary['mae_y0']:.2f} -> "
            f"Y1={summary['mae_y1']:.2f} -> Y2={summary['mae_y2']:.2f}"
        )
    lo, hi = density_bins
    if summary.get("n_zero", 0) > 0:
        print(f"  Zero-Scene MAE (gt==0): {summary['mae_zero']:.3f} (n={summary['n_zero']})")
    print(f"  Sparse MAE (<={lo:g}): {summary['mae_sparse']:.2f} (n={summary['n_sparse']})")
    print(f"  Moderate MAE ({lo:g}-{hi:g}): {summary['mae_moderate']:.2f} (n={summary['n_moderate']})")
    print(f"  Dense MAE (>{hi:g}): {summary['mae_dense']:.2f} (n={summary['n_dense']})")
    if "loc_F1@4" in summary:
        print(
            f"  Point Localization: F1@4px={summary['loc_F1@4']:.3f} "
            f"(P={summary['loc_Precision@4']:.3f}, R={summary['loc_Recall@4']:.3f}) | "
            f"F1@8px={summary['loc_F1@8']:.3f} (P={summary['loc_Precision@8']:.3f}, R={summary['loc_Recall@8']:.3f})"
        )
    if "pearson_rate_var_error" in summary:
        print(f"  Pearson(var, err): {summary['pearson_rate_var_error']:.4f}")
        print(f"  Spearman(var, err): {summary['spearman_rate_var_error']:.4f}")
        print(f"  Spearman(weight, err): {summary['spearman_weight_error']:.4f}")
    if "coverage_95" in summary:
        cov_info = (
            f"50%={summary['coverage_50']:.1%} (gap: {summary['calib_gap_50']:+.1%}), "
            f"80%={summary['coverage_80']:.1%} (gap: {summary['calib_gap_80']:+.1%}), "
            f"95%={summary['coverage_95']:.1%} (gap: {summary['calib_gap_95']:+.1%})"
        )
        print(f"  Coverage: {cov_info}")
    print(f"Saved artifacts to {out_dir}\n")


if __name__ == "__main__":
    main()
