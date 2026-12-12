#!/usr/bin/env python3
"""Fit frozen C4/L4/P4 1x1 linear probes and evaluate held-out 64x64 patch counts."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rmr_core.data import CrowdManifestDataset, collate_eval
from rmr_v3.eval import load_model_from_ckpt


_PATCH_BINS = ("0", "1-25", "26-50", "51-100", ">100")


def _point_count_grid(points: torch.Tensor, height: int, width: int, device: torch.device) -> torch.Tensor:
    grid = torch.zeros((height, width), dtype=torch.float32, device=device)
    if points.numel() == 0:
        return grid
    points = points.to(device=device, dtype=torch.float32).reshape(-1, 2)
    xs = torch.floor(points[:, 0] / 4.0).long().clamp(0, width - 1)
    ys = torch.floor(points[:, 1] / 4.0).long().clamp(0, height - 1)
    grid.view(-1).scatter_add_(0, ys * width + xs, torch.ones_like(xs, dtype=grid.dtype))
    return grid


def _patch_design(
    feature: torch.Tensor, target: torch.Tensor, patch_px: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cells = patch_px // 4
    height, width = feature.shape[-2:]
    pad_h = (-height) % cells
    pad_w = (-width) % cells
    feature_pad = F.pad(feature, (0, pad_w, 0, pad_h))
    target_pad = F.pad(target, (0, pad_w, 0, pad_h))
    valid_pad = F.pad(torch.ones_like(target), (0, pad_w, 0, pad_h))
    patch_features = feature_pad.reshape(
        feature.shape[0], -1, cells, feature_pad.shape[-1] // cells, cells
    ).sum(dim=(2, 4))
    patch_area = valid_pad.reshape(
        1, -1, cells, valid_pad.shape[-1] // cells, cells
    ).sum(dim=(2, 4)).squeeze(0)
    patch_counts = target_pad.reshape(
        -1, cells, target_pad.shape[-1] // cells, cells
    ).sum(dim=(1, 3))
    patch_means = patch_features / patch_area.unsqueeze(0).clamp_min(1.0)
    design = patch_means.permute(1, 2, 0).reshape(-1, feature.shape[0])
    labels = (patch_counts / patch_area.clamp_min(1.0)).reshape(-1)
    return design, labels, patch_counts.reshape(-1), patch_area.reshape(-1)


def _patch_bin(count: float) -> str:
    if count <= 0:
        return "0"
    if count <= 25:
        return "1-25"
    if count <= 50:
        return "26-50"
    if count <= 100:
        return "51-100"
    return ">100"


def _metrics(rows: list[dict[str, float]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "nae": None}
    errors = np.asarray([row["pred"] - row["gt"] for row in rows], dtype=np.float64)
    gt = np.asarray([row["gt"] for row in rows], dtype=np.float64)
    nonzero = gt > 0
    return {
        "n": int(len(rows)),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "bias": float(errors.mean()),
        "nae": float((np.abs(errors[nonzero]) / gt[nonzero]).mean()) if nonzero.any() else None,
    }


def _fit_group_balanced_ridge(
    sums_x: dict[str, torch.Tensor],
    sums_xx: dict[str, torch.Tensor],
    sums_xy: dict[str, torch.Tensor],
    sums_y: dict[str, torch.Tensor],
    counts: dict[str, int],
    ridge: float,
) -> tuple[torch.Tensor, float, torch.Tensor, dict[str, int], float]:
    active = [name for name in _PATCH_BINS if counts[name] > 0]
    if not active:
        raise RuntimeError("No training patches were collected for the P4 probe.")
    mean_x = torch.stack([sums_x[name] / counts[name] for name in active]).mean(dim=0)
    mean_y = torch.stack([sums_y[name] / counts[name] for name in active]).mean()
    mean_xx = torch.stack([sums_xx[name] / counts[name] for name in active]).mean(dim=0)
    mean_xy = torch.stack([sums_xy[name] / counts[name] for name in active]).mean(dim=0)
    covariance = mean_xx - torch.outer(mean_x, mean_x)
    covariance_y = mean_xy - mean_x * mean_y
    scale = covariance.diag().clamp_min(1e-12).sqrt()
    standardized_covariance = covariance / scale[:, None] / scale[None, :]
    standardized_covariance_y = covariance_y / scale
    penalty = ridge * standardized_covariance.diag().mean().clamp_min(1e-12)
    standardized_covariance = standardized_covariance + torch.eye(
        standardized_covariance.shape[0], dtype=standardized_covariance.dtype, device=standardized_covariance.device
    ) * penalty
    standardized_weights = torch.linalg.solve(standardized_covariance, standardized_covariance_y)
    weights = standardized_weights / scale
    bias = float((mean_y - torch.dot(weights, mean_x)).item())
    return weights.float(), bias, scale.float(), {name: counts[name] for name in _PATCH_BINS}, float(penalty.item())


def _make_loader(
    manifest: str,
    norm_mode: str,
    data_cfg: dict[str, Any],
    args: argparse.Namespace,
) -> DataLoader:
    dataset = CrowdManifestDataset(
        manifest,
        train=False,
        output_stride=2,
        data_root=data_cfg.get("data_root", "data"),
        max_size=args.max_size,
        norm_mode=norm_mode,
    )
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=collate_eval)


@torch.inference_mode()
def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    model, uniform_reliability, resolved_cfg, _ = load_model_from_ckpt(
        Path(args.checkpoint), device=device, use_ema=True
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    m_cfg = resolved_cfg.get("model", {})
    d_cfg = resolved_cfg.get("data", {})
    if not m_cfg.get("subpixel_stride2", False) or model.region_head is not None or model.cfg.enable_solver:
        raise ValueError("Feature probing expects a direct subpixel checkpoint without regional solver modules.")
    norm_mode = CrowdManifestDataset.resolve_norm(
        m_cfg.get("backbone_name", m_cfg.get("backbone")), d_cfg.get("norm_mode", "auto")
    )
    train_loader = _make_loader(args.train_manifest, norm_mode, d_cfg, args)
    eval_loader = _make_loader(args.eval_manifest, norm_mode, d_cfg, args)
    captured: dict[str, Any] = {}
    if args.feature_tap == "p4":
        handle = model.fusion.register_forward_hook(
            lambda _module, _inputs, output: captured.__setitem__("feature", output[0])
        )
    elif args.feature_tap == "l4":
        if not hasattr(model.fusion, "lat4"):
            raise ValueError(f"Neck '{m_cfg.get('neck_type')}' does not expose a lat4 projection.")
        handle = model.fusion.lat4.register_forward_hook(
            lambda _module, _inputs, output: captured.__setitem__("feature", output)
        )
    else:
        handle = model.encoder.register_forward_hook(
            lambda _module, _inputs, output: captured.__setitem__("feature", output[0])
        )

    feature_channels = (
        int(model.cfg.feature_width) if args.feature_tap in ("l4", "p4")
        else int(model.encoder.out_channels[0])
    )
    dimension = feature_channels
    sums_x = {name: torch.zeros(dimension, dtype=torch.float64, device=device) for name in _PATCH_BINS}
    sums_xx = {
        name: torch.zeros((dimension, dimension), dtype=torch.float64, device=device) for name in _PATCH_BINS
    }
    sums_xy = {name: torch.zeros(dimension, dtype=torch.float64, device=device) for name in _PATCH_BINS}
    sums_y = {name: torch.zeros((), dtype=torch.float64, device=device) for name in _PATCH_BINS}
    counts = {name: 0 for name in _PATCH_BINS}
    train_images = 0
    for index, batch in enumerate(train_loader):
        if args.max_train_images > 0 and index >= args.max_train_images:
            break
        sample = batch[0]
        captured.clear()
        model(sample["image"].unsqueeze(0).to(device), uniform_reliability=uniform_reliability, solver_strength=0.0)
        feature = captured["feature"][0].float()
        target = _point_count_grid(sample["points"], feature.shape[-2], feature.shape[-1], device)
        design, labels, patch_counts, _ = _patch_design(feature, target, args.patch_px)
        design = design.to(torch.float64)
        labels = labels.to(torch.float64)
        bins = torch.tensor(
            [0 if c <= 0 else 1 if c <= 25 else 2 if c <= 50 else 3 if c <= 100 else 4
             for c in patch_counts.tolist()],
            dtype=torch.long,
            device=device,
        )
        for bin_index, name in enumerate(_PATCH_BINS):
            mask = bins == bin_index
            if not mask.any():
                continue
            x = design[mask]
            y = labels[mask]
            sums_x[name] += x.sum(dim=0)
            sums_xx[name] += x.transpose(0, 1) @ x
            sums_xy[name] += x.transpose(0, 1) @ y
            sums_y[name] += y.sum()
            counts[name] += int(mask.sum().item())
        train_images += 1
    if train_images == 0:
        handle.remove()
        raise RuntimeError("No training images were processed for the P4 probe.")
    weights, bias, feature_scale, train_patch_counts, penalty = _fit_group_balanced_ridge(
        sums_x, sums_xx, sums_xy, sums_y, counts, args.ridge
    )

    raw_patch_groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    clipped_patch_groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    image_rows: list[dict[str, Any]] = []
    probe_weights = weights.to(device)
    eval_images_seen = 0
    for index, batch in enumerate(eval_loader):
        sample = batch[0]
        image_id = str(sample.get("id", index))
        if args.eval_image_id is not None:
            if image_id != args.eval_image_id:
                continue
        elif args.max_eval_images > 0 and eval_images_seen >= args.max_eval_images:
            break
        eval_images_seen += 1
        captured.clear()
        model(sample["image"].unsqueeze(0).to(device), uniform_reliability=uniform_reliability, solver_strength=0.0)
        feature = captured["feature"][0].float()
        target = _point_count_grid(sample["points"], feature.shape[-2], feature.shape[-1], device)
        raw_map = torch.einsum("chw,c->hw", feature, probe_weights) + bias
        clipped_map = raw_map.clamp_min(0.0)
        raw_design, _, patch_counts, patch_area = _patch_design(feature, target, args.patch_px)
        raw_patch = (raw_design @ probe_weights + bias) * patch_area
        cells = args.patch_px // 4
        pad_h = (-feature.shape[-2]) % cells
        pad_w = (-feature.shape[-1]) % cells
        clipped_pad = F.pad(clipped_map, (0, pad_w, 0, pad_h))
        clipped_patch = clipped_pad.reshape(
            -1, cells, clipped_pad.shape[-1] // cells, cells
        ).sum(dim=(1, 3)).reshape(-1)
        for patch_index, gt_count in enumerate(patch_counts.tolist()):
            name = _patch_bin(float(gt_count))
            raw_patch_groups[name].append({"gt": float(gt_count), "pred": float(raw_patch[patch_index].item())})
            clipped_patch_groups[name].append({
                "gt": float(gt_count),
                "pred": float(clipped_patch[patch_index].item()),
            })
        image_rows.append({
            "id": image_id,
            "gt": float(target.sum().item()),
            "pred_raw": float(raw_map.sum().item()),
            "pred_nonnegative": float(clipped_map.sum().item()),
            "negative_cell_fraction": float((raw_map < 0).float().mean().item()),
        })
    handle.remove()
    if not image_rows:
        if args.eval_image_id is not None:
            raise ValueError(
                f"Evaluation image id {args.eval_image_id!r} was not found in "
                f"{args.eval_manifest}."
            )
        raise RuntimeError("No evaluation samples were processed by the P4 probe.")

    report = {
        "checkpoint": str(args.checkpoint),
        "train_manifest": str(args.train_manifest),
        "eval_manifest": str(args.eval_manifest),
        "dataset": args.dataset,
        "target_eval_image_id": args.eval_image_id,
        "feature_tap": args.feature_tap,
        "device": str(device),
        "head_type": m_cfg.get("head_type"),
        "checkpoint_model_weights_updated": False,
        "probe": {
            "type": f"single 1x1 linear map on frozen {args.feature_tap.upper()}; ridge fitted to 64x64 patch-average density",
            "feature_location": {
                "c4": "Backbone output at stride 4, before neck.",
                "l4": "Neck lat4 1x1 lateral projection, before top-down P8-up addition.",
                "p4": "Final neck output after top-down fusion and refinement.",
            }[args.feature_tap],
            "feature_channels": feature_channels,
            "ridge_relative_to_mean_covariance_diagonal": args.ridge,
            "ridge_penalty": penalty,
            "training_images": train_images,
            "training_patch_counts_by_density_bin": train_patch_counts,
            "density_bin_weighting": "Each non-empty GT patch-density bin contributes equal total weight.",
            "feature_standard_deviations": feature_scale.cpu().tolist(),
            "weights": weights.cpu().tolist(),
            "per_cell_bias": bias,
        },
        "eval_images": len(image_rows),
        "image_count_metrics": {
            "raw_linear_output": _metrics([
                {"gt": row["gt"], "pred": row["pred_raw"]} for row in image_rows
            ]),
            "nonnegative_cell_output": _metrics([
                {"gt": row["gt"], "pred": row["pred_nonnegative"]} for row in image_rows
            ]),
        },
        "patch_px64": {
            "density_bins": {
                name: {
                    "raw_linear_output": _metrics(raw_patch_groups[name]),
                    "nonnegative_cell_output": _metrics(clipped_patch_groups[name]),
                }
                for name in _PATCH_BINS
            },
            "all_patches": {
                "raw_linear_output": _metrics([x for group in raw_patch_groups.values() for x in group]),
                "nonnegative_cell_output": _metrics([x for group in clipped_patch_groups.values() for x in group]),
            },
        },
        "predictions": image_rows,
        "definitions": {
            "patch_gt": "Exact point counts binned to stride-4 cells; non-overlapping 64x64-pixel patches.",
            "probe_fit": f"Frozen {args.feature_tap.upper()} features only. A linear 1x1 map is fitted on training images using equal aggregate loss weight per non-empty density bin.",
            "interpretation": f"A supervised diagnostic of {args.feature_tap.upper()} feature sufficiency, not a replacement model or causal intervention.",
        },
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = output_path.with_suffix(".predictions.csv")
    fields = sorted({key for row in image_rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(image_rows)
    report["predictions_csv"] = str(csv_path)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "dataset": args.dataset,
        "feature_tap": args.feature_tap,
        "head_type": report["head_type"],
        "training_images": train_images,
        "training_patch_counts_by_density_bin": train_patch_counts,
        "eval_images": len(image_rows),
        "image_count_metrics": report["image_count_metrics"],
        "patch_gt_over_100": report["patch_px64"]["density_bins"][">100"],
        "report_json": str(output_path),
        "predictions_csv": str(csv_path),
    }, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--eval-manifest", required=True)
    parser.add_argument("--dataset", choices=("nwpu", "jhu"), required=True)
    parser.add_argument("--feature-tap", choices=("c4", "l4", "p4"), default="p4")
    parser.add_argument(
        "--eval-image-id",
        help="Evaluate only this image id from the evaluation manifest after fitting on train.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--patch-px", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-train-images", type=int, default=0, help="0 uses the full training manifest")
    parser.add_argument("--max-eval-images", type=int, default=0, help="0 uses the full evaluation manifest")
    parser.add_argument("--ridge", type=float, default=1e-3)
    args = parser.parse_args()
    if args.patch_px <= 0 or args.patch_px % 4:
        parser.error("--patch-px must be a positive multiple of stride 4.")
    if args.ridge <= 0:
        parser.error("--ridge must be positive.")
    run_probe(args)


if __name__ == "__main__":
    main()
