#!/usr/bin/env python3
"""Inference-only diagnostics for DSIMR crowd-counting checkpoints."""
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


def _read_manifest(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    with path.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    return items, {str(item.get("id", i)): item for i, item in enumerate(items)}


def _read_jhu_labels(path: Path) -> dict[str, dict[str, Any]]:
    attrs: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return attrs
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 5:
                attrs[Path(parts[0]).stem] = {
                    "count": int(parts[1]),
                    "scene": parts[2],
                    "weather": int(parts[3]),
                    "distractor": int(parts[4]),
                }
    return attrs


def _error_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "nae": None}
    errors = np.asarray([float(row["pred"]) - float(row["gt"]) for row in rows])
    gt = np.asarray([float(row["gt"]) for row in rows])
    nonzero = gt > 0
    return {
        "n": int(len(rows)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "bias": float(np.mean(errors)),
        "nae": float(np.mean(np.abs(errors[nonzero]) / gt[nonzero])) if np.any(nonzero) else None,
    }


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


def _density_tier(count: float, dataset: str) -> str:
    if count <= 0:
        return "S0_zero"
    if dataset == "nwpu":
        if count <= 100:
            return "S1_1-100"
        if count <= 500:
            return "S2_101-500"
    else:
        if count <= 50:
            return "S1_1-50"
        if count <= 500:
            return "S2_51-500"
    if count <= 2000:
        return "S3_501-2000"
    return "S4_over-2000"


def _gate_histogram(scores: torch.Tensor, positive: torch.Tensor, bins: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    score_np = scores.detach().float().cpu().numpy().reshape(-1).clip(0.0, 1.0)
    positive_np = positive.detach().cpu().numpy().astype(bool).reshape(-1)
    indices = np.minimum((score_np * bins).astype(np.int64), bins - 1)
    pos_hist = np.bincount(indices[positive_np], minlength=bins)
    neg_hist = np.bincount(indices[~positive_np], minlength=bins)
    return pos_hist, neg_hist


def _histogram_auc_ap(pos_hist: np.ndarray, neg_hist: np.ndarray) -> tuple[float | None, float | None]:
    n_pos, n_neg = int(pos_hist.sum()), int(neg_hist.sum())
    if not n_pos or not n_neg:
        return None, None
    tp = np.cumsum(pos_hist[::-1], dtype=np.float64)
    fp = np.cumsum(neg_hist[::-1], dtype=np.float64)
    tpr = np.concatenate(([0.0], tp / n_pos))
    fpr = np.concatenate(([0.0], fp / n_neg))
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    precision = tp / np.maximum(tp + fp, 1.0)
    ap = float(np.sum(precision * pos_hist[::-1] / n_pos))
    return auc, ap


def _grouped_metrics(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(key)
        if value is not None:
            groups[str(value)].append(row)
    return {name: _error_metrics(group) for name, group in sorted(groups.items())}


def _feature_separation(
    p4: torch.Tensor,
    gt4: torch.Tensor,
    sums: dict[str, torch.Tensor],
    squares: dict[str, torch.Tensor],
    counts: dict[str, int],
) -> None:
    feature = p4[0].float().permute(1, 2, 0).reshape(-1, p4.shape[1])
    labels = gt4[0, 0].reshape(-1) > 0
    if feature.shape[0] != labels.numel():
        size = min(feature.shape[0], labels.numel())
        feature, labels = feature[:size], labels[:size]
    for name, mask in (("foreground", labels), ("background", ~labels)):
        selected = feature[mask]
        if not selected.numel():
            continue
        sums[name] += selected.sum(dim=0).cpu()
        squares[name] += selected.square().sum(dim=0).cpu()
        counts[name] += int(selected.shape[0])


def _final_feature_separation(
    sums: dict[str, torch.Tensor], squares: dict[str, torch.Tensor], counts: dict[str, int]
) -> dict[str, Any]:
    if not counts["foreground"] or not counts["background"]:
        return {"foreground_cells": counts["foreground"], "background_cells": counts["background"]}
    means = {k: sums[k] / counts[k] for k in ("foreground", "background")}
    variances = {
        k: (squares[k] / counts[k] - means[k].square()).clamp_min(0.0)
        for k in ("foreground", "background")
    }
    pooled_std = torch.sqrt((variances["foreground"] + variances["background"]) * 0.5)
    d_prime = (means["foreground"] - means["background"]).norm() / pooled_std.square().mean().sqrt().clamp_min(1e-8)
    return {
        "foreground_cells": counts["foreground"],
        "background_cells": counts["background"],
        "mean_feature_cosine": float(F.cosine_similarity(means["foreground"], means["background"], dim=0).item()),
        "pooled_d_prime": float(d_prime.item()),
    }


def _add_patches(
    pred: torch.Tensor,
    target: torch.Tensor,
    patch_px: int,
    stride: int,
    patch_groups: dict[str, list[dict[str, float]]],
) -> None:
    cells = max(1, patch_px // stride)
    h = min(pred.shape[-2], target.shape[-2])
    w = min(pred.shape[-1], target.shape[-1])
    pred, target = pred[..., :h, :w], target[..., :h, :w]
    for top in range(0, h, cells):
        for left in range(0, w, cells):
            p = float(pred[..., top : top + cells, left : left + cells].sum().item())
            g = float(target[..., top : top + cells, left : left + cells].sum().item())
            patch_groups[_patch_bin(g)].append({"pred": p, "gt": g})


@torch.inference_mode()
def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    checkpoint = Path(args.checkpoint)
    manifest_path = Path(args.manifest)
    items, item_by_id = _read_manifest(manifest_path)
    model, uniform_reliability, resolved_cfg, _ = load_model_from_ckpt(
        checkpoint, device=device, use_ema=True
    )
    model.eval()
    m_cfg = resolved_cfg.get("model", {})
    d_cfg = resolved_cfg.get("data", {})
    if m_cfg.get("head_type") != "dsimr_subpixel" or not m_cfg.get("subpixel_stride2", False):
        raise ValueError("This audit requires a DSIMR subpixel checkpoint with output stride 2.")
    if model.region_head is not None or model.cfg.enable_solver:
        raise ValueError("This audit expects the direct DSIMR inference path (no regional head or solver).")

    labels_path = Path(args.jhu_labels) if args.jhu_labels else _REPO_ROOT / "data/jhu_crowd_v2.0/test/image_labels.txt"
    jhu_attrs = _read_jhu_labels(labels_path) if args.dataset == "jhu" else {}
    norm_mode = CrowdManifestDataset.resolve_norm(
        m_cfg.get("backbone_name", m_cfg.get("backbone")), d_cfg.get("norm_mode", "auto")
    )
    dataset = CrowdManifestDataset(
        manifest_path,
        train=False,
        output_stride=2,
        data_root=d_cfg.get("data_root", "data"),
        max_size=args.max_size,
        norm_mode=norm_mode,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_eval,
    )

    captured: dict[str, Any] = {}
    modules = {
        "features": model.encoder,
        "pyramid": model.fusion,
        "l4": model.fusion.lat4,
        "p8": model.fusion.ref8,
    }
    handles = [
        module.register_forward_hook(
            lambda _module, _inputs, output, name=name: captured.__setitem__(name, output)
        )
        for name, module in modules.items()
    ]

    rows: list[dict[str, Any]] = []
    patch_groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    pos_hist = np.zeros(4096, dtype=np.int64)
    neg_hist = np.zeros(4096, dtype=np.int64)
    gate_sums = {"foreground": 0.0, "background": 0.0}
    gate_counts = {"foreground": 0, "background": 0}
    gate_false_open = 0
    gate_false_suppressed = 0
    sparsity_count = 0
    density_cells = 0
    reconstruction_error = 0.0
    reconstruction_cells = 0
    fpn_stats: dict[str, list[float]] = defaultdict(list)
    feature_sums = {
        name: torch.zeros(model.cfg.feature_width)
        for name in ("foreground", "background")
    }
    feature_squares = {name: torch.zeros_like(value) for name, value in feature_sums.items()}
    feature_counts = {"foreground": 0, "background": 0}
    zero_counterfactual: list[dict[str, float]] = []
    for index, batch in enumerate(loader):
        if args.max_samples > 0 and index >= args.max_samples:
            break
        sample = batch[0]
        image = sample["image"].unsqueeze(0).to(device)
        target = sample["target_y"].to(device).float()
        if target.ndim == 2:
            target = target.unsqueeze(0)
        target = target.unsqueeze(0)
        captured.clear()
        output = model(image, uniform_reliability=uniform_reliability, solver_strength=0.0)
        pred = output["y"].float()
        support_logit = output.get("support_logit")
        if support_logit is None:
            raise RuntimeError("The checkpoint did not return DSIMR support logits.")
        gate = torch.sigmoid(support_logit.float())
        p4, p8 = captured["pyramid"][0], captured["p8"]
        l4 = captured["l4"]
        p8_up = F.interpolate(p8, size=l4.shape[-2:], mode="bilinear", align_corners=False)
        fpn_stats["l4_std"].append(float(l4.float().std(unbiased=False).item()))
        fpn_stats["p8_up_std"].append(float(p8_up.float().std(unbiased=False).item()))
        fpn_stats["p8_up_to_l4_std_ratio"].append(
            float((p8_up.float().std(unbiased=False) / l4.float().std(unbiased=False).clamp_min(1e-8)).item())
        )
        fpn_stats["p8_up_l4_cosine"].append(
            float(F.cosine_similarity(p8_up.float(), l4.float(), dim=1).mean().item())
        )

        h4, w4 = gate.shape[-2:]
        gt4 = F.max_pool2d(target, kernel_size=2, stride=2, ceil_mode=True) > 0
        gt4 = gt4[..., :h4, :w4]
        gate = gate[..., : gt4.shape[-2], : gt4.shape[-1]]
        positive = gt4.bool()
        pos_h, neg_h = _gate_histogram(gate, positive)
        pos_hist += pos_h
        neg_hist += neg_h
        gate_sums["foreground"] += float(gate[positive].sum().item())
        gate_sums["background"] += float(gate[~positive].sum().item())
        gate_counts["foreground"] += int(positive.sum().item())
        gate_counts["background"] += int((~positive).sum().item())
        gate_false_suppressed += int(((gate < 0.5) & positive).sum().item())
        gate_false_open += int(((gate >= 0.5) & ~positive).sum().item())
        _feature_separation(p4[..., : gt4.shape[-2], : gt4.shape[-1]], gt4, feature_sums, feature_squares, feature_counts)

        z_lambda = output.get("z0")
        if z_lambda is None:
            raise RuntimeError("The direct model output is missing z0 / rate logits.")
        head = model.fine_head
        p4_for_head = p4[..., : z_lambda.shape[-2], : z_lambda.shape[-1]]
        head_features = head.body[:-1](p4_for_head)
        allocation_logits = head.body[-1](head_features)
        allocation = 4.0 * F.softmax(allocation_logits.float(), dim=1)
        rate = head._activate_base(z_lambda.float(), scale_weights=None)
        gate_at_rate = torch.sigmoid(support_logit.float())
        common_h = min(rate.shape[-2], gate_at_rate.shape[-2], allocation.shape[-2])
        common_w = min(rate.shape[-1], gate_at_rate.shape[-1], allocation.shape[-1])
        rate = rate[..., :common_h, :common_w]
        gate_at_rate = gate_at_rate[..., :common_h, :common_w]
        allocation = allocation[..., :common_h, :common_w]
        pred_gate_on = head.pixel_shuffle(rate * gate_at_rate * allocation)
        pred_gate_off = head.pixel_shuffle(rate * allocation)
        h, w = pred.shape[-2:]
        pred_gate_on = pred_gate_on[..., :h, :w]
        pred_gate_off = pred_gate_off[..., :h, :w]
        target = target[..., :h, :w]
        pred = pred[..., :h, :w]
        reconstruction_error += float((pred_gate_on - pred).abs().sum().item())
        reconstruction_cells += int(pred.numel())
        gt_count = float(target.sum().item())
        pred_count = float(pred.sum().item())
        gate_off_count = float(pred_gate_off.sum().item())
        meta = item_by_id.get(str(sample.get("id", index)), {})
        row: dict[str, Any] = {
            "id": str(sample.get("id", index)),
            "gt": gt_count,
            "pred": pred_count,
            "abs_error": abs(pred_count - gt_count),
            "bias": pred_count - gt_count,
            "density_tier": _density_tier(gt_count, args.dataset),
            "count_3000_plus": "3000_plus" if gt_count >= 3000 else None,
        }
        if args.dataset == "nwpu":
            lum = meta.get("luminance")
            scene = meta.get("scene_type")
            row["luminance"] = f"L{lum}" if lum in (0, 1, 2) else None
            row["scene_type"] = "negative" if scene == 0 else ("outdoor" if scene == 1 else "indoor" if scene == 2 else None)
        else:
            label = jhu_attrs.get(Path(row["id"]).stem.replace("jhu_test_", ""), {})
            row["weather"] = {0: "clear", 1: "fog_haze", 2: "rain", 3: "snow"}.get(label.get("weather"))
            row["distractor"] = {0: "normal", 1: "distractor"}.get(label.get("distractor"))
            row["scene_type"] = label.get("scene")
        rows.append(row)
        _add_patches(pred, target, args.patch_px, 2, patch_groups)

        sparsity_count += int((pred < 0.001).sum().item())
        density_cells += int(pred.numel())
        if gt_count == 0:
            zero_counterfactual.append(
                {"pred_with_gate": pred_count, "pred_gate_forced_open": gate_off_count}
            )

    for handle in handles:
        handle.remove()
    if not rows:
        raise RuntimeError("No samples were evaluated.")
    auc, ap = _histogram_auc_ap(pos_hist, neg_hist)
    all_patch_rows = [patch for group in patch_groups.values() for patch in group]
    report = {
        "checkpoint": str(checkpoint),
        "manifest": str(manifest_path),
        "dataset": args.dataset,
        "samples": len(rows),
        "inference": {"device": str(device), "ema_weights": True, "training_or_parameter_updates": False},
        "image_metrics": _error_metrics(rows),
        "density_tiers": _grouped_metrics(rows, "density_tier"),
        "count_3000_plus": _grouped_metrics(
            [row for row in rows if row["count_3000_plus"]], "count_3000_plus"
        ),
        "luminance": _grouped_metrics(rows, "luminance") if args.dataset == "nwpu" else {},
        "scene_type": _grouped_metrics(rows, "scene_type"),
        "weather": _grouped_metrics(rows, "weather") if args.dataset == "jhu" else {},
        "distractor": _grouped_metrics(rows, "distractor") if args.dataset == "jhu" else {},
        "patch_64px": {
            "patch_size_px": args.patch_px,
            "density_bins": {name: _error_metrics(group) for name, group in sorted(patch_groups.items())},
            "all_patches": _error_metrics(all_patch_rows),
        },
        "dsimr_gate_stride4": {
            "auroc_histogram_approx": auc,
            "average_precision_histogram_approx": ap,
            "histogram_bins": 4096,
            "BGL_at_0.5": gate_false_open / max(gate_counts["background"], 1),
            "HSR_at_0.5": gate_false_suppressed / max(gate_counts["foreground"], 1),
            "mean_gate_foreground": gate_sums["foreground"] / max(gate_counts["foreground"], 1),
            "mean_gate_background": gate_sums["background"] / max(gate_counts["background"], 1),
            "foreground_cells": gate_counts["foreground"],
            "background_cells": gate_counts["background"],
        },
        "density_map": {
            "fraction_pixels_below_0.001": sparsity_count / max(density_cells, 1),
            "pixels": density_cells,
            "gate_on_reconstruction_mean_abs_error": reconstruction_error / max(reconstruction_cells, 1),
        },
        "gate_rate_counterfactual_zero_scenes": {
            "n": len(zero_counterfactual),
            "mean_pred_with_gate": float(np.mean([r["pred_with_gate"] for r in zero_counterfactual])) if zero_counterfactual else None,
            "mean_pred_gate_forced_open": float(np.mean([r["pred_gate_forced_open"] for r in zero_counterfactual])) if zero_counterfactual else None,
            "mean_mass_suppressed_by_gate": float(np.mean([r["pred_gate_forced_open"] - r["pred_with_gate"] for r in zero_counterfactual])) if zero_counterfactual else None,
        },
        "fpn_fusion": {
            name: {"mean": float(np.mean(values)), "std": float(np.std(values))}
            for name, values in sorted(fpn_stats.items())
        },
        "p4_fixed_feature_separation": _final_feature_separation(
            feature_sums, feature_squares, feature_counts
        ),
        "definitions": {
            "BGL_at_0.5": "Fraction of stride-4 GT-background cells with sigmoid(z_s) >= 0.5.",
            "HSR_at_0.5": "Fraction of stride-4 GT-foreground cells with sigmoid(z_s) < 0.5.",
            "patch_bins": "GT persons per non-overlapping patch: 0, 1-25, 26-50, 51-100, >100.",
            "P4_separation": "Frozen-feature class-mean cosine and pooled d-prime; no probe fitting.",
            "gate_counterfactual": "Same rate/allocation with gate forced to one; inference-only attribution, not causal proof.",
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_path.with_suffix(".predictions.csv")
    report["predictions_csv"] = str(csv_path)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    fields = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    console_summary = {
        key: report[key]
        for key in (
            "dataset",
            "samples",
            "image_metrics",
            "density_tiers",
            "count_3000_plus",
            "luminance",
            "weather",
            "distractor",
            "patch_64px",
            "dsimr_gate_stride4",
            "density_map",
            "gate_rate_counterfactual_zero_scenes",
            "fpn_fusion",
            "p4_fixed_feature_separation",
        )
        if key in report
    }
    console_summary["report_json"] = str(output_path)
    console_summary["predictions_csv"] = str(csv_path)
    print(json.dumps(console_summary, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dataset", choices=("nwpu", "jhu"), required=True)
    parser.add_argument("--output", required=True, help="Output JSON report path")
    parser.add_argument("--jhu-labels", default=None, help="JHU image_labels.txt path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--patch-px", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0, help="0 evaluates the full manifest")
    args = parser.parse_args()
    if args.patch_px <= 0 or args.patch_px % 2:
        parser.error("--patch-px must be a positive even number for stride-2 output.")
    run_audit(args)


if __name__ == "__main__":
    main()
