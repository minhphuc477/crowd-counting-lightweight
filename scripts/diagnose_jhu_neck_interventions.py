#!/usr/bin/env python3
"""Run fixed-checkpoint JHU interventions on the final L4 + P8-up fusion."""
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

_MODES = ("baseline", "alpha_0.5", "l4_high_frequency")


class ErrorAccumulator:
    def __init__(self) -> None:
        self.n = 0
        self.abs_error = 0.0
        self.squared_error = 0.0
        self.bias = 0.0
        self.nae = 0.0
        self.nae_n = 0

    def add(self, gt: float, pred: float) -> None:
        error = pred - gt
        self.n += 1
        self.abs_error += abs(error)
        self.squared_error += error * error
        self.bias += error
        if gt > 0.0:
            self.nae += abs(error) / gt
            self.nae_n += 1

    def summary(self) -> dict[str, float | int | None]:
        if self.n == 0:
            return {"n": 0, "mae": None, "rmse": None, "bias": None, "nae": None}
        return {
            "n": self.n,
            "mae": self.abs_error / self.n,
            "rmse": float(np.sqrt(self.squared_error / self.n)),
            "bias": self.bias / self.n,
            "nae": self.nae / self.nae_n if self.nae_n else None,
        }


class FusionIntervention:
    def __init__(self, fusion: torch.nn.Module) -> None:
        required = ("lat4", "ref8", "ref4")
        if any(not hasattr(fusion, name) for name in required):
            raise TypeError(
                "This intervention requires the additive FPN exposing lat4, ref8, and ref4."
            )
        self.fusion = fusion
        self.mode = "baseline"
        self.l4: torch.Tensor | None = None
        self.p8: torch.Tensor | None = None
        self.handles = [
            fusion.lat4.register_forward_hook(self._save_l4),
            fusion.ref8.register_forward_hook(self._save_p8),
            fusion.ref4.register_forward_pre_hook(self._intervene),
        ]

    def _save_l4(self, _module: torch.nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        self.l4 = output

    def _save_p8(self, _module: torch.nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        self.p8 = output

    def _intervene(self, _module: torch.nn.Module, inputs: tuple) -> tuple | None:
        if self.mode == "baseline":
            return None
        if self.l4 is None or self.p8 is None:
            raise RuntimeError("Missing L4/P8 features at the final fusion.")
        p8_up = F.interpolate(self.p8, size=self.l4.shape[-2:], mode="bilinear", align_corners=False)
        if self.mode == "alpha_0.5":
            fused = self.l4 + 0.5 * p8_up
        elif self.mode == "l4_high_frequency":
            low_frequency = F.avg_pool2d(
                self.l4, kernel_size=3, stride=1, padding=1, count_include_pad=False
            )
            fused = inputs[0] + (self.l4 - low_frequency)
        else:
            raise ValueError(f"Unknown intervention mode: {self.mode}")
        return (fused, *inputs[1:])

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def _read_attributes(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"JHU image_labels.txt not found: {path}")
    result: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 5:
                continue
            image_key = Path(parts[0]).stem
            if image_key in result:
                raise ValueError(f"Duplicate JHU image key in labels: {image_key}")
            distractor_code = int(parts[4])
            if distractor_code not in (0, 1):
                raise ValueError(f"Invalid distractor code for {image_key}: {distractor_code}")
            result[image_key] = {
                "gt": int(parts[1]),
                "distractor": "distractor" if distractor_code else "normal",
            }
    return result


def _patch_sums(density: torch.Tensor, cells_per_patch: int) -> torch.Tensor:
    height, width = density.shape
    pad_h = (-height) % cells_per_patch
    pad_w = (-width) % cells_per_patch
    padded = F.pad(density, (0, pad_w, 0, pad_h))
    return padded.reshape(
        padded.shape[0] // cells_per_patch,
        cells_per_patch,
        padded.shape[1] // cells_per_patch,
        cells_per_patch,
    ).sum(dim=(1, 3))


def _patch_bin(gt: float) -> str:
    if gt == 0.0:
        return "0"
    if gt <= 25.0:
        return "1-25"
    if gt <= 50.0:
        return "26-50"
    if gt <= 100.0:
        return "51-100"
    return ">100"


def _ground_truth_cells(
    points: torch.Tensor, height: int, width: int, device: torch.device
) -> torch.Tensor:
    grid = torch.zeros((1, 1, height, width), dtype=torch.float32, device=device)
    if points.numel() == 0:
        return grid
    coords = points.to(device=device, dtype=torch.float32).reshape(-1, 2)
    xs = torch.floor(coords[:, 0] / 4.0).long()
    ys = torch.floor(coords[:, 1] / 4.0).long()
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    grid.view(-1).scatter_add_(0, ys[valid] * width + xs[valid], torch.ones_like(xs[valid], dtype=grid.dtype))
    return grid


def _new_mode_state() -> dict[str, Any]:
    return {
        "image_metrics": defaultdict(ErrorAccumulator),
        "patch_metrics": defaultdict(ErrorAccumulator),
        "bgl": defaultdict(lambda: [0, 0]),
        "fusion": defaultdict(list),
    }


def _bgl_for_groups(
    mode_state: dict[str, Any],
    support_logit: torch.Tensor | None,
    points: torch.Tensor,
    groups: tuple[str, ...],
) -> dict[str, tuple[int, int]]:
    result: dict[str, tuple[int, int]] = {}
    if support_logit is None:
        return result
    h, w = support_logit.shape[-2:]
    gt_cells = _ground_truth_cells(points, h, w, support_logit.device)
    bg = gt_cells == 0.0
    opened = torch.sigmoid(support_logit) >= 0.5
    bg_count = int(bg.sum().item())
    opened_bg = int((bg & opened).sum().item())
    for group in groups:
        mode_state["bgl"][group][0] += opened_bg
        mode_state["bgl"][group][1] += bg_count
        result[group] = (opened_bg, bg_count)
    return result


def _finalize_mode(state: dict[str, Any]) -> dict[str, Any]:
    bgl = {}
    for group, (opened, total) in state["bgl"].items():
        bgl[group] = {
            "opened_background_cells": opened,
            "background_cells": total,
            "BGL_at_0.5": opened / total if total else None,
        }
    fusion = {}
    for name, values in state["fusion"].items():
        fusion[name] = float(np.mean(values)) if values else None
    return {
        "image_metrics": {name: acc.summary() for name, acc in state["image_metrics"].items()},
        "patch_64px_metrics": {name: acc.summary() for name, acc in state["patch_metrics"].items()},
        "BGL": bgl,
        "fusion": fusion,
    }


@torch.inference_mode()
def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    model, uniform_reliability, cfg, _ = load_model_from_ckpt(
        Path(args.checkpoint), device=device, use_ema=True
    )
    m_cfg = cfg.get("model", {})
    d_cfg = cfg.get("data", {})
    if not m_cfg.get("subpixel_stride2", False) or model.region_head is not None or model.cfg.enable_solver:
        raise ValueError("Expected a direct stride-2 DSIMR checkpoint without solver or regional head.")
    if not getattr(model.fine_head, "dsimr_mode", False):
        raise ValueError("The checkpoint does not use the DSIMR support gate.")

    attrs = _read_attributes(Path(args.labels))
    stride = 2
    norm_mode = CrowdManifestDataset.resolve_norm(
        m_cfg.get("backbone_name", m_cfg.get("backbone")), d_cfg.get("norm_mode", "auto")
    )
    dataset = CrowdManifestDataset(
        args.manifest,
        train=False,
        output_stride=stride,
        data_root=d_cfg.get("data_root", "data"),
        max_size=args.max_size,
        norm_mode=norm_mode,
    )
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=collate_eval
    )

    intervention = FusionIntervention(model.fusion)
    states = {mode: _new_mode_state() for mode in _MODES}
    prediction_rows: list[dict[str, Any]] = []
    try:
        for index, batch in enumerate(loader):
            if args.max_samples > 0 and index >= args.max_samples:
                break
            sample = batch[0]
            image_id = str(sample.get("id", index))
            image_key = Path(sample["path"]).stem
            if image_key not in attrs:
                raise KeyError(f"No attribute row found for JHU image {image_key}.")
            sample_attrs = attrs[image_key]
            points = sample["points"]
            target = sample["target_y"].to(device)
            gt = float(target.sum().item())
            expected_gt = float(sample_attrs["gt"])
            if abs(gt - expected_gt) > 1e-3:
                raise ValueError(
                    f"GT mismatch for {image_id}: manifest={gt}, reference={expected_gt}."
                )
            if sample_attrs.get("distractor", "").strip().lower() not in ("normal", "distractor"):
                raise ValueError(f"Invalid distractor metadata for {image_id}.")

            density_tier = "S1_1-50" if 0.0 < gt <= 50.0 else "other"
            is_distractor = sample_attrs["distractor"].strip().lower() == "distractor"
            groups = ["all"]
            if density_tier == "S1_1-50":
                groups.append("S1_1-50")
            if gt == 0.0:
                groups.append("S0_zero")
            if is_distractor:
                groups.append("distractor")

            for mode in _MODES:
                intervention.mode = mode
                intervention.l4 = None
                intervention.p8 = None
                out = model(
                    sample["image"].unsqueeze(0).to(device),
                    uniform_reliability=uniform_reliability,
                    solver_strength=0.0,
                )
                pred = float(out["y"].sum().item())
                state = states[mode]
                for group in groups:
                    state["image_metrics"][group].add(gt, pred)

                if intervention.l4 is None or intervention.p8 is None:
                    raise RuntimeError("The additive FPN did not expose L4/P8 features.")
                p8_up = F.interpolate(
                    intervention.p8,
                    size=intervention.l4.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                ratio = float(p8_up.std(unbiased=False).item() / max(intervention.l4.std(unbiased=False).item(), 1e-12))
                cosine = float(F.cosine_similarity(
                    intervention.l4.flatten(), p8_up.flatten(), dim=0
                ).item())
                state["fusion"]["std_p8_up_over_l4"].append(
                    ratio * (0.5 if mode == "alpha_0.5" else 1.0)
                )
                state["fusion"]["cosine_p8_up_l4"].append(cosine)

                bgl_rows = _bgl_for_groups(
                    state, out.get("support_logit"), points, tuple(groups)
                )
                pred_map = out["y"][0, 0]
                target_map = target[0] if target.ndim == 3 else target[0, 0]
                pred_patches = _patch_sums(pred_map, 32).flatten()
                gt_patches = _patch_sums(target_map, 32).flatten()
                for patch_gt, patch_pred in zip(gt_patches.tolist(), pred_patches.tolist()):
                    state["patch_metrics"][_patch_bin(float(patch_gt))].add(
                        float(patch_gt), float(patch_pred)
                    )

                opened, total = bgl_rows.get("all", (0, 0))
                prediction_rows.append({
                    "id": image_id,
                    "mode": mode,
                    "gt": gt,
                    "pred": pred,
                    "bias": pred - gt,
                    "abs_error": abs(pred - gt),
                    "density_tier": density_tier,
                    "distractor": sample_attrs["distractor"],
                    "BGL_opened_background_cells": opened,
                    "BGL_background_cells": total,
                })
    finally:
        intervention.close()

    report = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "labels": str(args.labels),
        "device": str(device),
        "images_evaluated": len({row["id"] for row in prediction_rows}),
        "ema_weights": True,
        "training_or_parameter_updates": False,
        "modes": {
            "baseline": "Unmodified checkpoint.",
            "alpha_0.5": "Replace the final fusion input with L4 + 0.5 * P8_up.",
            "l4_high_frequency": "Add L4 - AvgPool3x3(L4), count_include_pad=False, before ref4.",
        },
        "results": {mode: _finalize_mode(state) for mode, state in states.items()},
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = output.with_suffix(".predictions.csv")
    fields = list(prediction_rows[0]) if prediction_rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(prediction_rows)
    report["predictions_csv"] = str(csv_path)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "images_evaluated": report["images_evaluated"],
        "results": report["results"],
        "output_json": str(output),
        "predictions_csv": str(csv_path),
    }, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="data/jhu_test.jsonl")
    parser.add_argument("--labels", default="data/jhu_crowd_v2.0/test/image_labels.txt")
    parser.add_argument("--output-json", default="reports/jhu_causal_checks/interventions.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0, help="0 evaluates the full manifest.")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
