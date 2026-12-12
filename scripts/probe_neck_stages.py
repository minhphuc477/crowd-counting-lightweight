#!/usr/bin/env python3
"""Fit matched ridge probes at every lateral and final-refinement stage."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from probe_p4_density import (
    _PATCH_BINS,
    _fit_group_balanced_ridge,
    _make_loader,
    _patch_design,
    _point_count_grid,
)
from rmr_v3.eval import load_model_from_ckpt

_TAPS = (
    "c4",
    "lat4_conv",
    "lat4_gn",
    "l4",
    "sum_before_ref4",
    "ref4_dw",
    "ref4_gn1",
    "ref4_act1",
    "ref4_pw",
    "ref4_gn2",
    "ref4_residual_pre_act",
    "p4",
)

_TAP_LOCATIONS = {
    "c4": "Backbone output at stride 4, before neck.",
    "lat4_conv": "After lateral Conv1x1; before lateral GroupNorm.",
    "lat4_gn": "After lateral GroupNorm; before SiLU.",
    "l4": "After lateral Conv1x1, GroupNorm, and SiLU; before P8-up addition.",
    "sum_before_ref4": "Configured P4 fusion output before the final DSResidual; additive sum in the baseline.",
    "ref4_dw": "After final DSResidual depthwise 3x3 convolution.",
    "ref4_gn1": "After final DSResidual first GroupNorm; before first SiLU.",
    "ref4_act1": "After final DSResidual first SiLU.",
    "ref4_pw": "After final DSResidual pointwise 1x1 convolution.",
    "ref4_gn2": "After final DSResidual second GroupNorm.",
    "ref4_residual_pre_act": "After DSResidual skip addition; before final SiLU.",
    "p4": "Final neck P4 output after DSResidual.",
}
_SPATIAL_TAPS = ("c4", "sum_before_ref4", "p4")
_PROBE_TAPS = _TAPS + tuple(f"{tap}_3x3" for tap in _SPATIAL_TAPS)


def _probe_design(
    tap: str, feature: torch.Tensor, target: torch.Tensor, patch_px: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not tap.endswith("_3x3"):
        return _patch_design(feature, target, patch_px)
    height, width = feature.shape[-2:]
    padded = F.pad(feature, (1, 1, 1, 1))
    designs = []
    labels = counts = area = None
    for row in range(3):
        for column in range(3):
            shifted = padded[:, row : row + height, column : column + width]
            design, labels, counts, area = _patch_design(shifted, target, patch_px)
            designs.append(design)
    assert labels is not None and counts is not None and area is not None
    return torch.cat(designs, dim=1), labels, counts, area

_DATASETS = {
    "jhu": {
        "checkpoint": Path(
            "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/"
            "m1_jhu_plainfpn_dsimr_s42/best_val_mae.pt"
        ),
        "train_manifest": Path("data/jhu_train.jsonl"),
        "eval_manifest": Path("data/jhu_test.jsonl"),
    },
    "nwpu": {
        "checkpoint": Path(
            "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/"
            "m1_nwpu_hdc_dsimr_s42/best_val_mae.pt"
        ),
        "train_manifest": Path("data/nwpu_train.jsonl"),
        "eval_manifest": Path("data/nwpu_val.jsonl"),
    },
}


class MetricAccumulator:
    def __init__(self) -> None:
        self.n = 0
        self.abs_error = 0.0
        self.squared_error = 0.0
        self.bias = 0.0
        self.nae = 0.0
        self.nae_n = 0

    def add_summary(
        self, n: int, abs_error: float, squared_error: float, bias: float, nae: float, nae_n: int
    ) -> None:
        self.n += n
        self.abs_error += abs_error
        self.squared_error += squared_error
        self.bias += bias
        self.nae += nae
        self.nae_n += nae_n

    def summary(self) -> dict[str, float | int | None]:
        if not self.n:
            return {"n": 0, "mae": None, "rmse": None, "bias": None, "nae": None}
        return {
            "n": self.n,
            "mae": self.abs_error / self.n,
            "rmse": (self.squared_error / self.n) ** 0.5,
            "bias": self.bias / self.n,
            "nae": self.nae / self.nae_n if self.nae_n else None,
        }


def _patch_bin_indices(patch_counts: torch.Tensor) -> torch.Tensor:
    return torch.where(
        patch_counts <= 0,
        0,
        torch.where(
            patch_counts <= 25,
            1,
            torch.where(patch_counts <= 50, 2, torch.where(patch_counts <= 100, 3, 4)),
        ),
    )


def _grouped_stats(
    gt: torch.Tensor, pred: torch.Tensor, groups: torch.Tensor, group_count: int
) -> torch.Tensor:
    gt = gt.to(dtype=torch.float64).reshape(-1)
    error = pred.to(dtype=torch.float64).reshape(-1) - gt
    groups = groups.to(dtype=torch.long).reshape(-1)
    nonzero = gt > 0.0
    counts = torch.bincount(groups, minlength=group_count).to(dtype=torch.float64)
    abs_error = torch.zeros(group_count, dtype=torch.float64, device=gt.device).scatter_add_(
        0, groups, error.abs()
    )
    squared_error = torch.zeros_like(abs_error).scatter_add_(0, groups, error.square())
    bias = torch.zeros_like(abs_error).scatter_add_(0, groups, error)
    nae_terms = torch.where(nonzero, error.abs() / gt.clamp_min(torch.finfo(gt.dtype).tiny), 0.0)
    nae = torch.zeros_like(abs_error).scatter_add_(0, groups, nae_terms)
    nae_counts = torch.bincount(groups[nonzero], minlength=group_count).to(dtype=torch.float64)
    return torch.stack((counts, abs_error, squared_error, bias, nae, nae_counts), dim=1)


def _new_train_stats(channels: int, device: torch.device) -> dict[str, Any]:
    return {
        "sums_x": {
            name: torch.zeros(channels, dtype=torch.float64, device=device) for name in _PATCH_BINS
        },
        "sums_xx": {
            name: torch.zeros((channels, channels), dtype=torch.float64, device=device)
            for name in _PATCH_BINS
        },
        "sums_xy": {
            name: torch.zeros(channels, dtype=torch.float64, device=device) for name in _PATCH_BINS
        },
        "sums_y": {
            name: torch.zeros((), dtype=torch.float64, device=device) for name in _PATCH_BINS
        },
        "counts": {name: 0 for name in _PATCH_BINS},
    }


class StageProbeCollector:
    def __init__(self, model: torch.nn.Module, args: argparse.Namespace, device: torch.device):
        fusion = model.fusion
        if not all(hasattr(fusion, name) for name in ("lat4", "ref4")):
            raise TypeError("The selected neck must expose lat4 and ref4 modules.")
        if len(fusion.lat4) < 3 or not all(hasattr(fusion.ref4, name) for name in ("dw", "n1", "act", "pw", "n2")):
            raise TypeError("Expected Conv1x1-GN-SiLU lat4 and the standard DSResidual ref4.")

        self.model = model
        self.args = args
        self.device = device
        self.phase = "train"
        self.sample_id = ""
        self.points = torch.empty((0, 2))
        self.target: torch.Tensor | None = None
        self.current_bins: torch.Tensor | None = None
        self.current_bin_counts: list[int] | None = None
        self.act_calls = 0
        self.train_stats: dict[str, dict[str, Any]] = {}
        self.weights: dict[str, torch.Tensor] = {}
        self.biases: dict[str, float] = {}
        self.train_patch_counts: dict[str, dict[str, int]] = {}
        self.metrics: dict[str, dict[str, Any]] = {}
        self.prediction_rows: list[dict[str, Any]] = []
        self.handles = [
            model.encoder.register_forward_hook(self._capture_c4),
            fusion.lat4[0].register_forward_hook(self._capture("lat4_conv")),
            fusion.lat4[1].register_forward_hook(self._capture("lat4_gn")),
            fusion.lat4.register_forward_hook(self._capture("l4")),
            fusion.ref4.register_forward_pre_hook(self._capture_ref4_input),
            fusion.ref4.dw.register_forward_hook(self._capture("ref4_dw")),
            fusion.ref4.n1.register_forward_hook(self._capture("ref4_gn1")),
            fusion.ref4.act.register_forward_pre_hook(self._capture_ref4_act_input),
            fusion.ref4.act.register_forward_hook(self._capture_ref4_act_output),
            fusion.ref4.pw.register_forward_hook(self._capture("ref4_pw")),
            fusion.ref4.n2.register_forward_hook(self._capture("ref4_gn2")),
            fusion.ref4.register_forward_hook(self._capture("p4")),
        ]

    def set_sample(self, sample: dict[str, Any], phase: str) -> None:
        self.phase = phase
        self.sample_id = str(sample.get("id", ""))
        self.points = sample["points"]
        self.target = None
        self.current_bins = None
        self.current_bin_counts = None
        self.act_calls = 0

    def _capture_c4(self, _module: torch.nn.Module, _inputs: tuple, output: Any) -> None:
        self._record("c4", output[0])

    def _capture(self, tap: str):
        def hook(_module: torch.nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            self._record(tap, output)
        return hook

    def _capture_ref4_input(self, _module: torch.nn.Module, inputs: tuple) -> None:
        self._record("sum_before_ref4", inputs[0])

    def _capture_ref4_act_input(self, _module: torch.nn.Module, inputs: tuple) -> None:
        self.act_calls += 1
        if self.act_calls == 2:
            self._record("ref4_residual_pre_act", inputs[0])

    def _capture_ref4_act_output(
        self, _module: torch.nn.Module, _inputs: tuple, output: torch.Tensor
    ) -> None:
        if self.act_calls == 1:
            self._record("ref4_act1", output)

    def _record(self, tap: str, feature: torch.Tensor) -> None:
        feature = feature[0].float()
        if self.target is None:
            self.target = _point_count_grid(
                self.points, feature.shape[-2], feature.shape[-1], self.device
            )
        taps = (tap, f"{tap}_3x3") if tap in _SPATIAL_TAPS else (tap,)
        for probe_tap in taps:
            if self.phase == "train":
                self._accumulate_fit(probe_tap, feature, self.target)
            else:
                self._evaluate_tap(probe_tap, feature, self.target)

    def _accumulate_fit(self, tap: str, feature: torch.Tensor, target: torch.Tensor) -> None:
        design, labels, patch_counts, _ = _probe_design(
            tap, feature, target, self.args.patch_px
        )
        channels = design.shape[1]
        if tap not in self.train_stats:
            self.train_stats[tap] = _new_train_stats(channels, self.device)
        stats = self.train_stats[tap]
        if self.current_bins is None:
            self.current_bins = _patch_bin_indices(patch_counts)
            self.current_bin_counts = torch.bincount(
                self.current_bins, minlength=len(_PATCH_BINS)
            ).cpu().tolist()
        design = design.to(torch.float64)
        labels = labels.to(torch.float64)
        for index, name in enumerate(_PATCH_BINS):
            mask = self.current_bins == index
            x = design[mask]
            y = labels[mask]
            stats["sums_x"][name] += x.sum(dim=0)
            stats["sums_xx"][name] += x.transpose(0, 1) @ x
            stats["sums_xy"][name] += x.transpose(0, 1) @ y
            stats["sums_y"][name] += y.sum()
            stats["counts"][name] += int(self.current_bin_counts[index])

    def _evaluate_tap(self, tap: str, feature: torch.Tensor, target: torch.Tensor) -> None:
        weights = self.weights[tap]
        bias = self.biases[tap]
        if tap.endswith("_3x3"):
            channels = feature.shape[0]
            kernel = weights.reshape(3, 3, channels).permute(2, 0, 1).unsqueeze(0)
            raw_map = F.conv2d(feature.unsqueeze(0), kernel, padding=1)[0, 0] + bias
        else:
            raw_map = torch.einsum("chw,c->hw", feature, weights) + bias
        clipped_map = raw_map.clamp_min(0.0)
        design, _, patch_counts, patch_area = _probe_design(
            tap, feature, target, self.args.patch_px
        )
        if self.current_bins is None:
            self.current_bins = _patch_bin_indices(patch_counts)
        raw_patch = (design @ weights + bias) * patch_area
        cells = self.args.patch_px // 4
        pad_h = (-feature.shape[-2]) % cells
        pad_w = (-feature.shape[-1]) % cells
        clipped_pad = F.pad(clipped_map, (0, pad_w, 0, pad_h))
        clipped_patch = clipped_pad.reshape(
            -1, cells, clipped_pad.shape[-1] // cells, cells
        ).sum(dim=(1, 3)).reshape(-1)

        state = self.metrics[tap]
        gt_image = target.sum().reshape(1)
        raw_stats = _grouped_stats(patch_counts, raw_patch, self.current_bins, len(_PATCH_BINS))
        clipped_stats = _grouped_stats(
            patch_counts, clipped_patch, self.current_bins, len(_PATCH_BINS)
        )
        image_group = torch.zeros_like(gt_image, dtype=torch.long)
        image_raw_stats = _grouped_stats(
            gt_image, raw_map.sum().reshape(1), image_group, 1
        )
        image_clipped_stats = _grouped_stats(
            gt_image, clipped_map.sum().reshape(1), image_group, 1
        )
        metric_rows = torch.cat(
            (raw_stats, clipped_stats, image_raw_stats, image_clipped_stats), dim=0
        )
        values = torch.cat(
            (metric_rows.reshape(-1), raw_map.sum().reshape(1), clipped_map.sum().reshape(1))
        ).cpu().tolist()
        row_width = 6
        for index, name in enumerate(_PATCH_BINS):
            raw_values = values[index * row_width : (index + 1) * row_width]
            clipped_start = (len(_PATCH_BINS) + index) * row_width
            clipped_values = values[clipped_start : clipped_start + row_width]
            state["patch_raw"][name].add_summary(
                int(raw_values[0]), *raw_values[1:5], int(raw_values[5])
            )
            state["patch_nonnegative"][name].add_summary(
                int(clipped_values[0]), *clipped_values[1:5], int(clipped_values[5])
            )
        image_offset = len(_PATCH_BINS) * 2 * row_width
        raw_image = values[image_offset : image_offset + row_width]
        clipped_image = values[image_offset + row_width : image_offset + 2 * row_width]
        state["image_raw"].add_summary(
            int(raw_image[0]), *raw_image[1:5], int(raw_image[5])
        )
        state["image_nonnegative"].add_summary(
            int(clipped_image[0]), *clipped_image[1:5], int(clipped_image[5])
        )

        self.prediction_rows.append({
            "id": self.sample_id,
            "tap": tap,
            "gt": float(gt_image.item()),
            "pred_raw": values[-2],
            "pred_nonnegative": values[-1],
        })

    def fit(self) -> None:
        for tap in _PROBE_TAPS:
            stats = self.train_stats[tap]
            weights, bias, _scale, counts, penalty = _fit_group_balanced_ridge(
                stats["sums_x"],
                stats["sums_xx"],
                stats["sums_xy"],
                stats["sums_y"],
                stats["counts"],
                self.args.ridge,
            )
            self.weights[tap] = weights.to(self.device)
            self.biases[tap] = bias
            self.train_patch_counts[tap] = counts
            self.metrics[tap] = {
                "ridge_penalty": penalty,
                "image_raw": MetricAccumulator(),
                "image_nonnegative": MetricAccumulator(),
                "patch_raw": {name: MetricAccumulator() for name in _PATCH_BINS},
                "patch_nonnegative": {name: MetricAccumulator() for name in _PATCH_BINS},
            }

    def report(self, dataset: str, checkpoint: Path, train_manifest: Path, eval_manifest: Path) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for tap in _PROBE_TAPS:
            state = self.metrics[tap]
            results[tap] = {
                "feature_location": (
                    f"3x3 spatial window at {_TAP_LOCATIONS[tap.removesuffix('_3x3')]}"
                    if tap.endswith("_3x3")
                    else _TAP_LOCATIONS[tap]
                ),
                "feature_channels": int(
                    self.weights[tap].numel() // (9 if tap.endswith("_3x3") else 1)
                ),
                "probe_input_dimensions": int(self.weights[tap].numel()),
                "spatial_kernel": 3 if tap.endswith("_3x3") else 1,
                "ridge_penalty": state["ridge_penalty"],
                "training_patch_counts_by_density_bin": self.train_patch_counts[tap],
                "image_count_metrics": {
                    "raw_linear_output": state["image_raw"].summary(),
                    "nonnegative_cell_output": state["image_nonnegative"].summary(),
                },
                "patch_64px": {
                    "density_bins": {
                        name: {
                            "raw_linear_output": state["patch_raw"][name].summary(),
                            "nonnegative_cell_output": state["patch_nonnegative"][name].summary(),
                        }
                        for name in _PATCH_BINS
                    }
                },
            }
        return {
            "dataset": dataset,
            "checkpoint": str(checkpoint),
            "train_manifest": str(train_manifest),
            "eval_manifest": str(eval_manifest),
            "device": str(self.device),
            "ema_weights": True,
            "checkpoint_model_weights_updated": False,
            "training_images": self.train_images,
            "eval_images": len({row["id"] for row in self.prediction_rows}),
            "patch_px": self.args.patch_px,
            "ridge_relative_to_mean_covariance_diagonal": self.args.ridge,
            "feature_taps": list(_PROBE_TAPS),
            "definitions": {
                "patch_gt": "Exact point counts at stride 4; non-overlapping 64x64-pixel patches.",
                "ridge_fit": "Each non-empty GT patch-density bin contributes equal aggregate weight.",
                "interpretation": "Frozen-feature linear-readability diagnostics; not causal attribution by themselves.",
            },
            "results": results,
        }

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def _init_metric_state() -> dict[str, Any]:
    return {
        "image_raw": MetricAccumulator(),
        "image_nonnegative": MetricAccumulator(),
        "patch_raw": {name: MetricAccumulator() for name in _PATCH_BINS},
        "patch_nonnegative": {name: MetricAccumulator() for name in _PATCH_BINS},
    }


def _make_eval_metrics(collector: StageProbeCollector) -> None:
    collector.metrics = {
        tap: {
            "ridge_penalty": collector.metrics[tap]["ridge_penalty"],
            **_init_metric_state(),
        }
        for tap in _PROBE_TAPS
    }


def _run_dataset(dataset_name: str, args: argparse.Namespace, device: torch.device) -> None:
    paths = _DATASETS[dataset_name]
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required {dataset_name} input not found: {path}")

    model, uniform_reliability, cfg, _ = load_model_from_ckpt(
        paths["checkpoint"], device=device, use_ema=True
    )
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    if not model_cfg.get("subpixel_stride2", False) or model.region_head is not None or model.cfg.enable_solver:
        raise ValueError(f"{dataset_name}: expected a direct stride-2 model without solver modules.")
    if not getattr(model.fine_head, "dsimr_mode", False):
        raise ValueError(f"{dataset_name}: expected a DSIMR checkpoint.")

    from rmr_core.data import CrowdManifestDataset

    backbone_name = model_cfg.get("backbone_name", model_cfg.get("backbone"))
    resolved_norm = CrowdManifestDataset.resolve_norm(
        backbone_name, data_cfg.get("norm_mode", "auto")
    )

    loader_args = argparse.Namespace(max_size=args.max_size, workers=args.workers)
    train_loader = _make_loader(str(paths["train_manifest"]), resolved_norm, data_cfg, loader_args)
    eval_loader = _make_loader(str(paths["eval_manifest"]), resolved_norm, data_cfg, loader_args)
    collector = StageProbeCollector(model, args, device)
    collector.train_images = 0
    try:
        model.eval()
        with torch.inference_mode():
            for index, batch in enumerate(train_loader):
                if args.max_train_images > 0 and index >= args.max_train_images:
                    break
                sample = batch[0]
                collector.set_sample(sample, "train")
                model(
                    sample["image"].unsqueeze(0).to(device),
                    uniform_reliability=uniform_reliability,
                    solver_strength=0.0,
                )
                collector.train_images += 1
        if not collector.train_images:
            raise RuntimeError(f"{dataset_name}: no training images processed.")
        collector.fit()
        _make_eval_metrics(collector)
        with torch.inference_mode():
            for index, batch in enumerate(eval_loader):
                if args.max_eval_images > 0 and index >= args.max_eval_images:
                    break
                sample = batch[0]
                collector.set_sample(sample, "eval")
                model(
                    sample["image"].unsqueeze(0).to(device),
                    uniform_reliability=uniform_reliability,
                    solver_strength=0.0,
                )

        report = collector.report(
            dataset_name,
            paths["checkpoint"],
            paths["train_manifest"],
            paths["eval_manifest"],
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.output_dir / f"{dataset_name}_neck_stage_probes.json"
        csv_path = args.output_dir / f"{dataset_name}_neck_stage_probes.predictions.csv"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            fields = ["id", "tap", "gt", "pred_raw", "pred_nonnegative"]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(collector.prediction_rows)
        print(json.dumps({
            "dataset": dataset_name,
            "training_images": report["training_images"],
            "eval_images": report["eval_images"],
            "results": {
                tap: {
                    "channels": report["results"][tap]["feature_channels"],
                    "zero_patch_mae": report["results"][tap]["patch_64px"]["density_bins"]["0"]["nonnegative_cell_output"]["mae"],
                    "over_100_patch_mae": report["results"][tap]["patch_64px"]["density_bins"][">100"]["nonnegative_cell_output"]["mae"],
                    "over_100_patch_bias": report["results"][tap]["patch_64px"]["density_bins"][">100"]["nonnegative_cell_output"]["bias"],
                }
                for tap in _PROBE_TAPS
            },
            "report": str(json_path),
            "predictions": str(csv_path),
        }, indent=2))
    finally:
        collector.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("jhu", "nwpu", "both"), default="both")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--patch-px", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-train-images", type=int, default=0, help="0 uses the full train manifest.")
    parser.add_argument("--max-eval-images", type=int, default=0, help="0 uses the full eval manifest.")
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/neck_stage_probes"))
    args = parser.parse_args()
    if args.patch_px <= 0 or args.patch_px % 4:
        parser.error("--patch-px must be a positive multiple of stride 4.")
    if args.ridge <= 0:
        parser.error("--ridge must be positive.")
    device = torch.device(args.device)
    datasets = ("jhu", "nwpu") if args.dataset == "both" else (args.dataset,)
    for dataset_name in datasets:
        _run_dataset(dataset_name, args, device)


if __name__ == "__main__":
    main()
