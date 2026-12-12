#!/usr/bin/env python3
"""Frozen 2-layer MLP probes at C4, L4, fused input, and P4."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rmr_core.data import CrowdManifestDataset, collate_eval
from rmr_v3.eval import load_model_from_ckpt
from scripts.probe_p4_density import (
    _PATCH_BINS,
    _make_loader,
    _patch_design,
    _point_count_grid,
)

_CHECKPOINTS = {
    "jhu": {
        "checkpoint": "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_dsimr_s42/best_val_mae.pt",
        "train": "data/jhu_train.jsonl",
        "eval": "data/jhu_test.jsonl",
    },
    "nwpu": {
        "checkpoint": "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_nwpu_hdc_dsimr_s42/best_val_mae.pt",
        "train": "data/nwpu_train.jsonl",
        "eval": "data/nwpu_val.jsonl",
    },
}

_TAPS = ("c4", "l4", "sum_before_ref4", "p4")
class PatchMetrics:
    def __init__(self) -> None:
        self.n = 0
        self.ae = 0.0
        self.se = 0.0
        self.bias = 0.0
        self.nae = 0.0
        self.nae_n = 0

    def add(self, gt: torch.Tensor, pred: torch.Tensor) -> None:
        gt = gt.detach().float().reshape(-1)
        pred = pred.detach().float().reshape(-1)
        err = pred - gt
        mask = gt > 0
        self.n += int(gt.numel())
        self.ae += float(err.abs().sum().item())
        self.se += float(err.square().sum().item())
        self.bias += float(err.sum().item())
        if mask.any():
            self.nae += float((err[mask].abs() / gt[mask]).sum().item())
            self.nae_n += int(mask.sum().item())

    def summary(self) -> dict[str, float | int | None]:
        if not self.n:
            return {"n": 0, "mae": None, "rmse": None, "bias": None, "nae": None}
        return {
            "n": self.n,
            "mae": self.ae / self.n,
            "rmse": (self.se / self.n) ** 0.5,
            "bias": self.bias / self.n,
            "nae": self.nae / self.nae_n if self.nae_n else None,
        }


class MLPProbe(nn.Module):
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.register_buffer("x_mean", torch.zeros(channels))
        self.register_buffer("x_std", torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.x_mean) / self.x_std.clamp_min(1e-6)
        return self.net(x).squeeze(-1)


class Capture:
    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.device = device
        self.target: torch.Tensor | None = None
        self.points: torch.Tensor | None = None
        self.features: dict[str, torch.Tensor] = {}
        handles = [
            model.encoder.register_forward_hook(self._c4),
            model.fusion.lat4.register_forward_hook(self._l4),
            model.fusion.ref4.register_forward_pre_hook(self._sum),
            model.fusion.register_forward_hook(self._fusion),
        ]
        self.handles = handles

    def set_sample(self, sample: dict[str, Any]) -> None:
        self.points = sample["points"]
        self.target = None
        self.features = {}

    def _c4(self, _module: nn.Module, _inputs: tuple, output: Any) -> None:
        self._capture("c4", output[0])

    def _l4(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        self._capture("l4", output)

    def _sum(self, _module: nn.Module, inputs: tuple) -> None:
        self._capture("sum_before_ref4", inputs[0])

    def _fusion(self, _module: nn.Module, _inputs: tuple, output: tuple) -> None:
        self._capture("p4", output[0])

    def _capture(self, tap: str, tensor: torch.Tensor) -> None:
        feature = tensor[0].float()
        if self.target is None:
            assert self.points is not None
            self.target = _point_count_grid(
                self.points, feature.shape[-2], feature.shape[-1], self.device
            )
        self.features[tap] = feature

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def bin_index(count: torch.Tensor) -> torch.Tensor:
    return torch.where(
        count <= 0,
        0,
        torch.where(
            count <= 25,
            1,
            torch.where(count <= 50, 2, torch.where(count <= 100, 3, 4)),
        ),
    )


def collect_patches(
    capture: Capture,
    model: nn.Module,
    loader: DataLoader,
    uniform_reliability: bool,
    device: torch.device,
    patch_px: int,
    max_images: int,
) -> tuple[
    dict[str, dict[str, list[tuple[torch.Tensor, torch.Tensor]]]],
    dict[str, dict[str, list[tuple[torch.Tensor, torch.Tensor]]]],
]:
    groups = {
        split: {tap: {name: [] for name in _PATCH_BINS} for tap in _TAPS}
        for split in ("fit", "validation")
    }
    group_counts = {name: 0 for name in _PATCH_BINS}
    for index, batch in enumerate(loader):
        if max_images > 0 and index >= max_images:
            break
        sample = batch[0]
        split = (
            "validation"
            if int(hashlib.sha256(str(sample.get("id", index)).encode()).hexdigest()[:8], 16) % 10 == 0
            else "fit"
        )
        capture.set_sample(sample)
        model(
            sample["image"].unsqueeze(0).to(device),
            uniform_reliability=uniform_reliability,
            solver_strength=0.0,
        )
        assert capture.target is not None
        for tap in _TAPS:
            feature = capture.features[tap]
            design, labels, patch_counts, _ = _patch_design(
                feature, capture.target, patch_px
            )
            bins = bin_index(patch_counts)
            for bin_index_value, name in enumerate(_PATCH_BINS):
                mask = bins == bin_index_value
                if not mask.any():
                    continue
                x = design[mask].float()
                y = labels[mask].float()
                groups[split][tap][name].append((x, y))
                group_counts[name] += int(mask.sum().item())
    for split in ("fit", "validation"):
        for tap in _TAPS:
            if not any(groups[split][tap][name] for name in _PATCH_BINS):
                raise RuntimeError(f"No {split} patches collected for tap {tap}.")
    print(json.dumps({"collected_patch_counts": group_counts}, sort_keys=True))
    return groups["fit"], groups["validation"]


def fit_mlp(
    tap: str,
    parts: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
    hidden: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    validation_parts: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
    log_every: int,
) -> tuple[MLPProbe, list[dict[str, Any]]]:
    binned = {}
    for name in _PATCH_BINS:
        if not parts[name]:
            continue
        binned[name] = (
            torch.cat([item[0] for item in parts[name]], dim=0),
            torch.cat([item[1] for item in parts[name]], dim=0),
        )
    if not binned:
        raise RuntimeError(f"No training patches for tap {tap}.")
    validation = {
        name: (
            torch.cat([item[0] for item in validation_parts[name]], dim=0),
            torch.cat([item[1] for item in validation_parts[name]], dim=0),
        )
        for name in _PATCH_BINS
        if validation_parts[name]
    }
    if not validation:
        raise RuntimeError(f"No validation patches for tap {tap}.")
    all_x = torch.cat([x for x, _y in binned.values()], dim=0)
    torch.manual_seed(seed)
    probe = MLPProbe(all_x.shape[1], hidden).to(device)
    mean = all_x.float().mean(dim=0)
    std = all_x.float().std(dim=0, unbiased=False).clamp_min(1e-6)
    probe.x_mean.copy_(mean.to(device))
    probe.x_std.copy_(std.to(device))
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    x_b = {name: x.to(device) for name, (x, _y) in binned.items()}
    y_b = {name: y.to(device) for name, (_x, y) in binned.items()}
    val_x = {name: x.to(device) for name, (x, _y) in validation.items()}
    val_y = {name: y.to(device) for name, (_x, y) in validation.items()}
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        probe.train()
        optimizer.zero_grad(set_to_none=True)
        losses = [
            F.l1_loss(probe(x_b[name]), y_b[name])
            for name in binned
        ]
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            probe.eval()
            with torch.no_grad():
                train_by_bin = {
                    name: float(F.l1_loss(probe(x_b[name]), y_b[name]).item())
                    for name in binned
                }
                validation_by_bin = {
                    name: float(F.l1_loss(probe(val_x[name]), val_y[name]).item())
                    for name in validation
                }
            history.append({
                "epoch": epoch,
                "train_macro_bin_l1": sum(train_by_bin.values()) / len(train_by_bin),
                "validation_macro_bin_l1": sum(validation_by_bin.values()) / len(validation_by_bin),
                "train_l1_by_bin": train_by_bin,
                "validation_l1_by_bin": validation_by_bin,
            })
    probe.eval()
    return probe, history


def evaluate(
    capture: Capture,
    model: nn.Module,
    probes: dict[str, MLPProbe],
    loader: DataLoader,
    uniform_reliability: bool,
    device: torch.device,
    patch_px: int,
    max_images: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for tap in _TAPS:
        report[tap] = {
            "image_raw": PatchMetrics(),
            "image_nonnegative": PatchMetrics(),
            "patch_raw": {name: PatchMetrics() for name in _PATCH_BINS},
            "patch_nonnegative": {name: PatchMetrics() for name in _PATCH_BINS},
        }
    for index, batch in enumerate(loader):
        if max_images > 0 and index >= max_images:
            break
        sample = batch[0]
        image_id = str(sample.get("id", index))
        capture.set_sample(sample)
        model(
            sample["image"].unsqueeze(0).to(device),
            uniform_reliability=uniform_reliability,
            solver_strength=0.0,
        )
        assert capture.target is not None
        gt_image = capture.target.sum().reshape(1).cpu()
        for tap in _TAPS:
            feature = capture.features[tap]
            design, _, patch_counts, patch_area = _patch_design(
                feature, capture.target, patch_px
            )
            pred_raw = probes[tap](design.to(device).float()).float()
            pred_raw_patch = (pred_raw * patch_area).cpu()
            pred_image = pred_raw_patch.sum().reshape(1)
            pred_nonnegative_patch = pred_raw_patch.clamp_min(0)
            patch_counts_cpu = patch_counts.cpu()
            bins = bin_index(patch_counts).cpu()
            state = report[tap]
            state["image_raw"].add(gt_image, pred_image)
            state["image_nonnegative"].add(gt_image, pred_nonnegative_patch.sum().reshape(1))
            for bin_index_value, name in enumerate(_PATCH_BINS):
                mask = bins == bin_index_value
                if mask.any():
                    state["patch_raw"][name].add(
                        patch_counts_cpu[mask], pred_raw_patch[mask]
                    )
                    state["patch_nonnegative"][name].add(
                        patch_counts_cpu[mask], pred_nonnegative_patch[mask]
                    )
            rows.append({
                "id": image_id,
                "tap": tap,
                "gt": float(gt_image.item()),
                "pred_raw": float(pred_image.item()),
                "pred_nonnegative": float(pred_nonnegative_patch.sum().item()),
            })

    finalized: dict[str, Any] = {}
    for tap in _TAPS:
        state = report[tap]
        finalized[tap] = {
            "image_count_metrics": {
                "raw_linear_output": state["image_raw"].summary(),
                "nonnegative_output": state["image_nonnegative"].summary(),
            },
            "patch_64px": {
                "density_bins": {
                    name: {
                        "raw_linear_output": state["patch_raw"][name].summary(),
                        "nonnegative_output": state["patch_nonnegative"][name].summary(),
                    }
                    for name in _PATCH_BINS
                }
            },
        }
    return finalized, rows


def run_dataset(dataset: str, args: argparse.Namespace) -> None:
    config = _CHECKPOINTS[dataset]
    device = torch.device(args.device)
    model, uniform_reliability, cfg, _ = load_model_from_ckpt(
        Path(config["checkpoint"]), device=device, use_ema=True
    )
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    norm_mode = CrowdManifestDataset.resolve_norm(
        model_cfg.get("backbone_name", model_cfg.get("backbone")),
        data_cfg.get("norm_mode", "auto"),
    )
    train_loader = _make_loader(
        config["train"], norm_mode, data_cfg, args
    )
    eval_loader = _make_loader(
        config["eval"], norm_mode, data_cfg, args
    )
    capture = Capture(model, device)
    try:
        model.eval()
        with torch.inference_mode():
            train_groups, validation_groups = collect_patches(
                capture,
                model,
                train_loader,
                uniform_reliability,
                device,
                args.patch_px,
                args.max_train_images,
            )
        probes: dict[str, MLPProbe] = {}
        learning_curves: dict[str, list[dict[str, Any]]] = {}
        for tap in _TAPS:
            probes[tap], learning_curves[tap] = fit_mlp(
                tap,
                train_groups[tap],
                args.hidden,
                args.epochs,
                args.lr,
                args.weight_decay,
                args.seed,
                device,
                validation_groups[tap],
                args.log_every,
            )
        with torch.inference_mode():
            finalized, rows = evaluate(
                capture,
                model,
                probes,
                eval_loader,
                uniform_reliability,
                device,
                args.patch_px,
                args.max_eval_images,
            )
    finally:
        capture.close()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": dataset,
        "checkpoint": config["checkpoint"],
        "train_manifest": config["train"],
        "eval_manifest": config["eval"],
        "device": str(device),
        "model_weights_updated": False,
        "probe": {
            "type": "MLP probe",
            "architecture": f"1x1 patch-average features -> {args.hidden} -> SiLU -> 1",
            "loss": "L1",
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "fit_validation_split": "Approximate 90/10 by stable SHA256 hash of sample id (manifest index fallback).",
            "curve_log_every_epochs": args.log_every,
        },
        "patch_px": args.patch_px,
        "feature_taps": list(_TAPS),
        "learning_curves": learning_curves,
        "results": finalized,
    }
    json_path = output_dir / f"{dataset}_neck_mlp_probes.json"
    csv_path = output_dir / f"{dataset}_neck_mlp_probes.predictions.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["id", "tap", "gt", "pred_raw", "pred_nonnegative"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "dataset": dataset,
        "report": str(json_path),
        "predictions": str(csv_path),
        "results": {
            tap: {
                "empty_mae": finalized[tap]["patch_64px"]["density_bins"]["0"]["nonnegative_output"]["mae"],
                "over_100_mae": finalized[tap]["patch_64px"]["density_bins"][">100"]["nonnegative_output"]["mae"],
                "over_100_bias": finalized[tap]["patch_64px"]["density_bins"][">100"]["nonnegative_output"]["bias"],
            }
            for tap in _TAPS
        },
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("jhu", "nwpu", "both"), default="both")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--patch-px", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-train-images", type=int, default=0)
    parser.add_argument("--max-eval-images", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/neck_mlp_probes"))
    args = parser.parse_args()
    if args.patch_px <= 0 or args.patch_px % 4:
        parser.error("--patch-px must be a positive multiple of stride 4.")
    if args.epochs < 1 or args.log_every < 1:
        parser.error("--epochs and --log-every must be positive.")
    datasets = ("jhu", "nwpu") if args.dataset == "both" else (args.dataset,)
    for dataset in datasets:
        run_dataset(dataset, args)


if __name__ == "__main__":
    main()
