#!/usr/bin/env python3
"""10-minute PTQ Diagnostic Probe for Crowd Counting (FP32 vs W8A8 / W4A8 / W4A4).

- Per-channel symmetric weight quantization
- Per-tensor asymmetric activation quantization (MinMax / Percentile / MSE via 2048-bin histogram)
- Automatic Conv+BN folding before PTQ (verified against FP32)
- Layer-group sensitivity probe (backbone / fusion / fine_head / density output)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402


def extract_density_map(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, dict):
        for k in ("y", "density_map", "pred_density", "density", "y_hat", "out"):
            if k in out and isinstance(out[k], torch.Tensor):
                return out[k]
        raise KeyError(f"No density map key found in output dict: {list(out.keys())}")
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(f"Unsupported model output type: {type(out)}")


def _fuse_conv_bn_weights(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    fused = copy.deepcopy(conv)
    w = conv.weight.data.clone().float()
    b = conv.bias.data.clone().float() if conv.bias is not None else torch.zeros(w.shape[0], device=w.device)

    rm = bn.running_mean.data.float()
    rv = bn.running_var.data.float()
    gamma = bn.weight.data.float() if bn.weight is not None else torch.ones_like(rm)
    beta = bn.bias.data.float() if bn.bias is not None else torch.zeros_like(rm)

    scale = gamma * torch.rsqrt(rv + bn.eps)
    fused.weight.data.copy_((w * scale.view(-1, 1, 1, 1)).to(conv.weight.dtype))
    fused.bias = nn.Parameter(((b - rm) * scale + beta).to(conv.weight.dtype))
    return fused


def _bn_replacement(bn: nn.BatchNorm2d) -> nn.Module:
    act = getattr(bn, "act", None)
    if act is not None and not isinstance(act, nn.Identity):
        return act
    return nn.Identity()


def fold_conv_bn_in_place(module: nn.Module) -> int:
    """Fold (Conv2d, BatchNorm2d / BatchNormAct2d) pairs in nn.Sequential and timm blocks."""
    fused_count = 0

    if isinstance(module, nn.Sequential):
        children = list(module.named_children())
        i = 0
        while i < len(children) - 1:
            n1, m1 = children[i]
            n2, m2 = children[i + 1]
            if isinstance(m1, nn.Conv2d) and isinstance(m2, nn.BatchNorm2d):
                setattr(module, n1, _fuse_conv_bn_weights(m1, m2))
                setattr(module, n2, _bn_replacement(m2))
                fused_count += 1
                i += 2
            else:
                i += 1

    timm_pairs = [
        ("conv_stem", "bn1"),
        ("conv", "bn"),
        ("conv1", "bn1"),
        ("conv2", "bn2"),
        ("conv3", "bn3"),
        ("conv_dw", "bn1"),
        ("conv_pw", "bn2"),
        ("conv_exp", "bn1"),
        ("conv_pwl", "bn2"),
        ("dw_start", "bn_start"),
        ("dw_mid", "bn_mid"),
        ("dw_end", "bn_end"),
        ("pw_exp", "bn_exp"),
        ("pw_proj", "bn_proj"),
    ]
    for c_name, b_name in timm_pairs:
        if hasattr(module, c_name) and hasattr(module, b_name):
            c_mod = getattr(module, c_name)
            b_mod = getattr(module, b_name)
            if isinstance(c_mod, nn.Conv2d) and isinstance(b_mod, nn.BatchNorm2d):
                setattr(module, c_name, _fuse_conv_bn_weights(c_mod, b_mod))
                setattr(module, b_name, _bn_replacement(b_mod))
                fused_count += 1

    for child in module.children():
        fused_count += fold_conv_bn_in_place(child)

    return fused_count


def quantize_weight_per_channel_sym(w: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 32:
        return w
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    max_abs = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    scale = max_abs / float(qmax)
    return torch.clamp(torch.round(w / scale), qmin, qmax) * scale


def fake_quant_asym(x: torch.Tensor, scale: torch.Tensor, zp: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 32:
        return x
    qmax = (1 << bits) - 1
    x_q = torch.clamp(torch.round(x / scale) + zp, 0, qmax)
    return (x_q - zp) * scale


class ActivationObserver(nn.Module):
    """2048-bin histogram activation observer supporting MinMax / Percentile / MSE."""

    def __init__(self, bits: int = 8, method: str = "minmax", percentile: float = 99.9, num_bins: int = 2048):
        super().__init__()
        self.bits = bits
        self.method = method
        self.percentile = percentile
        self.num_bins = num_bins

        self.calibrating = True
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("zero_point", torch.tensor(0.0))

        self._hist: Optional[torch.Tensor] = None
        self._hist_min: float = 0.0
        self._hist_max: float = 0.0

    @torch.no_grad()
    def observe(self, x: torch.Tensor) -> None:
        xf = x.detach().float()
        cur_min = float(xf.min().item())
        cur_max = float(xf.max().item())
        if cur_min < float(self.min_val.item()):
            self.min_val.fill_(cur_min)
        if cur_max > float(self.max_val.item()):
            self.max_val.fill_(cur_max)

        if self.method in ("percentile", "mse"):
            if self._hist is None:
                lo = min(cur_min, 0.0)
                hi = max(cur_max, lo + 1e-5)
                span = hi - lo
                self._hist_min = lo - 0.1 * span
                self._hist_max = hi + 0.1 * span
                self._hist = torch.histc(xf, bins=self.num_bins, min=self._hist_min, max=self._hist_max).cpu()
            else:
                if cur_min < self._hist_min or cur_max > self._hist_max:
                    new_min = min(self._hist_min, cur_min)
                    new_max = max(self._hist_max, cur_max)
                    old_edges = torch.linspace(self._hist_min, self._hist_max, self.num_bins)
                    new_hist = torch.zeros(self.num_bins)
                    idx = torch.clamp(
                        ((old_edges - new_min) / max(new_max - new_min, 1e-8) * (self.num_bins - 1)).long(),
                        0,
                        self.num_bins - 1,
                    )
                    new_hist.index_add_(0, idx, self._hist)
                    self._hist = new_hist
                    self._hist_min = new_min
                    self._hist_max = new_max
                self._hist += torch.histc(xf, bins=self.num_bins, min=self._hist_min, max=self._hist_max).cpu()

    @torch.no_grad()
    def finalize(self) -> None:
        self.calibrating = False
        lo = float(self.min_val.item())
        hi = float(self.max_val.item())
        if not math.isfinite(lo) or not math.isfinite(hi):
            lo, hi = 0.0, 1.0

        if self.method == "percentile" and self._hist is not None and self._hist.sum() > 0:
            cdf = torch.cumsum(self._hist, dim=0) / self._hist.sum()
            p_hi = self.percentile / 100.0
            p_lo = 1.0 - p_hi
            edges = torch.linspace(self._hist_min, self._hist_max, self.num_bins)
            idx_lo = int(torch.searchsorted(cdf, torch.tensor(p_lo)).clamp(0, self.num_bins - 1).item())
            idx_hi = int(torch.searchsorted(cdf, torch.tensor(p_hi)).clamp(0, self.num_bins - 1).item())
            lo, hi = float(edges[idx_lo].item()), float(edges[idx_hi].item())
        elif self.method == "mse" and self._hist is not None and self._hist.sum() > 0:
            centers = torch.linspace(self._hist_min, self._hist_max, self.num_bins)
            nz = self._hist > 0
            c_nz, w_nz = centers[nz], self._hist[nz]
            min_nz, max_nz = float(c_nz[0].item()), float(c_nz[-1].item())
            qmax = float((1 << self.bits) - 1)

            best_err = float("inf")
            best_lo, best_hi = min_nz, max_nz
            for alpha in np.linspace(0.55, 1.0, 32):
                cand_hi = max(min_nz + alpha * (max_nz - min_nz), 0.0)
                cand_lo = min(max_nz - alpha * (max_nz - min_nz) if min_nz < 0 else min_nz, 0.0)
                if cand_hi <= cand_lo + 1e-8:
                    continue
                sc = (cand_hi - cand_lo) / qmax
                zp = max(0.0, min(qmax, round(-cand_lo / sc)))
                q = torch.clamp(torch.round(c_nz / sc) + zp, 0.0, qmax)
                err = float((((c_nz - (q - zp) * sc) ** 2) * w_nz).sum().item())
                if err < best_err:
                    best_err = err
                    best_lo, best_hi = cand_lo, cand_hi
            lo, hi = best_lo, best_hi

        lo, hi = min(lo, 0.0), max(hi, 0.0)
        if hi <= lo + 1e-8:
            hi = lo + 1e-5

        qmax = float((1 << self.bits) - 1)
        sc = (hi - lo) / qmax
        zp = float(max(0.0, min(qmax, round(-lo / sc))))

        self.scale.fill_(sc)
        self.zero_point.fill_(zp)
        self._hist = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bits >= 32:
            return x
        if self.calibrating:
            self.observe(x)
            return x
        return fake_quant_asym(x, self.scale, self.zero_point, self.bits)


class QuantConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, w_bits: int, a_bits: int, method: str, percentile: float = 99.9):
        super().__init__()
        self.conv = conv
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.act_obs = ActivationObserver(bits=a_bits, method=method, percentile=percentile)
        self.register_buffer("w_quant_cached", None)

    @torch.no_grad()
    def finalize(self) -> None:
        self.act_obs.finalize()
        self.w_quant_cached = quantize_weight_per_channel_sym(self.conv.weight.data, self.w_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = self.act_obs(x)
        w = self.w_quant_cached if (not self.act_obs.calibrating and self.w_quant_cached is not None) else self.conv.weight
        return F.conv2d(
            x_q, w, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups
        )


class QuantizedOutputWrapper(nn.Module):
    """Wraps model to optionally quantize output density map (measures Integral Zero-Point Drift)."""

    def __init__(self, model: nn.Module, out_bits: int = 32, method: str = "minmax", percentile: float = 99.9):
        super().__init__()
        self.model = model
        self.out_obs = ActivationObserver(bits=out_bits, method=method, percentile=percentile) if out_bits < 32 else None

    def finalize_all(self) -> None:
        for m in self.modules():
            if isinstance(m, QuantConv2d):
                m.finalize()
        if self.out_obs is not None:
            self.out_obs.finalize()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dmap = extract_density_map(self.model(x))
        if self.out_obs is not None:
            dmap = self.out_obs(dmap)
        return dmap


def wrap_model_for_ptq(
    fp32_model: nn.Module,
    w_bits: int,
    a_bits: int,
    method: str,
    percentile: float = 99.9,
    skip_prefixes: Sequence[str] = (),
    quantize_output_bits: Optional[int] = None,
    output_only: bool = False,
    skip_dwconv: bool = False,
) -> QuantizedOutputWrapper:
    m = copy.deepcopy(fp32_model).eval()
    if not output_only:
        def _replace(parent: nn.Module, prefix: str = ""):
            for name, child in list(parent.named_children()):
                full_name = f"{prefix}.{name}" if prefix else name
                if any(full_name.startswith(p) for p in skip_prefixes):
                    continue
                if isinstance(child, nn.Conv2d):
                    if skip_dwconv and child.groups == child.in_channels and child.in_channels > 1:
                        continue
                    setattr(parent, name, QuantConv2d(child, w_bits=w_bits, a_bits=a_bits, method=method, percentile=percentile))
                else:
                    _replace(child, full_name)
        _replace(m)

    out_bits = a_bits if quantize_output_bits is None else quantize_output_bits
    return QuantizedOutputWrapper(m, out_bits=out_bits, method=method, percentile=percentile)


def _center_crop(img: torch.Tensor, crop_size: int) -> torch.Tensor:
    _, ch, cw = img.shape
    if ch < crop_size or cw < crop_size:
        img = F.pad(img, (0, max(0, crop_size - cw), 0, max(0, crop_size - ch)), value=0.0)
        _, ch, cw = img.shape
    y0, x0 = (ch - crop_size) // 2, (cw - crop_size) // 2
    return img[:, y0 : y0 + crop_size, x0 : x0 + crop_size]


@torch.no_grad()
def calibrate_model(wrapper: QuantizedOutputWrapper, calib_tensors: List[torch.Tensor], device: torch.device) -> None:
    wrapper.eval()
    for t in calib_tensors:
        _ = wrapper(t.to(device))
    wrapper.finalize_all()


@torch.no_grad()
def evaluate_dataset_ptq(
    model_fn,
    dataset: CrowdManifestDataset,
    n_eval: int,
    device: torch.device,
    dense_thresh: float = 500.0,
    fp32_preds: Optional[np.ndarray] = None,
    return_preds: bool = False,
):
    errs, signed_errs, naes = [], [], []
    s0_errs, sparse_errs, mod_errs, dense_errs = [], [], [], []
    preds_list, gts_list = [], []

    for i in range(n_eval):
        s = dataset[i]
        gt = float(s["target_y"].sum().item())
        x = s["image"].unsqueeze(0).to(device)
        dmap = extract_density_map(model_fn(x))
        pred = float(dmap.float().sum().item())
        del x, dmap

        preds_list.append(pred)
        gts_list.append(gt)
        err = abs(pred - gt)
        errs.append(err)
        signed_errs.append(pred - gt)
        if gt > 0:
            naes.append(err / gt)
        if gt == 0:
            s0_errs.append(err)
        elif gt <= 100:
            sparse_errs.append(err)
        elif gt <= dense_thresh:
            mod_errs.append(err)
        else:
            dense_errs.append(err)

    preds_arr = np.asarray(preds_list, dtype=np.float64)
    gts_arr = np.asarray(gts_list, dtype=np.float64)
    res: Dict[str, float] = {
        "MAE": float(np.mean(errs)),
        "RMSE": float(np.sqrt(np.mean(np.square(errs)))),
        "NAE": float(np.mean(naes)) if naes else 0.0,
        "Bias": float(np.mean(signed_errs)),
        "S0_MAE": float(np.mean(s0_errs)) if s0_errs else float("nan"),
        "S0_n": len(s0_errs),
        "Sparse": float(np.mean(sparse_errs)) if sparse_errs else float("nan"),
        "Mod": float(np.mean(mod_errs)) if mod_errs else float("nan"),
        "Dense": float(np.mean(dense_errs)) if dense_errs else float("nan"),
        "Dense_n": len(dense_errs),
    }
    if fp32_preds is not None:
        mrr = float(preds_arr.sum() / max(float(fp32_preds.sum()), 1e-6))
        pos = gts_arr > 0
        zpr = float(np.mean(preds_arr[pos] < 0.1 * fp32_preds[pos]) * 100.0) if np.any(pos) else 0.0
        res["MRR"] = round(mrr, 4)
        res["ZPR_pct"] = round(zpr, 2)
    else:
        res["MRR"] = 1.0
        res["ZPR_pct"] = 0.0

    if return_preds:
        return res, preds_arr
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="10-minute PTQ Quantization Diagnostic Probe")
    parser.add_argument("--config", required=True, help="Path to resolved_config.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to best_val_mae.pt")
    parser.add_argument("--calib-manifest", required=True, help="Train manifest JSONL (64 images for calibration)")
    parser.add_argument("--test-manifest", required=True, help="Test manifest JSONL")
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--calib-crop", type=int, default=512, help="Crop size for calibration (0 = full image)")
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--dense-thresh", type=float, default=500.0)
    parser.add_argument("--limit-test", type=int, default=None, help="Optional limit on test images for smoke tests")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | max_size={args.max_size} | calib_samples={args.calib_samples}", flush=True)

    fp32_raw, _, cfg, _ = load_model_from_ckpt(Path(args.checkpoint), device, use_ema=True, config_path=args.config)
    fp32_raw.eval()
    mc = fp32_raw.cfg
    stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
    d_cfg = cfg.get("data", {})
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fp32_folded = copy.deepcopy(fp32_raw).eval()
    n_fused = fold_conv_bn_in_place(fp32_folded)
    with torch.no_grad():
        dummy = torch.randn(1, 3, 512, 512, device=device) * 0.5
        y_raw = extract_density_map(fp32_raw(dummy))
        y_fld = extract_density_map(fp32_folded(dummy))
        diff = (y_raw - y_fld).abs().max().item()
        rel_diff = diff / max(float(y_raw.abs().max().item()), 1e-6)
    print(f"Conv+BN folded: {n_fused} pairs | max diff={diff:.2e} | rel diff={rel_diff:.2e}", flush=True)
    assert rel_diff < 1e-2, f"Conv+BN folding rel error too large ({rel_diff:.2e})!"

    calib_ds = CrowdManifestDataset(
        Path(args.calib_manifest), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode,
    )
    step = max(1, len(calib_ds) // args.calib_samples)
    chosen_idx = list(range(0, len(calib_ds), step))[: args.calib_samples]
    calib_tensors = [
        (_center_crop(calib_ds[i]["image"], args.calib_crop) if args.calib_crop > 0 else calib_ds[i]["image"]).unsqueeze(0)
        for i in chosen_idx
    ]
    print(f"Loaded {len(calib_tensors)} calibration tensors from {args.calib_manifest}", flush=True)

    test_ds = CrowdManifestDataset(
        Path(args.test_manifest), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode,
    )
    n_eval = min(len(test_ds), args.limit_test) if args.limit_test is not None else len(test_ds)
    print(f"Evaluating on {n_eval} test images from {args.test_manifest}...\n", flush=True)

    suites = [
        ("FP32 (baseline)",                dict(fp32=True)),
        ("W8A8 MinMax (all)",              dict(w=8, a=8, method="minmax",     out_bits=8)),
        ("W8A8 P99.9 (all)",               dict(w=8, a=8, method="percentile", out_bits=8)),
        ("W8A8 MSE (all)",                 dict(w=8, a=8, method="mse",        out_bits=8)),
        ("W8A8 (output_dmap ONLY)",        dict(w=32, a=8, method="minmax",    out_bits=8, output_only=True)),
        ("W4A8 MSE (all)",                   dict(w=4, a=8, method="mse",        out_bits=8)),
        ("W4A8 MSE (keep fine_head FP32)",   dict(w=4, a=8, method="mse",        out_bits=32, skip=("fine_head",))),
        ("W4A8 MSE (keep backbone FP32)",    dict(w=4, a=8, method="mse",        out_bits=8,  skip=("backbone", "encoder"))),
        ("W4A8 MSE (keep fusion+head FP32)", dict(w=4, a=8, method="mse",        out_bits=32, skip=("fusion", "fine_head"))),
        ("W4A8 MSE (keep DWConv FP32)",      dict(w=4, a=8, method="mse",        out_bits=8,  skip_dwconv=True)),
        ("W4A4 MSE (all)",                   dict(w=4, a=4, method="mse",        out_bits=4)),
        ("W4A4 MSE (keep fine_head FP32)",   dict(w=4, a=4, method="mse",        out_bits=32, skip=("fine_head",))),
    ]

    header = f"{'Config':<32} | {'MAE':>7} | {'dMAE':>7} | {'RMSE':>7} | {'NAE':>6} | {'Bias':>8} | {'S0':>7} | {'Dense':>7}"
    print("=" * len(header))
    print(header)
    print("-" * len(header), flush=True)

    results = {}
    fp32_mae = 0.0

    for label, spec in suites:
        if spec.get("fp32", False):
            res = evaluate_dataset_ptq(fp32_folded, test_ds, n_eval, device, dense_thresh=args.dense_thresh)
            fp32_mae = res["MAE"]
        else:
            wrapper = wrap_model_for_ptq(
                fp32_folded,
                w_bits=spec["w"],
                a_bits=spec["a"],
                method=spec["method"],
                percentile=99.9,
                skip_prefixes=spec.get("skip", ()),
                quantize_output_bits=spec.get("out_bits", spec["a"]),
                output_only=spec.get("output_only", False),
                skip_dwconv=spec.get("skip_dwconv", False),
            ).to(device)
            calibrate_model(wrapper, calib_tensors, device)
            res = evaluate_dataset_ptq(wrapper, test_ds, n_eval, device, dense_thresh=args.dense_thresh)

        delta = res["MAE"] - fp32_mae
        results[label] = res
        s0_str = f"{res['S0_MAE']:7.2f}" if not math.isnan(res["S0_MAE"]) else "    n/a"
        dense_str = f"{res['Dense']:7.2f}" if not math.isnan(res["Dense"]) else "    n/a"
        print(
            f"{label:<32} | {res['MAE']:7.2f} | {delta:+7.2f} | {res['RMSE']:7.2f} | "
            f"{res['NAE']:6.3f} | {res['Bias']:+8.2f} | {s0_str} | {dense_str}",
            flush=True,
        )

    print("=" * len(header))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
