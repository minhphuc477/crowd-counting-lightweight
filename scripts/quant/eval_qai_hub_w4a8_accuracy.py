#!/usr/bin/env python3
"""On-Device Qualcomm Hexagon NPU Accuracy Check (FP16 / W8A8 / W4A8) on n=20 stratified JHU++ images."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnx
import qai_hub as hub
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
for p in (str(REPO_ROOT), str(DIAG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from probe_quantization import _center_crop, fold_conv_bn_in_place  # noqa: E402
from probe_mpq_path import disable_inplace_activations, select_stratified_indices  # noqa: E402


class DensityWrapper(nn.Module):
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.m(x)
        return out["y"] if isinstance(out, dict) else out


def _crop_image_and_gt(img: torch.Tensor, gt: torch.Tensor, size: int = 512, stride: int = 2):
    _, h, w = img.shape
    pad_h = max(size - h, 0)
    pad_w = max(size - w, 0)
    if pad_h > 0 or pad_w > 0:
        img = F.pad(img, (0, pad_w, 0, pad_h))
        gt = F.pad(gt, (0, pad_w // stride, 0, pad_h // stride))
        _, h, w = img.shape
    y0 = max((h - size) // 2, 0)
    x0 = max((w - size) // 2, 0)
    # align to stride
    y0 = (y0 // stride) * stride
    x0 = (x0 // stride) * stride
    img_c = img[:, y0 : y0 + size, x0 : x0 + size]
    gt_c = gt[:, y0 // stride : (y0 + size) // stride, x0 // stride : (x0 + size) // stride]
    return img_c, float(gt_c.sum().item())


def _metrics(preds: np.ndarray, gts: np.ndarray, fp32_preds: np.ndarray) -> Dict[str, float]:
    mae = float(np.mean(np.abs(preds - gts)))
    rmse = float(np.sqrt(np.mean((preds - gts) ** 2)))
    mrr = float(preds.sum() / max(float(fp32_preds.sum()), 1e-6))
    pos = gts > 0
    zpr = float(np.mean(preds[pos] < 0.1 * fp32_preds[pos]) * 100.0) if np.any(pos) else 0.0
    mae_vs_fp32 = float(np.mean(np.abs(preds - fp32_preds)))
    return {
        "n_imgs": int(len(preds)),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAE_vs_FP32": round(mae_vs_fp32, 2),
        "MRR": round(mrr, 4),
        "ZPR_pct": round(zpr, 2),
        "mean_pred": round(float(preds.mean()), 2),
    }


def main() -> None:
    out_dir = REPO_ROOT / "artifacts" / "milestone_e_tcsvt"
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")

    cfg_p = REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/resolved_config.yaml"
    ckpt_p = REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt"
    raw_m, _, cfg, _ = load_model_from_ckpt(ckpt_p, cpu, use_ema=True, config_path=str(cfg_p))
    disable_inplace_activations(raw_m)
    fold_conv_bn_in_place(raw_m)
    wrapped = DensityWrapper(raw_m).eval()

    mc = raw_m.cfg
    stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
    d_cfg = cfg["data"]
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))

    train_ds = CrowdManifestDataset(
        REPO_ROOT / "data/jhu_train.jsonl", train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=2048, norm_mode=norm_mode,
    )
    test_ds = CrowdManifestDataset(
        REPO_ROOT / "data/jhu_test.jsonl", train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=2048, norm_mode=norm_mode,
    )

    rng = np.random.RandomState(42)
    calib_idx = select_stratified_indices(train_ds, 16, rng)
    calib_imgs = [_center_crop(train_ds[i]["image"], 512).unsqueeze(0).numpy().astype(np.float32) for i in calib_idx]

    test_idx = select_stratified_indices(test_ds, 20, rng)
    test_imgs: List[np.ndarray] = []
    test_gts: List[float] = []
    fp32_preds: List[float] = []
    with torch.no_grad():
        for i in test_idx:
            item = test_ds[i]
            img_c, gt_cnt = _crop_image_and_gt(item["image"], item["target_y"], size=512, stride=stride)
            x_t = img_c.unsqueeze(0)
            y_t = wrapped(x_t)
            test_imgs.append(x_t.numpy().astype(np.float32))
            test_gts.append(gt_cnt)
            fp32_preds.append(float(y_t.sum().item()))

    gts_arr = np.asarray(test_gts, dtype=np.float64)
    fp32_arr = np.asarray(fp32_preds, dtype=np.float64)
    print(f"[Local FP32 n=20] MAE={np.mean(np.abs(fp32_arr - gts_arr)):.2f} | mean_pred={fp32_arr.mean():.2f} | mean_gt={gts_arr.mean():.2f}", flush=True)

    onnx_p = out_dir / "qai_mv4_jhu_qready_512.onnx"
    torch.onnx.export(
        wrapped, torch.randn(1, 3, 512, 512), str(onnx_p),
        opset_version=17, input_names=["image"], output_names=["density"],
    )
    m_onnx = onnx.load(str(onnx_p), load_external_data=True)
    onnx.save_model(m_onnx, str(onnx_p), save_as_external_data=False)

    device = hub.Device("Samsung Galaxy S24 (Family)")
    input_specs = {"image": ((1, 3, 512, 512), "float32")}
    calib_data = {"image": calib_imgs}
    eval_inputs = {"image": test_imgs}

    results: Dict[str, Dict] = {
        "device": "Samsung Galaxy S24 (Family)",
        "model": "MobileNetV4-S (JHU Q-Ready+)",
        "res": "512x512",
        "n_calib": len(calib_imgs),
        "n_eval": len(test_imgs),
        "FP32_local": _metrics(fp32_arr, gts_arr, fp32_arr),
    }

    for prec in ("FP16", "W8A8", "W4A8", "W8A16", "W4A16"):
        if prec == "FP16":
            comp_job = hub.submit_compile_job(
                model=str(onnx_p), device=device, input_specs=input_specs,
                options="--target_runtime qnn_dlc",
            )
            target_model = comp_job.get_target_model()
        else:
            w_dtype = hub.QuantizeDtype.INT4 if prec.startswith("W4") else hub.QuantizeDtype.INT8
            a_dtype = hub.QuantizeDtype.INT16 if prec.endswith("A16") else hub.QuantizeDtype.INT8
            q_job = hub.submit_quantize_job(
                model=str(onnx_p),
                calibration_data=calib_data,
                weights_dtype=w_dtype,
                activations_dtype=a_dtype,
            )
            q_model = q_job.get_target_model()
            comp_job = hub.submit_compile_job(
                model=q_model, device=device, input_specs=input_specs,
                options="--target_runtime qnn_dlc",
            )
            target_model = comp_job.get_target_model()

        prof_job = hub.submit_profile_job(model=target_model, device=device)
        inf_job = hub.submit_inference_job(
            model=target_model, device=device, inputs=eval_inputs,
        )
        prof = prof_job.download_profile()
        est_us = prof.get("execution_summary", {}).get("estimated_inference_time", 0.0)
        layers = prof.get("execution_detail", [])
        npu_pct = round(100.0 * sum(1 for l in layers if l.get("compute_unit", "").upper() == "NPU") / max(len(layers), 1), 1)
        out_dict = inf_job.download_output_data()
        out_key = next(iter(out_dict.keys()))
        outs = out_dict[out_key]
        npu_preds = np.asarray([float(np.asarray(y, dtype=np.float64).sum()) for y in outs], dtype=np.float64)
        m = _metrics(npu_preds, gts_arr, fp32_arr)
        m["lat_ms"] = round(est_us / 1000.0, 2)
        m["npu_pct"] = npu_pct
        m["inference_job_id"] = inf_job.job_id
        m["profile_job_id"] = prof_job.job_id
        results[prec] = m
        print(
            f"[NPU {prec}] MAE={m['MAE']:.2f} | MAE_vs_FP32={m['MAE_vs_FP32']:.2f} | "
            f"MRR={m['MRR']:.4f} | ZPR={m['ZPR_pct']:.1f}% | lat={m['lat_ms']}ms | NPU={npu_pct}%",
            flush=True,
        )

    out_json = out_dir / "qai_hub_w4a8_accuracy_jhu20.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
