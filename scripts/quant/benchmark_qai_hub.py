#!/usr/bin/env python3
"""Milestone D Step D2: Real Edge NPU Profiling via Qualcomm AI Hub Workbench (FP16 / W8A8 / W4A8)."""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import qai_hub as hub
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from scripts.external_models.loaders import build_and_load_strict  # noqa: E402
from probe_mpq_path import disable_inplace_activations, fold_conv_bn_in_place  # noqa: E402


class DensityWrapper(nn.Module):
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.m(x)
        return out["y"] if isinstance(out, dict) else out


def profile_one(model_name: str, traced_model, device_name: str, h: int, w: int, prec: str) -> Dict:
    q_device = hub.Device(device_name)
    input_specs = {"image": ((1, 3, h, w), "float32")}
    calib = {"image": [np.random.randn(1, 3, h, w).astype(np.float32) for _ in range(8)]}

    if prec == "FP16":
        comp_job = hub.submit_compile_job(
            model=traced_model, device=q_device, input_specs=input_specs,
            options="--target_runtime qnn_dlc",
        )
        target_model = comp_job.get_target_model()
    else:
        w_dtype = hub.QuantizeDtype.INT4 if prec == "W4A8" else hub.QuantizeDtype.INT8
        a_dtype = hub.QuantizeDtype.INT8
        q_job = hub.submit_quantize_job(
            model=traced_model,
            calibration_data=calib,
            weights_dtype=w_dtype,
            activations_dtype=a_dtype,
        )
        q_model = q_job.get_target_model()
        comp_job = hub.submit_compile_job(
            model=q_model, device=q_device, input_specs=input_specs,
            options="--target_runtime qnn_dlc",
        )
        target_model = comp_job.get_target_model()

    prof_job = hub.submit_profile_job(model=target_model, device=q_device)
    prof = prof_job.download_profile()
    exec_sum = prof.get("execution_summary", {})
    est_us = exec_sum.get("estimated_inference_time", 0.0)
    peak_bytes = exec_sum.get("estimated_inference_peak_memory", 0)
    layers = prof.get("execution_detail", [])
    npu_ops = sum(1 for l in layers if l.get("compute_unit", "").upper() == "NPU")
    npu_pct = round(100.0 * npu_ops / max(len(layers), 1), 1)
    lat_ms = round(est_us / 1000.0, 2)
    res = {
        "device": device_name,
        "model": model_name,
        "res": f"{h}x{w}",
        "prec": prec,
        "lat_ms": lat_ms,
        "fps": round(1000.0 / max(lat_ms, 1e-6), 1),
        "peak_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
        "npu_pct": npu_pct,
        "job_id": prof_job.job_id,
    }
    print(f"  [QAI-Hub] {device_name} | {model_name} ({h}x{w}) {prec}: {lat_ms}ms ({res['fps']} FPS) | {res['peak_mb']}MB | NPU={npu_pct}%", flush=True)
    return res


def main() -> None:
    out_dir = REPO_ROOT / "artifacts" / "milestone_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")

    specs = [
        ("MobileNetV4-S", "rmr", REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/resolved_config.yaml", REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt", 512),
        ("ResNet18", "rmr", REPO_ROOT / "runs_qready_v3/jhu_resnet18_v3/resolved_config.yaml", REPO_ROOT / "runs_qready_v3/jhu_resnet18_v3/last.pt", 512),
        ("CSRNet", "csrnet", None, REPO_ROOT / "runs_c1/csrnet_sha_qready_v2/last.pt", 512),
    ]
    devices = ["Samsung Galaxy S24 (Family)", "QCS8550 (Proxy)"]
    results = []

    for m_name, kind, cfg_p, ckpt_p, sz in specs:
        if kind == "rmr":
            raw_m, _, _, _ = load_model_from_ckpt(ckpt_p, cpu, use_ema=True, config_path=str(cfg_p))
        else:
            raw_m = build_and_load_strict(kind, ckpt_p, cpu)
        disable_inplace_activations(raw_m)
        fold_conv_bn_in_place(raw_m)
        wrapped = DensityWrapper(raw_m).eval()
        onnx_p = out_dir / f"qai_{m_name.lower()}_{sz}.onnx"
        torch.onnx.export(
            wrapped, torch.randn(1, 3, sz, sz), str(onnx_p),
            opset_version=17, input_names=["image"], output_names=["density"],
        )
        import onnx
        m_onnx = onnx.load(str(onnx_p), load_external_data=True)
        onnx.save_model(m_onnx, str(onnx_p), save_as_external_data=False)

        for dev in devices:
            for prec in ("FP16", "W8A8", "W4A8"):
                try:
                    results.append(profile_one(m_name, str(onnx_p), dev, sz, sz, prec))
                except Exception as e:
                    print(f"  [WARN] {dev} | {m_name} {prec}: {e}", flush=True)
                    results.append({"device": dev, "model": m_name, "res": f"{sz}x{sz}", "prec": prec, "error": str(e)})
        del raw_m, wrapped
        gc.collect()

    (out_dir / "d2_qai_hub_npu.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'd2_qai_hub_npu.json'}")


if __name__ == "__main__":
    main()
