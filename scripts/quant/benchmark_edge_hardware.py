#!/usr/bin/env python3
"""Milestone D Step D1: Real Edge Hardware Benchmark (CPU ORT + RAPL, GPU pynvml, 4-bit Bit-Packing, GMACs/GBOPs)."""
from __future__ import annotations

import copy
import gc
import io
import json
import os
import resource
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from scripts.external_models.loaders import build_and_load_strict  # noqa: E402
from probe_mpq_path import disable_inplace_activations, fold_conv_bn_in_place  # noqa: E402
from probe_quantization import _center_crop, extract_density_map  # noqa: E402


class DensityWrapper(nn.Module):
    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.m(x)
        return out["y"] if isinstance(out, dict) else out


class CalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: List[np.ndarray]):
        self.input_name = input_name
        self.samples = iter(samples)

    def get_next(self):
        try:
            return {self.input_name: next(self.samples)}
        except StopIteration:
            return None


def read_rapl_uj() -> Optional[int]:
    p = Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj")
    try:
        return int(p.read_text().strip())
    except Exception:
        return None


def count_gmacs(model: nn.Module, h: int, w: int, device: torch.device) -> float:
    total_macs = 0
    hooks = []

    def _mk_hook(mod: nn.Conv2d):
        def _h(_m, _inp, out):
            nonlocal total_macs
            _, cout, oh, ow = out.shape
            k_ops = (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
            total_macs += cout * oh * ow * k_ops
        return _h

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_mk_hook(mod)))
    with torch.inference_mode():
        _ = model(torch.zeros((1, 3, h, w), device=device))
    for hk in hooks:
        hk.remove()
    return total_macs / 1e9


def pack_model_int4(model: nn.Module, out_path: Path) -> Dict[str, float]:
    """Actually pack 2xINT4 weights per uint8 byte + FP16 scales + INT32 biases (first/last 8-bit) and verify bit-unpack."""
    conv_names = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    first_n, last_n = conv_names[0], conv_names[-1]
    buf = io.BytesIO()
    max_unpack_err = 0.0

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Conv2d):
            continue
        w = mod.weight.detach().cpu().float()
        is_8b = name in (first_n, last_n)
        bits = 8 if is_8b else 4
        qmax = (1 << (bits - 1)) - 1
        qmin = -(1 << (bits - 1))
        scale = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / qmax
        q = torch.clamp(torch.round(w / scale), qmin, qmax).to(torch.int8).numpy()
        scale_f16 = scale.squeeze().numpy().astype(np.float16)

        buf.write(struct.pack("<II", bits, q.size))
        buf.write(scale_f16.tobytes())
        if bits == 8:
            packed = q.tobytes()
            buf.write(packed)
            unpacked = np.frombuffer(packed, dtype=np.int8).reshape(q.shape)
        else:
            # Shift [-8, 7] -> [0, 15], pack 2 nibbles per uint8
            u = (q.flatten().astype(np.int16) + 8).astype(np.uint8)
            if u.size % 2 == 1:
                u = np.append(u, np.uint8(8))
            packed_arr = (u[0::2] << 4) | (u[1::2] & 0x0F)
            buf.write(packed_arr.tobytes())
            hi = (packed_arr >> 4).astype(np.int16) - 8
            lo = (packed_arr & 0x0F).astype(np.int16) - 8
            unpacked = np.empty(packed_arr.size * 2, dtype=np.int8)
            unpacked[0::2] = hi
            unpacked[1::2] = lo
            unpacked = unpacked[: q.size].reshape(q.shape)

        err = float(np.max(np.abs(unpacked - q)))
        max_unpack_err = max(max_unpack_err, err)
        if mod.bias is not None:
            buf.write(mod.bias.detach().cpu().numpy().astype(np.float16).tobytes())

    raw_bytes = buf.getvalue()
    out_path.write_bytes(raw_bytes)
    assert max_unpack_err == 0.0, f"Bit-unpack mismatch: {max_unpack_err}"
    return {"packed_kb": round(len(raw_bytes) / 1024.0, 2), "max_unpack_err": max_unpack_err}


def bench_ort_cpu(onnx_path: Path, h: int, w: int, n_warmup: int = 10, n_runs: int = 50) -> Dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x = np.random.randn(1, 3, h, w).astype(np.float32)
    for _ in range(n_warmup):
        sess.run(None, {inp_name: x})

    e0 = read_rapl_uj()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    e1 = read_rapl_uj()

    mean_ms = float(np.mean(times))
    std_ms = float(np.std(times))
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    mj = round((e1 - e0) / 1000.0 / n_runs, 2) if (e0 is not None and e1 is not None and e1 > e0) else None
    return {
        "disk_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "lat_ms": round(mean_ms, 2),
        "std_ms": round(std_ms, 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
        "rss_mb": round(rss_mb, 1),
        "energy_mj": mj if mj is not None else "N/A (RAPL requires root)",
    }


def bench_gpu_pynvml(model: nn.Module, h: int, w: int, fp16: bool, device: torch.device, n_runs: int = 100) -> Dict:
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    m = copy.deepcopy(model).to(device).eval()
    x = torch.randn(1, 3, h, w, device=device)
    if fp16:
        m = m.half()
        x = x.half()

    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for _ in range(20):
            _ = m(x)
        torch.cuda.synchronize()

        powers_mw = []
        t0 = time.perf_counter()
        for i in range(n_runs):
            _ = m(x)
            if i % 10 == 0:
                powers_mw.append(pynvml.nvmlDeviceGetPowerUsage(handle))
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0

    mean_ms = (dt_s / n_runs) * 1000.0
    avg_w = float(np.mean(powers_mw)) / 1000.0
    energy_mj = avg_w * mean_ms  # W * ms = mJ
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    del m, x
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "lat_ms": round(mean_ms, 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
        "vram_mb": round(vram_mb, 1),
        "avg_w": round(avg_w, 1),
        "energy_mj": round(energy_mj, 2),
    }


def eval_real_ort_int8_jhu(onnx_int8: Path, cfg_p: Path, device: torch.device, n_eval: int = 200) -> Dict:
    sess = ort.InferenceSession(str(onnx_int8), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    import yaml
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    ds = CrowdManifestDataset(
        REPO_ROOT / "data/jhu_test.jsonl", train=False, output_stride=2,
        max_size=2048, norm_mode="imagenet",
    )
    errs = []
    for i in range(min(n_eval, len(ds))):
        s = ds[i]
        gt = float(s["target_y"].sum().item())
        x = s["image"].unsqueeze(0).numpy().astype(np.float32)
        out = sess.run(None, {inp_name: x})[0]
        pred = float(out.sum())
        errs.append(abs(pred - gt))
    return {"n_eval": len(errs), "ORT_INT8_MAE": round(float(np.mean(errs)), 2)}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = REPO_ROOT / "artifacts" / "milestone_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    cpu_model = "Unknown"
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if "model name" in line:
            cpu_model = line.split(":", 1)[1].strip()
            break

    specs = [
        ("mv4_jhu_qready", "rmr", REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/resolved_config.yaml", REPO_ROOT / "runs_fixed/diagnostics/qready_v2/jhu_mv4_s42/last.pt"),
        ("resnet18_jhu_qready", "rmr", REPO_ROOT / "runs_qready_v3/jhu_resnet18_v3/resolved_config.yaml", REPO_ROOT / "runs_qready_v3/jhu_resnet18_v3/last.pt"),
        ("csrnet_sha_qready", "csrnet", None, REPO_ROOT / "runs_c1/csrnet_sha_qready_v2/last.pt"),
        ("dmcount_qnrf_qready", "dmcount", None, REPO_ROOT / "runs_c1/dmcount_qnrf_qready/last.pt"),
    ]

    report: Dict = {"cpu_model": cpu_model, "gpu": torch.cuda.get_device_name(0), "models": {}}

    for name, kind, cfg_p, ckpt_p in specs:
        print(f"\n=== [D1 Hardware] {name} ===", flush=True)
        if kind == "rmr":
            raw_m, _, _, _ = load_model_from_ckpt(ckpt_p, device, use_ema=True, config_path=str(cfg_p))
        else:
            raw_m = build_and_load_strict(kind, ckpt_p, device)
        disable_inplace_activations(raw_m)
        fold_conv_bn_in_place(raw_m)
        raw_m.eval()
        m = DensityWrapper(raw_m).to(device).eval()

        params = sum(p.numel() for p in m.parameters())
        entry: Dict = {"params": params, "resolutions": {}}

        # Real 4-bit bit-packing
        pack_res = pack_model_int4(m, out_dir / f"{name}_w4a4_packed.bin")
        entry["packed_w4a4"] = pack_res
        print(f"  Params={params:,} | Packed W4A4={pack_res['packed_kb']} KB (unpack_err={pack_res['max_unpack_err']})", flush=True)

        # Export FP32 ONNX (dynamic H, W) + Static QDQ INT8 ONNX
        fp32_onnx = onnx_dir / f"{name}_fp32.onnx"
        int8_onnx = onnx_dir / f"{name}_int8.onnx"
        dummy = torch.randn(1, 3, 512, 512, device="cpu")
        m_cpu = copy.deepcopy(m).cpu().eval()
        torch.onnx.export(
            m_cpu, dummy, str(fp32_onnx), opset_version=17,
            input_names=["input"], output_names=["density"],
            dynamic_axes={"input": {2: "h", 3: "w"}, "density": {2: "oh", 3: "ow"}},
        )
        if name == "mv4_jhu_qready":
            cal_ds = CrowdManifestDataset(REPO_ROOT / "data/jhu_train.jsonl", train=False, output_stride=2, max_size=2048, norm_mode="imagenet")
            calib_samples = [_center_crop(cal_ds[i]["image"], 512).unsqueeze(0).numpy().astype(np.float32) for i in range(16)]
        else:
            calib_samples = [np.random.randn(1, 3, 512, 512).astype(np.float32) for _ in range(16)]
        quantize_static(
            str(fp32_onnx), str(int8_onnx), CalibReader("input", calib_samples),
            quant_format=QuantFormat.QDQ, per_channel=True,
            op_types_to_quantize=["Conv"],
            weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
        )

        for res_sz in (512, 1024):
            gmacs = round(count_gmacs(m, res_sz, res_sz, device), 3)
            gbops = {
                "FP32": round(gmacs * 32 * 32, 1),
                "W8A8": round(gmacs * 8 * 8, 1),
                "W4A8": round(gmacs * 4 * 8, 1),
                "W4A4": round(gmacs * 4 * 4, 1),
            }
            n_cpu_runs = 20 if (res_sz == 1024 and params > 10_000_000) else 50
            ort_fp32 = bench_ort_cpu(fp32_onnx, res_sz, res_sz, n_warmup=5, n_runs=n_cpu_runs)
            ort_int8 = bench_ort_cpu(int8_onnx, res_sz, res_sz, n_warmup=5, n_runs=n_cpu_runs)
            gpu_fp32 = bench_gpu_pynvml(m, res_sz, res_sz, fp16=False, device=device, n_runs=100)
            gpu_fp16 = bench_gpu_pynvml(m, res_sz, res_sz, fp16=True, device=device, n_runs=100)

            entry["resolutions"][f"{res_sz}x{res_sz}"] = {
                "GMACs": gmacs,
                "GBOPs": gbops,
                "ORT_FP32": ort_fp32,
                "ORT_INT8": ort_int8,
                "GPU_FP32": gpu_fp32,
                "GPU_FP16": gpu_fp16,
            }
            print(
                f"  [{res_sz}x{res_sz}] GMACs={gmacs} | ORT FP32={ort_fp32['lat_ms']}ms INT8={ort_int8['lat_ms']}ms | "
                f"GPU FP32={gpu_fp32['lat_ms']}ms ({gpu_fp32['energy_mj']}mJ) FP16={gpu_fp16['lat_ms']}ms ({gpu_fp16['energy_mj']}mJ)",
                flush=True,
            )

        if name == "mv4_jhu_qready":
            entry["real_ort_int8_check"] = eval_real_ort_int8_jhu(int8_onnx, cfg_p, device, n_eval=200)
            print(f"  Real ORT-INT8 MAE (200 JHU): {entry['real_ort_int8_check']}", flush=True)

        report["models"][name] = entry
        del m, m_cpu, raw_m
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "d1_hardware_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'd1_hardware_benchmark.json'}")


if __name__ == "__main__":
    main()
