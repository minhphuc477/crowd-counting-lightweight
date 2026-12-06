"""Publication-grade CPU latency, GFLOPs & parameter benchmark for DSIMR models.

Measures exact trainable parameter counts, exact 512x512 GFLOPs (via PyTorch FlopCounterMode),
and CPU latency using ONNX Runtime (opset 17, FP32) with automatic PyTorch CPU fallback
when onnxruntime is not installed. Records full hardware/runtime metadata.

Usage:
    python scripts/benchmark_onnx_latency.py --threads 1 --height 512 --width 512 --runs 50
"""
from __future__ import annotations

import argparse
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rmr_v3.model import RMRv3, RMRv3Config


class _DensityExportWrapper(torch.nn.Module):
    def __init__(self, model: RMRv3) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x, uniform_reliability=False, solver_strength=0.0)["y"]


DEFAULT_CONFIGS = [
    ("PlainFPN + Std (225k)", "configs/benchmarks/dsimr_matrix/m1_datasets/m1_sha_plainfpn_std_s42.yaml"),
    ("PlainFPN + DSIMR (225k)", "configs/benchmarks/dsimr_matrix/m1_datasets/m1_sha_plainfpn_dsimr_s42.yaml"),
    ("HDC-Lite + Std (229k)", "configs/benchmarks/dsimr_matrix/m3_plug_and_play/m3_sha_hdc_std_s42.yaml"),
    ("HDC-Lite + DSIMR (229k)", "configs/benchmarks/dsimr_matrix/m3_plug_and_play/m3_sha_hdc_dsimr_s42.yaml"),
    ("Nano-98k + Std (98k)", "configs/benchmarks/dsimr_matrix/m3_plug_and_play/m3_sha_nano98k_std_s42.yaml"),
    ("Nano-98k + DSIMR (98k)", "configs/benchmarks/dsimr_matrix/m3_plug_and_play/m3_sha_nano98k_dsimr_s42.yaml"),
    ("PlainFPN + CSF-MR S16", "configs/benchmarks/dsimr_matrix/m4_m5_ablations/m4_sha_csfmr_s16_s42.yaml"),
]


def _get_cpu_name() -> str:
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _measure_gflops(wrapper: torch.nn.Module, dummy: torch.Tensor) -> float:
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            _ = wrapper(dummy)
        return float(fc.get_total_flops()) / 1e9
    except Exception:
        return float("nan")


def benchmark_one(
    cfg_path: Path,
    height: int,
    width: int,
    threads: int,
    warmup: int,
    runs: int,
    use_ort: bool,
    device_str: str = "cpu",
    fp16: bool = False,
) -> dict[str, Any]:
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    m_cfg = dict(raw_cfg.get("model", {}))
    m_cfg["pretrained"] = False
    model_cfg = RMRv3Config.from_dict(m_cfg)
    model = RMRv3(model_cfg).eval()
    model.switch_to_deploy()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    wrapper = _DensityExportWrapper(model).eval()
    dummy_cpu = torch.randn(1, 3, height, width, dtype=torch.float32)
    gflops = _measure_gflops(wrapper, dummy_cpu)

    parity_max = float("nan")
    parity_sum = float("nan")
    times_ms: list[float] = []
    if device_str.startswith("cuda"):
        dev = torch.device(device_str)
        wrapper = wrapper.to(dev)
        dummy = dummy_cpu.to(dev)
        if fp16:
            wrapper = wrapper.half()
            dummy = dummy.half()
        with torch.inference_mode():
            for _ in range(warmup):
                _ = wrapper(dummy)
            torch.cuda.synchronize(dev)
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            for _ in range(runs):
                starter.record()
                _ = wrapper(dummy)
                ender.record()
                torch.cuda.synchronize(dev)
                times_ms.append(float(starter.elapsed_time(ender)))
    elif use_ort:
        import onnxruntime as ort

        with torch.inference_mode():
            ref_y = wrapper(dummy_cpu).numpy()
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "model.onnx"
            torch.onnx.export(
                wrapper,
                dummy_cpu,
                str(onnx_path),
                input_names=["image"],
                output_names=["density"],
                opset_version=17,
                do_constant_folding=True,
            )
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            inp_np = dummy_cpu.numpy()
            ort_y = sess.run(None, {"image": inp_np})[0]
            parity_max = float(np.max(np.abs(ref_y - ort_y)))
            parity_sum = float(abs(float(ref_y.sum()) - float(ort_y.sum())))
            for _ in range(warmup):
                sess.run(None, {"image": inp_np})
            for _ in range(runs):
                t0 = time.perf_counter()
                sess.run(None, {"image": inp_np})
                times_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        torch.set_num_threads(threads)
        with torch.inference_mode():
            for _ in range(warmup):
                _ = wrapper(dummy_cpu)
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = wrapper(dummy_cpu)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    p50 = float(np.median(arr))
    return {
        "params": params,
        "gflops": gflops,
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "p50_ms": p50,
        "p95_ms": float(np.percentile(arr, 95)),
        "fps_p50": 1000.0 / max(p50, 1e-6),
        "parity_max": parity_max,
        "parity_sum": parity_sum,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU/GPU latency, GFLOPs & parameter benchmark")
    ap.add_argument("--device", default="cpu", help="cpu or cuda / cuda:0")
    ap.add_argument("--fp16", action="store_true", default=False, help="Use FP16 precision on CUDA")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--backend", choices=("auto", "onnx", "torch"), default="auto")
    ap.add_argument(
        "--multi-res",
        action="store_true",
        default=False,
        help="Report exact GFLOPs at 512x512, 1024x768 (FFNet/LMSFFNet), and 1920x1080 (ZIP) alongside latency",
    )
    ap.add_argument("--configs", nargs="*", default=None, help="Optional list of config YAML paths")
    args = ap.parse_args()

    use_ort = False
    if args.device.startswith("cuda"):
        gpu_name = torch.cuda.get_device_name(torch.device(args.device)) if torch.cuda.is_available() else "N/A"
        prec = "FP16" if args.fp16 else "FP32"
        hw_line = f"GPU: {gpu_name}"
        runtime_str = f"PyTorch {torch.__version__} CUDA ({prec}, inference_mode, cuda.Event)"
    else:
        hw_line = f"CPU: {_get_cpu_name()}"
        runtime_str = f"PyTorch {torch.__version__} CPU (FP32, inference_mode)"
        if args.backend in ("auto", "onnx"):
            try:
                import onnxruntime as ort
                use_ort = True
                runtime_str = f"ONNX Runtime {ort.__version__} (FP32, opset 17, ORT_ENABLE_ALL)"
            except ImportError:
                if args.backend == "onnx":
                    raise

    items = (
        [(Path(p).stem, p) for p in args.configs]
        if args.configs
        else DEFAULT_CONFIGS
    )
    print(hw_line)
    print(f"Runtime: {runtime_str} | Threads: {args.threads} | Input: 1x3x{args.height}x{args.width} | Warmup={args.warmup}, Runs={args.runs}\n")
    if args.multi_res:
        print("| Model Variant | Params | GFLOPs (512²) | GFLOPs (1024×768) | GFLOPs (1920×1080) | Median p50 (ms) | p95 (ms) | Mean ± Std (ms) | FPS (p50) | ONNX Δsum |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    else:
        print("| Model Variant | Params | GFLOPs | Median p50 (ms) | p95 (ms) | Mean ± Std (ms) | FPS (p50) | ONNX Δsum |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, cfg_str in items:
        res = benchmark_one(
            Path(cfg_str), args.height, args.width, args.threads, args.warmup, args.runs,
            use_ort=use_ort, device_str=args.device, fp16=args.fp16,
        )
        gf = f"{res['gflops']:.2f}" if np.isfinite(res["gflops"]) else "N/A"
        ds = f"{res['parity_sum']:.2e}" if np.isfinite(res["parity_sum"]) else "—"
        if args.multi_res:
            raw_cfg = yaml.safe_load(Path(cfg_str).read_text(encoding="utf-8"))
            m_cfg = dict(raw_cfg.get("model", {}))
            m_cfg["pretrained"] = False
            mdl = RMRv3(RMRv3Config.from_dict(m_cfg)).eval()
            mdl.switch_to_deploy()
            wrap = _DensityExportWrapper(mdl).eval()
            gf_512 = _measure_gflops(wrap, torch.randn(1, 3, 512, 512))
            gf_768 = _measure_gflops(wrap, torch.randn(1, 3, 768, 1024))
            gf_1080 = _measure_gflops(wrap, torch.randn(1, 3, 1080, 1920))
            print(f"| {label} | {res['params']:,} | {gf_512:.2f} | {gf_768:.2f} | {gf_1080:.2f} | {res['p50_ms']:.2f} | {res['p95_ms']:.2f} | {res['mean_ms']:.2f} ± {res['std_ms']:.2f} | {res['fps_p50']:.1f} | {ds} |")
        else:
            print(f"| {label} | {res['params']:,} | {gf} | {res['p50_ms']:.2f} | {res['p95_ms']:.2f} | {res['mean_ms']:.2f} ± {res['std_ms']:.2f} | {res['fps_p50']:.1f} | {ds} |")


if __name__ == "__main__":
    main()
