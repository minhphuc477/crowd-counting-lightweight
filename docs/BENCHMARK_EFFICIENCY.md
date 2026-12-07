# Verified Efficiency & Latency Benchmark Table (`DSIMR` Publication Matrix)

All numbers below are directly measured via [scripts/benchmark_onnx_latency.py](../scripts/benchmark_onnx_latency.py) with exact `FlopCounterMode` GFLOPs, ONNX-vs-PyTorch numerical parity (`ONNX Δsum <= 3.05e-5`), and `p50` / `p95` latency distributions.

---

## 1. Ubuntu Server — CPU 1-Thread (`Intel(R) Core(TM) i7-14700`, `taskset -c 0`, ONNX Runtime `1.19.2`, FP32, opset 17, `ORT_ENABLE_ALL`, `512×512`, `warmup=50, runs=200`)

| Model Variant | Params | GFLOPs (`512²`) | GFLOPs (`1024×768`) | GFLOPs (`1920×1080`) | Median `p50` (ms) | `p95` (ms) | Mean ± Std (ms) | FPS (`p50`) | ONNX `Δsum` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PlainFPN + Std | 225,220 | 1.47 | 4.42 | 11.74 | 25.03 | 26.56 | 24.94 ± 1.11 | 40.0 | `0.00e+00` |
| **PlainFPN + DSIMR** | **225,318** (`+98`) | **1.48** | **4.43** | **11.76** | **27.50** | **29.44** | **27.54 ± 1.21** | **36.4** | `0.00e+00` |
| HDC-Lite + Std | 229,204 | 1.48 | 4.44 | 11.80 | 27.10 | 37.42 | 27.78 ± 3.85 | 36.9 | `0.00e+00` |
| **HDC-Lite + DSIMR** | **229,302** (`+98`) | **1.48** | **4.45** | **11.82** | **28.12** | **30.10** | **28.23 ± 1.03** | **35.6** | `3.05e-05` |
| Nano-98k + Std | 97,748 | 0.67 | 2.02 | 5.38 | 15.26 | 16.02 | 15.26 ± 0.50 | 65.5 | `0.00e+00` |
| **Nano-98k + DSIMR** | **97,814** (`+66`) | **0.68** | **2.03** | **5.39** | **14.72** | **21.73** | **15.58 ± 2.56** | **67.9** | `0.00e+00` |
| PlainFPN + CSF-MR S16 | 229,302 | 1.48 | 4.44 | 11.80 | 26.59 | 34.39 | 27.30 ± 3.59 | 37.6 | `3.05e-05` |

---

## 2. Ubuntu Server — NVIDIA GeForce RTX 5070 Ti (`PyTorch 2.8.0+cu128`, `cuda.Event`, `inference_mode`)

| Model Variant | `512²` FP32 `p50` / `p95` (FPS) | `512²` FP16 `p50` / `p95` (FPS) | `1080p` FP32 `p50` / `p95` (FPS) | `1080p` FP16 `p50` / `p95` (FPS) | `DSIMR` Overhead (`1080p` FP16) |
|---|---:|---:|---:|---:|---:|
| PlainFPN + Std | 0.80 / 0.80 ms (1,251.7) | 0.80 / 0.81 ms (1,248.0) | 23.05 / 30.10 ms (43.4) | 8.48 / 10.65 ms (117.9) | — |
| **PlainFPN + DSIMR** | **0.82 / 0.83 ms (1,220.0)** | **0.82 / 0.83 ms (1,217.4)** | **22.34 / 28.41 ms (44.8)** | **8.64 / 12.20 ms (115.8)** | **`+0.16 ms` (`+1.9%`)** |
| HDC-Lite + Std | 0.86 / 0.87 ms (1,162.4) | 0.87 / 0.87 ms (1,153.9) | 21.07 / 28.93 ms (47.5) | 8.47 / 10.62 ms (118.0) | — |
| **HDC-Lite + DSIMR** | **0.89 / 1.03 ms (1,127.7)** | **0.89 / 0.90 ms (1,125.0)** | **22.33 / 29.04 ms (44.8)** | **8.64 / 10.35 ms (115.8)** | **`+0.17 ms` (`+2.0%`)** |
| Nano-98k + Std | 0.71 / 1.40 ms (1,417.9) | 0.79 / 0.80 ms (1,267.2) | 8.20 / 10.42 ms (121.9) | 7.61 / 9.51 ms (131.5) | — |
| **Nano-98k + DSIMR** | **0.73 / 0.83 ms (1,371.8)** | **0.81 / 0.82 ms (1,232.2)** | **8.30 / 10.64 ms (120.5)** | **7.69 / 10.14 ms (130.0)** | **`+0.08 ms` (`+1.1%`)** |
| PlainFPN + CSF-MR S16 | 0.89 / 7.19 ms (1,129.8) | 0.90 / 0.91 ms (1,106.5) | 22.85 / 29.29 ms (43.8) | 8.62 / 11.03 ms (116.0) | — |

---

## 3. Windows Laptop — NVIDIA GeForce RTX 3050 Ti Laptop GPU (`PyTorch 2.6.0+cu124`, `cuda.Event`)

| Model Variant | `512²` FP32 `p50` (FPS) | `1080p` FP32 `p50` (FPS) | `1080p` FP16 `p50` (FPS) |
|---|---:|---:|---:|
| PlainFPN + Std | 12.92 ms (77.4) | 61.34 ms (16.3) | 29.84 ms (33.5) |
| **PlainFPN + DSIMR** | **13.65 ms (73.3)** | **51.78 ms (19.3)** | **31.25 ms (32.0)** |
| HDC-Lite + Std | 14.47 ms (69.1) | 51.01 ms (19.6) | 32.13 ms (31.1) |
| **HDC-Lite + DSIMR** | **15.58 ms (64.2)** | **52.42 ms (19.1)** | **32.51 ms (30.8)** |
| Nano-98k + Std | 13.22 ms (75.6) | 35.49 ms (28.2) | 23.96 ms (41.7) |
| **Nano-98k + DSIMR** | **13.95 ms (71.7)** | **36.73 ms (27.2)** | **24.21 ms (41.3)** |
