"""Oracle Scale-Passband Probe: evaluates fixed zoom scales on a test set.

Saves an N x len(scales) CSV of Pred(s) and computes:
1. Static MAE, RMSE, Bias at each scale s.
2. Oracle MAE (best s* per image) and gap to baseline 1.0x.
3. Distribution of optimal s* by density bin (<=100, 100-500, >500).
4. Self-supervised scale-selection heuristics (no GT):
   - argmax_s Pred(s)
   - min-variance/consistency: scale minimizing sum_{s' != s} |Pred(s) - Pred(s')|
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--scales", default="0.5,0.75,1.0,1.5,2.0")
    ap.add_argument("--max-size", type=int, default=2048)
    ap.add_argument("--max-eval-side", type=int, default=4096, help="OOM safety cap on zoomed side")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    scales = [float(x) for x in args.scales.split(",")]
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model, _, cfg, _ = load_model_from_ckpt(Path(args.checkpoint), device, use_ema=True, config_path=args.config)
    model.eval()
    mc = model.cfg
    stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
    d_cfg = cfg.get("data", {})
    norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))
    ds = CrowdManifestDataset(
        Path(args.manifest), train=False, output_stride=stride,
        data_root=d_cfg.get("data_root"), max_size=args.max_size, norm_mode=norm_mode,
    )
    n_total = min(len(ds), args.limit) if args.limit > 0 else len(ds)
    print(f"oracle_scale_sweep: manifest={args.manifest} n={n_total} scales={scales} max_size={args.max_size}", flush=True)

    rows: list[dict] = []
    for i in range(n_total):
        s = ds[i]
        gt = float(s["target_y"].sum().item())
        img0 = s["image"].unsqueeze(0)
        h0, w0 = img0.shape[-2:]
        rec: dict = {"id": s["id"], "gt": gt, "base_w": w0, "base_h": h0}
        for z in scales:
            key = f"p_{z:g}"
            if z == 1.0:
                x = img0
            else:
                th = max(16, int(round(h0 * z)))
                tw = max(16, int(round(w0 * z)))
                if max(th, tw) > args.max_eval_side:
                    rec[key] = float("nan")
                    continue
                x = F.interpolate(img0, size=(th, tw), mode="bilinear", align_corners=False)
            try:
                p = float(model(x.to(device))["y"].float().sum().item())
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                p = float("nan")
            rec[key] = p
        rows.append(rec)
        if (i + 1) % 100 == 0 or (i + 1) == n_total:
            print(f"  processed {i + 1}/{n_total}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "oracle_scale_table.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    keys = [f"p_{z:g}" for z in scales]
    gt_arr = np.array([r["gt"] for r in rows], dtype=np.float64)
    P = np.array([[r[k] for k in keys] for r in rows], dtype=np.float64)

    print("\n=== 1. Static MAE / RMSE / Bias per scale ===")
    for j, z in enumerate(scales):
        valid = np.isfinite(P[:, j])
        err = P[valid, j] - gt_arr[valid]
        print(
            f"  s={z:4.2f}x (n={valid.sum():4d}/{n_total}): "
            f"MAE={np.abs(err).mean():7.2f}  RMSE={np.sqrt((err**2).mean()):7.2f}  Bias={err.mean():+7.2f}"
        )

    abs_err = np.where(np.isfinite(P), np.abs(P - gt_arr[:, None]), np.inf)
    best_idx = np.argmin(abs_err, axis=1)
    oracle_ae = abs_err[np.arange(len(rows)), best_idx]
    valid_or = np.isfinite(oracle_ae)
    print("\n=== 2. Oracle Upper Bound ===")
    print(f"  Oracle MAE = {oracle_ae[valid_or].mean():.2f} (n={valid_or.sum()}/{n_total})")
    if 1.0 in scales:
        j1 = scales.index(1.0)
        v1 = valid_or & np.isfinite(P[:, j1])
        base_mae = np.abs(P[v1, j1] - gt_arr[v1]).mean()
        print(f"  1.0x   MAE = {base_mae:.2f}  |  Oracle gap = {oracle_ae[v1].mean() - base_mae:+.2f}")

    print("\n=== 3. Optimal scale s* distribution by GT bin ===")
    for name, lo, hi in [("<=100", -1, 100), ("100-500", 100, 500), (">500", 500, 1e18)]:
        m = (gt_arr > lo) & (gt_arr <= hi) & valid_or
        if not m.any():
            continue
        counts = [(f"{z:g}x", int((best_idx[m] == j).sum())) for j, z in enumerate(scales)]
        dist = "  ".join(f"{k}:{v}" for k, v in counts)
        print(f"  {name:>8s} (n={int(m.sum()):4d}): {dist}")

    print("\n=== 4. Self-supervised heuristics (NO GT) ===")
    P_safe_max = np.where(np.isfinite(P), P, -np.inf)
    idx_argmax = np.argmax(P_safe_max, axis=1)
    ae_argmax = abs_err[np.arange(len(rows)), idx_argmax]
    v_am = np.isfinite(ae_argmax)
    print(f"  argmax_s Pred(s)    MAE = {ae_argmax[v_am].mean():.2f}  match_s*={(idx_argmax[v_am] == best_idx[v_am]).mean()*100:.1f}%")

    # Consistency heuristic: scale with smallest mean |Pred(s) - Pred(s')|
    cons_idx = np.zeros(len(rows), dtype=int)
    for i in range(len(rows)):
        row = P[i]
        fin = np.isfinite(row)
        if not fin.any():
            cons_idx[i] = 0
            continue
        dists = np.array([
            np.mean(np.abs(row[j] - row[fin])) if fin[j] else np.inf
            for j in range(len(scales))
        ])
        cons_idx[i] = int(np.argmin(dists))
    ae_cons = abs_err[np.arange(len(rows)), cons_idx]
    v_c = np.isfinite(ae_cons)
    print(f"  min-consistency     MAE = {ae_cons[v_c].mean():.2f}  match_s*={(cons_idx[v_c] == best_idx[v_c]).mean()*100:.1f}%")
    print(f"\nsaved: {csv_path}")


if __name__ == "__main__":
    main()
