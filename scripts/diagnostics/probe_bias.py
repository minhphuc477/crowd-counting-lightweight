"""Bias probe: separates loss bias vs. scale/capacity vs. input-cap bottlenecks.

Modes
  crop  : non-overlapping 512x512 windows (no augmentation), model run on each crop
          (matches the training input regime). Reports Bias per crop-GT bin.
  image : full image capped at --max-size. Reports Pred/GT and Bias for
          >500 sub-bins (500-1000, 1000-2500, >2500) + Top-10 worst images (orig WxH).

Bias = mean(pred - gt) (negative = undercount), same sign as eval summary.json.
Read-only diagnostic; does not modify any metric/eval code.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402

IMG_BINS = [("<=500", 0, 500), ("500-1000", 500, 1000), ("1000-2500", 1000, 2500), (">2500", 2500, 1e18)]
CROP_BINS = [("0", -1, 0), ("1-100", 0, 100), ("100-500", 100, 500), (">500", 500, 1e18)]


def _summ(name: str, rows: list[dict]) -> None:
    if not rows:
        print(f"  {name:>10s}: n=0")
        return
    gt = np.array([r["gt"] for r in rows])
    pr = np.array([r["pred"] for r in rows])
    ratio_sum = pr.sum() / max(gt.sum(), 1e-9)
    med = float(np.median(pr[gt > 0] / gt[gt > 0])) if (gt > 0).any() else float("nan")
    print(
        f"  {name:>10s}: n={len(rows):5d} meanGT={gt.mean():9.1f} meanPred={pr.mean():9.1f} "
        f"Pred/GT(sum)={ratio_sum:.3f} medianPred/GT={med:.3f} "
        f"MAE={np.abs(pr - gt).mean():8.2f} Bias={(pr - gt).mean():+9.2f}"
    )


def _bin(rows: list[dict], lo: float, hi: float) -> list[dict]:
    return [r for r in rows if lo < r["gt"] <= hi]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--mode", choices=["crop", "image", "scale"], required=True)
    ap.add_argument("--ids", default="", help="scale mode: comma-separated sample ids")
    ap.add_argument("--scales", default="1.0,1.5,2.0,2.5,3.0", help="scale mode: zoom factors")
    ap.add_argument("--max-size", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0, help="random subset size (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--crop-batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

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
    idxs = list(range(len(ds)))
    if args.mode == "scale":
        want = [x.strip() for x in args.ids.split(",") if x.strip()]
        id2i = {str(it.get("id", "")): k for k, it in enumerate(ds.items)}
        missing = [x for x in want if x not in id2i]
        if missing:
            raise SystemExit(f"ids not in manifest: {missing}")
        idxs = [id2i[x] for x in want]
        scales = [float(x) for x in args.scales.split(",")]
        print(f"scale mode: zoom factors are relative to the max_size={args.max_size}-capped image (1.0 = normal eval)")
        print(f"{'id':>20s} {'scale':>5s} {'input WxH':>11s} {'GT':>8s} {'Pred':>9s} {'Pred/GT':>8s}")
        for i in idxs:
            s = ds[i]
            gt = float(s["target_y"].sum().item())
            for z in scales:
                x = s["image"].unsqueeze(0)
                if z != 1.0:
                    x = torch.nn.functional.interpolate(x, scale_factor=z, mode="bilinear", align_corners=False)
                try:
                    p = float(model(x.to(device))["y"].float().sum().item())
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    p = float("nan")
                print(f"{s['id']:>20s} {z:5.1f} {x.shape[-1]:>5d}x{x.shape[-2]:<5d} {gt:8.0f} {p:9.0f} {p / max(gt, 1e-9):8.3f}", flush=True)
        return
    if args.limit and args.limit < len(idxs):
        idxs = sorted(random.Random(args.seed).sample(idxs, args.limit))
    print(f"mode={args.mode} max_size={args.max_size} n_images={len(idxs)} stride={stride} ckpt={args.checkpoint}")

    rows: list[dict] = []
    for n, i in enumerate(idxs):
        s = ds[i]
        img = s["image"]
        tgt = s["target_y"].reshape(-1, s["target_y"].shape[-2], s["target_y"].shape[-1])
        if args.mode == "image":
            try:
                out = model(img.unsqueeze(0).to(device))
                pred = float(out["y"].float().sum().item())
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                pred = float("nan")
            with Image.open(s["path"]) as im0:
                ow, oh = im0.size
            rows.append({
                "id": s["id"], "gt": float(tgt.sum().item()), "pred": pred,
                "orig_w": ow, "orig_h": oh, "eval_w": s["width"], "eval_h": s["height"],
            })
        else:
            c = args.crop
            _, h, w = img.shape
            wins = [(y, x) for y in range(0, h - c + 1, c) for x in range(0, w - c + 1, c)]
            for b in range(0, len(wins), args.crop_batch):
                chunk = wins[b:b + args.crop_batch]
                batch = torch.stack([img[:, y:y + c, x:x + c] for y, x in chunk]).to(device)
                out = model(batch)
                preds = out["y"].float().sum(dim=(1, 2, 3)).cpu().tolist()
                for (y, x), p in zip(chunk, preds):
                    g = float(tgt[..., y // stride:(y + c) // stride, x // stride:(x + c) // stride].sum().item())
                    rows.append({"id": s["id"], "y": y, "x": x, "gt": g, "pred": float(p)})
        if (n + 1) % 25 == 0:
            print(f"  processed {n + 1}/{len(idxs)}", flush=True)

    rows = [r for r in rows if np.isfinite(r["pred"])]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.mode}_{args.max_size}"
    with open(out_dir / f"probe_{tag}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    print("=== SUMMARY ===")
    _summ("ALL", rows)
    if args.mode == "crop":
        for nm, lo, hi in CROP_BINS:
            _summ(nm, _bin(rows, lo, hi))
    else:
        for nm, lo, hi in IMG_BINS:
            _summ(nm, _bin(rows, lo, hi))
        dense = _bin(rows, 500, 1e18)
        _summ(">500 (all)", dense)
        print("=== Top-10 largest |err| ===")
        for r in sorted(rows, key=lambda r: -abs(r["pred"] - r["gt"]))[:10]:
            print(
                f"  {r['id']:>28s} orig={r['orig_w']}x{r['orig_h']} eval={r['eval_w']}x{r['eval_h']} "
                f"GT={r['gt']:8.0f} Pred={r['pred']:8.0f} Pred/GT={r['pred'] / max(r['gt'], 1e-9):.3f}"
            )
        top = sorted(_bin(rows, 2500, 1e18), key=lambda r: -r["gt"])[:15]
        if top:
            print("=== GT>2500 images sorted by GT (saturation check: Pred flat vs GT?) ===")
            for r in top:
                print(f"  GT={r['gt']:8.0f} Pred={r['pred']:8.0f} Pred/GT={r['pred'] / r['gt']:.3f} orig={r['orig_w']}x{r['orig_h']}")
    print(f"saved: {out_dir / f'probe_{tag}.csv'}")


if __name__ == "__main__":
    main()
