"""Export official NWPU-Crowd test set submission file from a trained checkpoint.

Writes `<image_id> <predicted_count>` lines (sorted by manifest order, e.g. 3610..5109)
compatible with the NWPU-Crowd online evaluation server.

Usage:
    python scripts/export_nwpu_submission.py \
        --checkpoint runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_nwpu_hdc_dsimr_s42/best_val_mae.pt \
        --manifest data/nwpu_test.jsonl \
        --output runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_nwpu_hdc_dsimr_s42/nwpu_test_submit.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rmr_core.data import CrowdManifestDataset, collate_eval
from rmr_v3.eval import load_model_from_ckpt


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Export NWPU-Crowd test submission (.txt)")
    ap.add_argument("--checkpoint", "--ckpt", required=True, help="Path to trained .pt checkpoint")
    ap.add_argument("--manifest", default="data/nwpu_test.jsonl", help="Path to nwpu_test.jsonl")
    ap.add_argument("--output", required=True, help="Output .txt submission path")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--use-live-weights", dest="use_ema", action="store_false", default=True)
    args = ap.parse_args()

    device = torch.device(args.device)
    model, uniform_rel, cfg, _ = load_model_from_ckpt(Path(args.checkpoint), device=device, use_ema=args.use_ema)
    d_cfg = cfg.get("data", {})
    m_cfg = cfg.get("model", {})
    stride = 2 if (m_cfg.get("subpixel_stride2") or m_cfg.get("subpixel_dm")) else int(m_cfg.get("output_stride", 4))
    norm_mode = CrowdManifestDataset.resolve_norm(m_cfg.get("backbone_name"), d_cfg.get("norm_mode", "auto"))

    ds = CrowdManifestDataset(
        args.manifest,
        train=False,
        output_stride=stride,
        data_root=d_cfg.get("data_root", "data"),
        max_size=int(d_cfg.get("max_size", 2048)),
        norm_mode=norm_mode,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_eval)

    lines: list[str] = []
    for idx, batch_list in enumerate(loader):
        sample = batch_list[0]
        img_id = str(sample.get("id", idx))
        image = sample["image"].unsqueeze(0).to(device)
        out = model(image, uniform_reliability=uniform_rel, solver_strength=0.0)
        pred = max(0.0, float(out["y"].sum().item()))
        lines.append(f"{img_id} {pred:.4f}")
        if (idx + 1) % 250 == 0 or (idx + 1) == len(ds):
            print(f"[{idx + 1}/{len(ds)}] last={img_id} pred={pred:.2f}", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {len(lines)} NWPU-Crowd test predictions to {out_path}")


if __name__ == "__main__":
    main()
