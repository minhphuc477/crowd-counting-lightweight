#!/usr/bin/env python3
"""Unified Ablations A, B, C, D Runner (incremental JSON + master CSV export).
- Ablation A: FP32 Measure Anchor Design (No Anchor, Pixel MSE Only, Global Anscombe Only) on DM-Count QNRF
- Ablation B: Hinge Design (L2 vs Smooth-L1 on BL QNRF; Channel-Only vs Pixel-Only Act Hinge on DM-Count QNRF)
- Ablation C: Conditioning Epoch Curve (10, 25, 50 ep on DM-Count QNRF) + Fast LSQ-QAT Curve (5, 10, 20 ep on JHU MV4-S)
- Ablation D: Fixed Q-Ready (timm BN-folding + m_l>=1e-2 + balanced lam=0.3, lr=2e-5) on external ZIP-N & ZIP-T SHA
Saves to artifacts/milestone_e_tcsvt/ablations_abcd.json and artifacts/ablations_master.csv."""
from __future__ import annotations

import copy
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.external_models.loaders import build_and_load_strict  # noqa: E402
from probe_mpq_path import disable_inplace_activations  # noqa: E402
from run_milestone_b_diagnosis import (  # noqa: E402
    apply_rtn_inplace,
    eval_ext,
    load_manifest,
    make_calib_batches,
    xray_outliers,
)
from rmr_v3.losses.quant_ablation_losses import (  # noqa: E402
    DualHingeAblationLoss,
    FP32MeasureDistillLoss,
)

OUT_JSON = REPO_ROOT / "artifacts/milestone_e_tcsvt/ablations_abcd.json"


def save_out(out: Dict) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


def _anscombe(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * torch.sqrt(x.float().clamp(min=0.0) + 0.375)


def compute_anchor(yc: torch.Tensor, yo: torch.Tensor, mode: str, full_loss: FP32MeasureDistillLoss) -> torch.Tensor:
    if mode == "none":
        return torch.zeros((), device=yc.device)
    if mode == "full":
        return full_loss(yc, yo)[0]
    yf = yc.float()
    y0 = yo.detach().float()
    if mode == "pixel_mse":
        return F.mse_loss(yf, y0) / y0.var().clamp(min=1e-5)
    if mode == "global_anscombe":
        return F.mse_loss(_anscombe(yf.sum(dim=(1, 2, 3))), _anscombe(y0.sum(dim=(1, 2, 3))))
    raise ValueError(mode)


def run_vgg_ablation(
    tag: str,
    arch: str,
    ckpt: Path,
    train_items: List[Dict],
    test_items: List[Dict],
    calib_batches: List[torch.Tensor],
    data_root: Path,
    device: torch.device,
    *,
    epochs: int = 50,
    lr: float = 1e-4,
    anchor_mode: str = "full",
    penalty: str = "smooth_l1",
    act_mode: str = "both",
    lam_w: float = 1.5,
    lam_a: float = 1.5,
    tau_w: float = 3.0,
    tau_a: float = 3.0,
    eval_epochs: Tuple[int, ...] = (),
) -> Dict:
    from convert_qready_universal import UnlabeledCrowdCropDataset  # noqa: E402
    from torch.utils.data import DataLoader

    teacher = build_and_load_strict(arch, ckpt, device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model = build_and_load_strict(arch, ckpt, device)
    disable_inplace_activations(model)

    reg = DualHingeAblationLoss(
        model, enable_w=True, enable_a=True,
        lambda_w=lam_w, lambda_a=lam_a, tau_w=tau_w, tau_a=tau_a,
        penalty=penalty, act_mode=act_mode,
    ).to(device)
    full_anc = FP32MeasureDistillLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    ema = copy.deepcopy(model).eval()

    ds = UnlabeledCrowdCropDataset(str(data_root / "qnrf_train.jsonl"), crop_size=512, min_size=512, max_size=2048)
    loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)

    def _eval_snap(m_eval: nn.Module) -> Dict:
        m_c = copy.deepcopy(m_eval).to(device).eval()
        disable_inplace_activations(m_c)
        xr = xray_outliers(m_c, calib_batches, device)
        fp_r, fp_p = eval_ext(m_c, test_items, data_root, 512, 2048, device)
        m_c.cpu(); gc.collect(); torch.cuda.empty_cache()
        res = {
            "crest_max": xr["top3_weight"][0]["crest_max"],
            "act_max_med": xr["top3_act"][0]["max_med"],
            "FP32": fp_r,
            "RTN": {},
        }
        for btag, wb, ab in [("W4A8", 4, 8), ("W4A4", 4, 4)]:
            mq = copy.deepcopy(m_c).to(device).eval()
            disable_inplace_activations(mq)
            hooks = apply_rtn_inplace(mq, w_bits=wb, a_bits=ab, keep_first_last_8bit=True)
            qr, _ = eval_ext(mq, test_items, data_root, 512, 2048, device, fp32_preds=fp_p)
            for h in hooks:
                h.remove()
            res["RTN"][btag] = qr
            del mq; gc.collect(); torch.cuda.empty_cache()
        del m_c; gc.collect(); torch.cuda.empty_cache()
        return res

    snaps: Dict[str, Dict] = {}
    t0 = time.time()
    nan_hit = False
    for ep in range(1, epochs + 1):
        model.train()
        for xb in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.no_grad():
                yo = teacher(xb)
                if isinstance(yo, (tuple, list)):
                    yo = yo[0]
            opt.zero_grad(set_to_none=True)
            yc = model(xb)
            if isinstance(yc, (tuple, list)):
                yc = yc[0]
            l_anc = compute_anchor(yc, yo, anchor_mode, full_anc)
            l_reg, _ = reg(device)
            loss = l_anc + l_reg
            if not torch.isfinite(loss):
                nan_hit = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
        if nan_hit:
            print(f"[{tag}] NaN/Inf encountered at ep {ep}!", flush=True)
            break
        sched.step()
        if ep in eval_epochs:
            snaps[f"ep{ep}"] = _eval_snap(ema)
            print(f"[{tag} ep={ep}] FP32={snaps[f'ep{ep}']['FP32']['MAE']:.2f} W4A4={snaps[f'ep{ep}']['RTN']['W4A4']['MAE']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    reg.remove_hooks()
    final = {"nan_hit": nan_hit} if nan_hit else _eval_snap(ema)
    if snaps:
        final["epoch_curve"] = snaps
    print(f"[{tag} DONE] {json.dumps(final)[:220]}", flush=True)
    del teacher, model, ema, opt
    gc.collect(); torch.cuda.empty_cache()
    return final


def run_ablation_d_zip(device: torch.device, data_root: Path) -> Dict:
    """Fix Q-Ready on external ZIP-N & ZIP-T (timm BN-fold + m_l>=1e-2 + balanced lam=0.3, lr=2e-5)."""
    from eval_zip_qready import condition_zip, diagnose_zip, make_sha_crops, load_zip  # noqa: E402
    train_items = load_manifest(data_root / "sha_a_train_all.jsonl")
    test_items = load_manifest(data_root / "sha_a_test.jsonl")
    calib = make_sha_crops(train_items, data_root, n_samples=64, bs=8)

    out = {}
    for tag, ckpt_rel in [
        ("zip_n_sha_qready_fixed", "pretrained_external/ZIP-N/sha_best_mae.pth"),
        ("zip_t_sha_qready_fixed", "pretrained_external/ZIP-N/zip_t_sha_best_mae.pth"),
    ]:
        ckpt = REPO_ROOT / ckpt_rel
        # Condition with balanced 5x distill, lam=0.3, lr=2e-5, timm BN-fold
        teacher = load_zip(ckpt, device)
        teacher.train()
        for m in teacher.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        model = load_zip(ckpt, device)
        disable_inplace_activations(model)
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        reg = DualHingeAblationLoss(model, enable_w=True, enable_a=True, lambda_w=0.3, lambda_a=0.3, tau_w=3.5, tau_a=3.5, use_bn_fold=True).to(device)
        print(f"[{tag}] Matched Conv+BN pairs: {len(reg._conv_bn)}/{len(reg.w_convs)}", flush=True)
        anc = FP32MeasureDistillLoss().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=2e-6)
        ema = copy.deepcopy(model).eval()

        from eval_zip_qready import _open_rgb, TRANSFORM
        imgs_ram = [TRANSFORM(_open_rgb(it, data_root)) for it in train_items]
        rng = np.random.RandomState(42)
        for ep in range(1, 41):
            model.train()
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            order = rng.permutation(len(imgs_ram))
            for i in range(0, len(order), 8):
                bidx = order[i:i + 8]
                if len(bidx) < 2:
                    continue
                crops = []
                for j in bidx:
                    x = imgs_ram[j]
                    _, h, w = x.shape
                    if h < 256 or w < 256:
                        x = F.pad(x, (0, max(0, 256 - w), 0, max(0, 256 - h)))
                        _, h, w = x.shape
                    y0, x0 = rng.randint(0, h - 256 + 1), rng.randint(0, w - 256 + 1)
                    crops.append(x[:, y0:y0 + 256, x0:x0 + 256])
                xb = torch.stack(crops, dim=0).to(device)
                with torch.no_grad():
                    tz, tb, td = teacher(xb)[:3]
                    tzp, tbp = F.softmax(tz, dim=1), F.softmax(tb, dim=1)
                opt.zero_grad(set_to_none=True)
                z, b, d = model(xb)[:3]
                l_kl = F.kl_div(F.log_softmax(z, dim=1), tzp, reduction="batchmean") + F.kl_div(F.log_softmax(b, dim=1), tbp, reduction="batchmean")
                l_m, _ = anc(d, td)
                l_reg, _ = reg(device)
                loss = 5.0 * (l_kl + l_m) + l_reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.995).add_(p, alpha=0.005)
                    for be, bb in zip(ema.buffers(), model.buffers()):
                        be.copy_(bb)
            sched.step()
        reg.remove_hooks()
        res = diagnose_zip(ema, test_items, calib, data_root, device, [("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)])
        out[tag] = res
        print(f"[{tag} DONE] FP32={res['FP32']['MAE']:.2f} W4A8={res['RTN']['W4A8']['MAE']:.2f} W4A4={res['RTN']['W4A4']['MAE']:.2f} (MRR={res['RTN']['W4A4']['MRR']:.3f}, ZPR={res['RTN']['W4A4']['ZPR_pct']:.1f}%)", flush=True)
        del teacher, model, ema, opt
        gc.collect(); torch.cuda.empty_cache()
    return out


def export_csv(out: Dict) -> None:
    csv_p = REPO_ROOT / "artifacts/ablations_master.csv"
    rows = []
    for k, v in out.items():
        if not isinstance(v, dict):
            continue
        if "FP32" in v and "RTN" in v:
            rows.append({
                "ablation_id": k,
                "crest_max": v.get("crest_max", ""),
                "act_max_med": v.get("act_max_med", ""),
                "FP32_MAE": v["FP32"]["MAE"],
                "W4A8_RTN_MAE": v["RTN"].get("W4A8", {}).get("MAE", ""),
                "W4A4_RTN_MAE": v["RTN"].get("W4A4", {}).get("MAE", ""),
                "W4A4_MRR": v["RTN"].get("W4A4", {}).get("MRR", ""),
                "W4A4_ZPR_pct": v["RTN"].get("W4A4", {}).get("ZPR_pct", ""),
                "notes": "",
            })
        elif v.get("nan_hit"):
            rows.append({"ablation_id": k, "FP32_MAE": "NaN", "W4A4_RTN_MAE": "NaN", "notes": "Gradient explosion (NaN)"})
        if "epoch_curve" in v:
            for ek, ev in v["epoch_curve"].items():
                rows.append({
                    "ablation_id": f"{k}_{ek}",
                    "crest_max": ev.get("crest_max", ""),
                    "act_max_med": ev.get("act_max_med", ""),
                    "FP32_MAE": ev["FP32"]["MAE"],
                    "W4A8_RTN_MAE": ev["RTN"].get("W4A8", {}).get("MAE", ""),
                    "W4A4_RTN_MAE": ev["RTN"].get("W4A4", {}).get("MAE", ""),
                    "W4A4_MRR": ev["RTN"].get("W4A4", {}).get("MRR", ""),
                    "W4A4_ZPR_pct": ev["RTN"].get("W4A4", {}).get("ZPR_pct", ""),
                    "notes": "Conditioning epoch curve",
                })
    if rows:
        fnames = ["ablation_id", "crest_max", "act_max_med", "FP32_MAE", "W4A8_RTN_MAE", "W4A4_RTN_MAE", "W4A4_MRR", "W4A4_ZPR_pct", "notes"]
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fnames)
            w.writeheader()
            w.writerows(rows)
        print(f"Exported {len(rows)} rows to {csv_p}", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data"
    out = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}

    q_train = load_manifest(data_root / "qnrf_train.jsonl")
    q_test = load_manifest(data_root / "qnrf_test.jsonl")
    q_calib = make_calib_batches(q_train, data_root, 512, 2048, n_samples=64, bs=8)
    dm_ckpt = REPO_ROOT / "pretrained_external/DM-Count/dmcount_qnrf.pth"
    bl_ckpt = REPO_ROOT / "pretrained_external/Bayesian/bl_qnrf_official.pth"

    # Ablation A: FP32 Measure Anchor Design (DM-Count QNRF)
    for tag, amode in [("A1_dm_no_anchor", "none"), ("A2_dm_pixel_mse_only", "pixel_mse"), ("A3_dm_global_anscombe_only", "global_anscombe")]:
        if tag not in out:
            out[tag] = run_vgg_ablation(tag, "dmcount", dm_ckpt, q_train, q_test, q_calib, data_root, device, epochs=50, lr=1e-4, anchor_mode=amode)
            save_out(out); export_csv(out)

    # Ablation B: Hinge Design (L2 vs Smooth-L1 on BL QNRF; Channel-only & Pixel-only Act Hinge on DM-Count QNRF)
    if "B1_bl_l2_hinge" not in out:
        out["B1_bl_l2_hinge"] = run_vgg_ablation("B1_bl_l2_hinge", "bl", bl_ckpt, q_train, q_test, q_calib, data_root, device, epochs=50, lr=1e-5, penalty="l2", lam_w=0.5, lam_a=0.5, tau_w=3.5, tau_a=3.5)
        save_out(out); export_csv(out)
    for tag, act_m in [("B2_dm_act_channel_only", "channel"), ("B3_dm_act_pixel_only", "pixel")]:
        if tag not in out:
            out[tag] = run_vgg_ablation(tag, "dmcount", dm_ckpt, q_train, q_test, q_calib, data_root, device, epochs=50, lr=1e-4, act_mode=act_m)
            save_out(out); export_csv(out)

    # Ablation C: Conditioning Epoch Curve (10, 25, 50 ep on DM-Count QNRF)
    if "C1_dm_epoch_curve" not in out:
        out["C1_dm_epoch_curve"] = run_vgg_ablation("C1_dm_epoch_curve", "dmcount", dm_ckpt, q_train, q_test, q_calib, data_root, device, epochs=50, lr=1e-4, eval_epochs=(10, 25, 50))
        save_out(out); export_csv(out)

    # Ablation D: Fixed Q-Ready (timm BN-folding + m_l>=1e-2) on external ZIP-N & ZIP-T SHA
    if "zip_n_sha_qready_fixed" not in out:
        d_res = run_ablation_d_zip(device, data_root)
        out.update(d_res)
        save_out(out); export_csv(out)

    print("ALL ABLATIONS A-D COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
