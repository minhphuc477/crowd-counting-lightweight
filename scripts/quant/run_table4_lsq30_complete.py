#!/usr/bin/env python3
"""Complete 30-Epoch Label-Free W4A4 FixedLSQ-QAT across ALL Table IV External Models:
  --part vgg : DM-Count (KURE, TWEO), BL (KURE, TWEO), CSRNet (Orig, KURE, TWEO, Q-Ready)
  --part p2p : P2PNet SHA (Orig, KURE, TWEO, Q-Ready)
  --part pet : PET SHA (Orig, KURE, TWEO, Q-Ready)
Saves incrementally to artifacts/milestone_e_tcsvt/table4_lsq30_{part}.json.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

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

from convert_qready_universal import (  # noqa: E402
    FixedLSQQuantConv2d,
    FP32MeasureDistillLoss,
    UnlabeledCrowdCropDataset,
    load_verified_model,
    update_ema,
    wrap_model_for_fixed_lsq,
)
from run_milestone_b_diagnosis import eval_ext, load_manifest  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def verify_all_fixed_lsq(model: nn.Module) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, FixedLSQQuantConv2d):
            m.verify_hard()
            n += 1
    assert n > 0, "No FixedLSQQuantConv2d layers found!"
    return n


def run_vgg_one(
    tag: str,
    arch: str,
    orig_ckpt: str,
    init_ckpt: str,
    train_manifest: str,
    test_manifest: str,
    dataset_name: str,
    device: torch.device,
    epochs: int = 30,
    lr: float = 2e-5,
    lr_scale: float = 2e-3,
    bs: int = 8,
) -> Dict:
    print(f"\n>>> [LSQ30 VGG] {tag} ({arch}) lr={lr} lr_scale={lr_scale}", flush=True)
    teacher = load_verified_model(arch, orig_ckpt, device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    init_model = load_verified_model(arch, init_ckpt, device)

    train_ds = UnlabeledCrowdCropDataset(
        REPO_ROOT / train_manifest, REPO_ROOT / "data",
        crop_size=512, min_size=512, max_size=2048,
    )
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    calib = []
    for bi, xb in enumerate(loader):
        calib.append(xb.to(device))
        if bi >= 7:
            break
    model = wrap_model_for_fixed_lsq(init_model, calib, w_bits=4, a_bits=4).to(device)
    del init_model, calib
    gc.collect()
    torch.cuda.empty_cache()

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    scale_params = [p for n, p in model.named_parameters() if n.endswith(("w_scale", "a_scale"))]
    weight_params = [p for n, p in model.named_parameters() if not n.endswith(("w_scale", "a_scale"))]
    opt = torch.optim.AdamW(
        [
            {"params": weight_params, "lr": lr, "weight_decay": 0.0},
            {"params": scale_params, "lr": lr_scale, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    distill = FP32MeasureDistillLoss().to(device)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for xb in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.no_grad():
                yo = teacher(xb)
                if isinstance(yo, tuple):
                    yo = yo[0]
            opt.zero_grad(set_to_none=True)
            yc = model(xb)
            if isinstance(yc, tuple):
                yc = yc[0]
            loss, _ = distill(yc, yo)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model, decay=0.995)
            tot += float(loss.item())
            nb += 1
        sched.step()
        if ep in (1, 15, epochs):
            print(f"  Ep {ep:02d}/{epochs} | distill={tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    n_hard = verify_all_fixed_lsq(ema)
    test_items = load_manifest(REPO_ROOT / test_manifest)
    min_sz, max_sz = (512, 2048) if dataset_name == "qnrf" else (None, None)
    fp32_res, fp32_p = eval_ext(teacher, test_items, REPO_ROOT / "data", min_sz, max_sz, device)
    teacher.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    q_res, _ = eval_ext(ema, test_items, REPO_ROOT / "data", min_sz, max_sz, device, fp32_preds=fp32_p)
    print(f"  [DONE {tag}] verified={n_hard} | FP32={fp32_res['MAE']:.2f} | W4A4_LSQ30={q_res['MAE']:.2f} | MRR={q_res['MRR']:.4f} | ZPR={q_res['ZPR_pct']:.1f}%", flush=True)

    save_dir = REPO_ROOT / "runs_e_tcsvt" / f"lsq30_{tag}"
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"ema_model": ema.state_dict()}, save_dir / "last.pt")

    del teacher, model, ema
    gc.collect()
    torch.cuda.empty_cache()
    return {"FP32": fp32_res, "W4A4_LSQ30": q_res, "verified_hard": n_hard}


def run_p2p_all(device: torch.device, out_path: Path) -> None:
    if str(Path("/tmp/p2pnet_repo")) not in sys.path:
        sys.path.insert(0, "/tmp/p2pnet_repo")
    from eval_p2pnet_qready import TRANSFORM, _open_rgb, build_and_load_p2pnet, eval_p2pnet

    data_root = REPO_ROOT / "data"
    train_items = load_manifest(REPO_ROOT / "data/sha_a_train_all.jsonl")
    test_items = load_manifest(REPO_ROOT / "data/sha_a_test.jsonl")
    orig_ckpt = REPO_ROOT / "pretrained_external/P2PNet/SHTechA.pth"

    imgs_ram = [TRANSFORM(_open_rgb(it, data_root)) for it in train_items]
    rng = np.random.RandomState(42)
    calib = []
    for i in range(0, 32, 8):
        crops = []
        for j in range(i, i + 8):
            x = imgs_ram[j % len(imgs_ram)]
            _, h, w = x.shape
            if h < 256 or w < 256:
                x = F.pad(x, (0, max(0, 256 - w), 0, max(0, 256 - h)))
                _, h, w = x.shape
            crops.append(x[:, (h - 256) // 2 : (h - 256) // 2 + 256, (w - 256) // 2 : (w - 256) // 2 + 256])
        calib.append(torch.stack(crops, dim=0).to(device))

    teacher = build_and_load_p2pnet(orig_ckpt, device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    fp32_res, fp32_p = eval_p2pnet(teacher, test_items, data_root, device)

    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    specs = [
        ("p2pnet_orig", orig_ckpt),
        ("p2pnet_kure", REPO_ROOT / "runs_e_tcsvt/p2pnet_sha_kure/last.pt"),
        ("p2pnet_tweo", REPO_ROOT / "runs_e_tcsvt/p2pnet_sha_tweo/last.pt"),
        ("p2pnet_qready", REPO_ROOT / "runs_e_tcsvt/p2pnet_sha_qready/last.pt"),
    ]
    for tag, ckpt in specs:
        if tag in results:
            continue
        print(f"\n>>> [LSQ30 P2PNet] {tag}", flush=True)
        init_m = build_and_load_p2pnet(ckpt, device)
        model = wrap_model_for_fixed_lsq(init_m, calib, w_bits=4, a_bits=4).to(device)
        del init_m
        ema = copy.deepcopy(model).eval()
        scale_p = [p for n, p in model.named_parameters() if n.endswith(("w_scale", "a_scale"))]
        weight_p = [p for n, p in model.named_parameters() if not n.endswith(("w_scale", "a_scale"))]
        opt = torch.optim.AdamW([{"params": weight_p, "lr": 2e-5, "weight_decay": 0.0}, {"params": scale_p, "lr": 1e-3, "weight_decay": 0.0}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=2e-6)
        t0 = time.time()
        for ep in range(1, 31):
            model.train()
            order = rng.permutation(len(imgs_ram))
            tot, nb = 0.0, 0
            for i in range(0, len(order), 8):
                bidx = order[i : i + 8]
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
                    crops.append(x[:, y0 : y0 + 256, x0 : x0 + 256])
                xb = torch.stack(crops, dim=0).to(device)
                with torch.no_grad():
                    to = teacher(xb)
                    tp = F.softmax(to["pred_logits"], dim=-1)
                    tpts = to["pred_points"]
                opt.zero_grad(set_to_none=True)
                o = model(xb)
                loss = F.kl_div(F.log_softmax(o["pred_logits"], dim=-1), tp, reduction="batchmean") + 0.05 * F.smooth_l1_loss(o["pred_points"], tpts, beta=1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                update_ema(ema, model, decay=0.995)
                tot += float(loss.item())
                nb += 1
            sched.step()
            if ep in (1, 15, 30):
                print(f"  Ep {ep:02d}/30 | loss={tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        n_hard = verify_all_fixed_lsq(ema)
        q_res, _ = eval_p2pnet(ema, test_items, data_root, device, fp32_preds=fp32_p)
        print(f"  [DONE {tag}] verified={n_hard} | W4A4_LSQ30={q_res['MAE']:.2f} | MRR={q_res['MRR']:.4f} | ZPR={q_res['ZPR_pct']:.1f}%", flush=True)
        results[tag] = {"FP32": fp32_res, "W4A4_LSQ30": q_res, "verified_hard": n_hard}
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        del model, ema
        gc.collect()
        torch.cuda.empty_cache()


def run_pet_all(device: torch.device, out_path: Path) -> None:
    if str(Path("/tmp/pet_repo")) not in sys.path:
        sys.path.insert(0, "/tmp/pet_repo")
    from eval_pet_qready import TRANSFORM, _open_rgb, build_and_load_pet, eval_pet
    from util.misc import nested_tensor_from_tensor_list

    data_root = REPO_ROOT / "data"
    train_items = load_manifest(REPO_ROOT / "data/sha_a_train_all.jsonl")
    test_items = load_manifest(REPO_ROOT / "data/sha_a_test.jsonl")
    orig_ckpt = REPO_ROOT / "pretrained_external/PET/SHA_model.pth"

    imgs_ram = [TRANSFORM(_open_rgb(it, data_root)) for it in train_items]
    rng = np.random.RandomState(42)
    calib = []
    for i in range(0, 16, 4):
        crops = []
        for j in range(i, i + 4):
            x = imgs_ram[j % len(imgs_ram)]
            _, h, w = x.shape
            if h < 256 or w < 256:
                x = F.pad(x, (0, max(0, 256 - w), 0, max(0, 256 - h)))
                _, h, w = x.shape
            crops.append(x[:, (h - 256) // 2 : (h - 256) // 2 + 256, (w - 256) // 2 : (w - 256) // 2 + 256])
        calib.append(nested_tensor_from_tensor_list(crops).to(device))

    teacher = build_and_load_pet(orig_ckpt, device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    fp32_res, fp32_p = eval_pet(teacher, test_items, data_root, device)

    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    specs = [
        ("pet_orig", orig_ckpt),
        ("pet_kure", REPO_ROOT / "runs_e_tcsvt/pet_sha_kure/last.pt"),
        ("pet_tweo", REPO_ROOT / "runs_e_tcsvt/pet_sha_tweo/last.pt"),
        ("pet_qready", REPO_ROOT / "runs_e_tcsvt/pet_sha_qready/last.pt"),
    ]
    for tag, ckpt in specs:
        if tag in results:
            continue
        print(f"\n>>> [LSQ30 PET] {tag}", flush=True)
        init_m = build_and_load_pet(ckpt, device)
        # Wrap backbone + input_proj Conv2d via calib forward on backbone
        model = copy.deepcopy(init_m).eval()
        from probe_mpq_path import disable_inplace_activations
        from probe_quantization import ActivationObserver, fold_conv_bn_in_place
        from convert_qready_universal import compute_wide_mse_weight_scale

        disable_inplace_activations(model)
        fold_conv_bn_in_place(model)
        convs = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
        first_n, last_n = convs[0], convs[-1]
        observers: Dict[str, ActivationObserver] = {}
        hooks = []
        for n, m in model.named_modules():
            if isinstance(m, nn.Conv2d):
                ob = ActivationObserver(bits=8 if n in (first_n, last_n) else 4, method="mse")
                observers[n] = ob
                hooks.append(m.register_forward_pre_hook(lambda _m, inp, o=ob: o.observe(inp[0].detach().float())))
        with torch.no_grad():
            for s in calib:
                fs, _ = model.backbone(s)
                _ = model.input_proj[0](fs["4x"].tensors)
                _ = model.input_proj[1](fs["8x"].tensors)
        for h in hooks:
            h.remove()

        def _rep(parent: nn.Module, pref: str = ""):
            for cn, ch in list(parent.named_children()):
                fn = f"{pref}.{cn}" if pref else cn
                if isinstance(ch, nn.Conv2d) and fn in observers:
                    wb, ab = (8, 8) if fn in (first_n, last_n) else (4, 4)
                    ws = compute_wide_mse_weight_scale(ch.weight, wb, alpha_min=0.15)
                    ob = observers[fn]
                    ob.finalize()
                    a_s = float(ob.scale) if ob.scale is not None else 0.1
                    a_z = float(ob.zero_point) if ob.zero_point is not None else 0.0
                    setattr(parent, cn, FixedLSQQuantConv2d(ch, wb, ab, ws, a_s, a_z))
                else:
                    _rep(ch, fn)

        _rep(model)
        model = model.to(device)
        del init_m
        ema = copy.deepcopy(model).eval()
        scale_p = [p for n, p in model.named_parameters() if n.endswith(("w_scale", "a_scale"))]
        weight_p = [p for n, p in model.named_parameters() if not n.endswith(("w_scale", "a_scale"))]
        opt = torch.optim.AdamW([{"params": weight_p, "lr": 1e-5, "weight_decay": 0.0}, {"params": scale_p, "lr": 5e-4, "weight_decay": 0.0}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-6)
        t0 = time.time()
        for ep in range(1, 31):
            model.train()
            order = rng.permutation(len(imgs_ram))
            tot, nb = 0.0, 0
            for i in range(0, len(order), 4):
                bidx = order[i : i + 4]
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
                    crops.append(x[:, y0 : y0 + 256, x0 : x0 + 256])
                samples = nested_tensor_from_tensor_list(crops).to(device)
                with torch.no_grad():
                    tf, _ = teacher.backbone(samples)
                    tf4 = teacher.input_proj[0](tf["4x"].tensors)
                    tf8 = teacher.input_proj[1](tf["8x"].tensors)
                opt.zero_grad(set_to_none=True)
                fs, _ = model.backbone(samples)
                f4 = model.input_proj[0](fs["4x"].tensors)
                f8 = model.input_proj[1](fs["8x"].tensors)
                loss = 10.0 * (F.mse_loss(f4, tf4) / tf4.var().clamp(min=1e-5) + F.mse_loss(f8, tf8) / tf8.var().clamp(min=1e-5))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                update_ema(ema, model, decay=0.995)
                tot += float(loss.item())
                nb += 1
            sched.step()
            if ep in (1, 15, 30):
                print(f"  Ep {ep:02d}/30 | loss={tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        n_hard = verify_all_fixed_lsq(ema)
        q_res, _ = eval_pet(ema, test_items, data_root, device, fp32_preds=fp32_p)
        print(f"  [DONE {tag}] verified={n_hard} | W4A4_LSQ30={q_res['MAE']:.2f} | MRR={q_res['MRR']:.4f} | ZPR={q_res['ZPR_pct']:.1f}%", flush=True)
        results[tag] = {"FP32": fp32_res, "W4A4_LSQ30": q_res, "verified_hard": n_hard}
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        del model, ema
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=["vgg", "p2p", "pet"])
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = REPO_ROOT / "artifacts" / "milestone_e_tcsvt"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"table4_lsq30_{args.part}.json"

    if args.part == "vgg":
        results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        specs = [
            ("dmcount_kure", "dmcount", "pretrained_external/DM-Count/dmcount_qnrf.pth", "runs_c1/dmcount_qnrf_kure/last.pt", "data/qnrf_train.jsonl", "data/qnrf_test.jsonl", "qnrf", 2e-5, 2e-3),
            ("dmcount_tweo", "dmcount", "pretrained_external/DM-Count/dmcount_qnrf.pth", "runs_e2/dmcount_tweo_cvpr26/last.pt", "data/qnrf_train.jsonl", "data/qnrf_test.jsonl", "qnrf", 2e-5, 2e-3),
            ("bl_kure", "bl", "pretrained_external/Bayesian/bl_qnrf_official.pth", "runs_c1/bl_qnrf_kure/last.pt", "data/qnrf_train.jsonl", "data/qnrf_test.jsonl", "qnrf", 2e-5, 2e-3),
            ("bl_tweo", "bl", "pretrained_external/Bayesian/bl_qnrf_official.pth", "runs_e_tcsvt/bl_qnrf_tweo_cvpr26/last.pt", "data/qnrf_train.jsonl", "data/qnrf_test.jsonl", "qnrf", 2e-5, 2e-3),
            ("csrnet_orig", "csrnet", "pretrained_external/CSRNet/csrnet_sha_official.pth.tar", "pretrained_external/CSRNet/csrnet_sha_official.pth.tar", "data/sha_a_train_all.jsonl", "data/sha_a_test.jsonl", "sha", 1e-5, 5e-4),
            ("csrnet_kure", "csrnet", "pretrained_external/CSRNet/csrnet_sha_official.pth.tar", "runs_c1/csrnet_sha_kure/last.pt", "data/sha_a_train_all.jsonl", "data/sha_a_test.jsonl", "sha", 1e-5, 5e-4),
            ("csrnet_tweo", "csrnet", "pretrained_external/CSRNet/csrnet_sha_official.pth.tar", "runs_e_tcsvt/csrnet_sha_tweo_cvpr26/last.pt", "data/sha_a_train_all.jsonl", "data/sha_a_test.jsonl", "sha", 1e-5, 5e-4),
            ("csrnet_qready", "csrnet", "pretrained_external/CSRNet/csrnet_sha_official.pth.tar", "runs_c1/csrnet_sha_qready_v2/last.pt", "data/sha_a_train_all.jsonl", "data/sha_a_test.jsonl", "sha", 1e-5, 5e-4),
        ]
        for tag, arch, o_ck, i_ck, tr_m, te_m, ds, lr, lrs in specs:
            if tag in results:
                continue
            results[tag] = run_vgg_one(tag, arch, o_ck, i_ck, tr_m, te_m, ds, device, epochs=30, lr=lr, lr_scale=lrs)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    elif args.part == "p2p":
        run_p2p_all(device, out_path)
    elif args.part == "pet":
        run_pet_all(device, out_path)


if __name__ == "__main__":
    main()
