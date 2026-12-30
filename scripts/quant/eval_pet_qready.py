#!/usr/bin/env python3
"""Official PET (ICCV'23, VGG16-BN + Quadtree Point-Query Transformer) on SHA (n=182):
1. Strict FP32 reproduction (~49.3 MAE)
2. BN-folded 4-bit collapse diagnosis (Conv2d + Transformer Linear, W8A8/W6A6/W4A8/W4A4 RTN)
3. Label-free (0 GT) Q-Ready vs KURE vs exact TWEO (CVPR'26)."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
PET_REPO = Path("/tmp/pet_repo")
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR), str(PET_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import build_model as build_pet_model  # noqa: E402
from util.misc import nested_tensor_from_tensor_list  # noqa: E402
from probe_mpq_path import disable_inplace_activations  # noqa: E402
from probe_quantization import fold_conv_bn_in_place  # noqa: E402
from run_milestone_b_diagnosis import apply_rtn_inplace, load_manifest  # noqa: E402
from convert_qready_universal import KURELoss  # noqa: E402
from rmr_v3.losses.quant_ablation_losses import (  # noqa: E402
    DualHingeAblationLoss,
    TWEODirectActSuppressionLoss,
)

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _open_rgb(it: Dict, data_root: Path) -> Image.Image:
    rel = it["image"]
    img_path = (data_root.parent / rel) if rel.startswith("data/") else (data_root / rel)
    return Image.open(img_path).convert("RGB")


def build_and_load_pet(ckpt_path: Path, device: torch.device) -> nn.Module:
    args = SimpleNamespace(
        backbone="vgg16_bn",
        position_embedding="sine",
        dec_layers=2,
        dim_feedforward=512,
        hidden_dim=256,
        dropout=0.0,
        nheads=8,
        set_cost_class=1.0,
        set_cost_point=0.05,
        ce_loss_coef=1.0,
        point_loss_coef=5.0,
        eos_coef=0.5,
        dataset_file="SHA",
        device=str(device),
    )
    model, _ = build_pet_model(args)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["ema_model"] if isinstance(ck, dict) and "ema_model" in ck else (ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def apply_rtn_conv_linear_inplace(model: nn.Module, w_bits: int, a_bits: int, keep_first_last_8bit: bool = True) -> List:
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    hooks = []
    for idx, (name, mod) in enumerate(layers):
        is_edge = keep_first_last_8bit and (idx == 0 or "class_embed" in name or "coord_embed" in name or "split_head" in name)
        wb = 8 if is_edge else w_bits
        ab = 8 if is_edge else a_bits
        qw = (1 << (wb - 1)) - 1
        qa = (1 << (ab - 1)) - 1
        with torch.no_grad():
            w = mod.weight.data.float()
            dims = tuple(range(1, w.ndim))
            scale = w.abs().amax(dim=dims, keepdim=True).clamp(min=1e-8) / qw
            mod.weight.data.copy_((torch.round(w / scale).clamp(-qw, qw) * scale).to(mod.weight.dtype))

        def _make_pre_hook(q_levels: int):
            def _hook(_m, inp):
                x = inp[0]
                if not torch.is_tensor(x) or x.numel() == 0:
                    return inp
                xf = x.float()
                amax = xf.abs().max().clamp(min=1e-8)
                s = amax / q_levels
                xq = (torch.round(xf / s).clamp(-q_levels, q_levels) * s).to(x.dtype)
                return (xq,) + inp[1:]
            return _hook

        hooks.append(mod.register_forward_pre_hook(_make_pre_hook(qa)))
    return hooks


@torch.inference_mode()
def xray_conv_linear(model: nn.Module, calib_batches: List[torch.Tensor], device: torch.device) -> Dict:
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    w_stats = []
    for n, m in layers:
        w = m.weight.detach().float()
        wf = w.reshape(w.shape[0], -1)
        rms = torch.sqrt(wf.pow(2).mean(dim=1) + 1e-12)
        crest = wf.abs().amax(dim=1) / rms
        w_stats.append({"layer": n, "crest_max": round(float(crest.max().item()), 2)})
    w_stats.sort(key=lambda d: d["crest_max"], reverse=True)

    act_peaks: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in layers}
    hooks = []
    for n, m in layers:
        def _mk(nm):
            def _h(_m, inp):
                x = inp[0]
                if torch.is_tensor(x) and x.numel() > 0:
                    xf = x.detach().float().abs()
                    if xf.ndim == 4:
                        pk = xf.amax(dim=(0, 2, 3))
                    elif xf.ndim >= 2:
                        pk = xf.reshape(-1, xf.shape[-1]).amax(dim=0)
                    else:
                        return
                    act_peaks[nm].append(pk.cpu())
            return _h
        hooks.append(m.register_forward_pre_hook(_mk(n)))

    for xb in calib_batches:
        samples = nested_tensor_from_tensor_list([xb[0]]).to(device)
        _ = model(samples, test=True)
    for h in hooks:
        h.remove()

    a_stats = []
    for n, pks in act_peaks.items():
        if not pks:
            continue
        p = torch.stack(pks, dim=0).amax(dim=0)
        med = float(p.median().item())
        if med > 1e-6:
            a_stats.append({"layer": n, "max_med": round(float(p.max().item() / med), 2)})
    a_stats.sort(key=lambda d: d["max_med"], reverse=True)
    return {"top3_weight": w_stats[:3], "top3_act": a_stats[:3]}


@torch.inference_mode()
def eval_pet(
    model: nn.Module,
    items: List[Dict],
    data_root: Path,
    device: torch.device,
    fp32_preds: List[float] | None = None,
    max_size: int = 1536,
) -> Tuple[Dict[str, float], List[float]]:
    model.eval()
    preds: List[float] = []
    gts: List[float] = []
    for idx, it in enumerate(items):
        img = _open_rgb(it, data_root)
        w, h = img.size
        if max(w, h) > max_size:
            sc = max_size / float(max(w, h))
            img = img.resize((max(32, int(round(w * sc))), max(32, int(round(h * sc)))), Image.BICUBIC)
        samples = nested_tensor_from_tensor_list([TRANSFORM(img)]).to(device)
        try:
            out = model(samples, test=True)
            scores = F.softmax(out["pred_logits"], dim=-1)[0, :, 1]
            cnt = float(len(scores))
        except AttributeError:
            # Both quadtree branches collapsed to None (0 predicted points)
            out, scores = None, None
            cnt = 0.0
        preds.append(cnt)
        gts.append(float(it.get("count", len(it.get("points", [])))))
        del samples, out, scores
        if (idx + 1) % 32 == 0:
            torch.cuda.empty_cache()

    assert len(preds) == len(items)
    p_arr = np.array(preds, dtype=np.float64)
    g_arr = np.array(gts, dtype=np.float64)
    res = {
        "MAE": round(float(np.mean(np.abs(p_arr - g_arr))), 2),
        "RMSE": round(float(np.sqrt(np.mean((p_arr - g_arr) ** 2))), 2),
        "mean_pred": round(float(p_arr.mean()), 2),
    }
    if fp32_preds is not None:
        f_arr = np.array(fp32_preds, dtype=np.float64)
        res["MRR"] = round(float(p_arr.sum() / max(f_arr.sum(), 1e-6)), 4)
        pos = g_arr > 0
        res["ZPR_pct"] = round(float(100.0 * np.mean(p_arr[pos] < 0.1 * f_arr[pos])), 2)
    else:
        res["MRR"] = 1.0
        res["ZPR_pct"] = 0.0
    return res, preds


def make_sha_crops(items: List[Dict], data_root: Path, n_samples: int = 32, bs: int = 4) -> List[torch.Tensor]:
    rng = np.random.RandomState(42)
    idx = rng.choice(len(items), size=min(n_samples, len(items)), replace=False)
    crops = []
    for i in idx:
        x = TRANSFORM(_open_rgb(items[i], data_root))
        _, h, w = x.shape
        if h < 256 or w < 256:
            x = F.pad(x, (0, max(0, 256 - w), 0, max(0, 256 - h)))
            _, h, w = x.shape
        y0, x0 = (h - 256) // 2, (w - 256) // 2
        crops.append(x[:, y0:y0 + 256, x0:x0 + 256].unsqueeze(0))
    return [torch.cat(crops[i:i + bs], dim=0) for i in range(0, len(crops), bs)]


def diagnose_pet(model_raw: nn.Module, test_items, calib_batches, data_root, device, bits_list) -> Dict:
    m_fold = copy.deepcopy(model_raw).to(device).eval()
    disable_inplace_activations(m_fold)
    n_fused = fold_conv_bn_in_place(m_fold)
    xray = xray_conv_linear(m_fold, calib_batches, device)
    fp32_res, fp32_p = eval_pet(m_fold, test_items, data_root, device)
    print(f"  [PET FP32] MAE={fp32_res['MAE']:.2f} RMSE={fp32_res['RMSE']:.2f} crest={xray['top3_weight'][0]['crest_max']} act={xray['top3_act'][0]['max_med']}x", flush=True)
    m_fold.cpu(); gc.collect(); torch.cuda.empty_cache()

    out = {
        "n_fused_bn": n_fused,
        "crest_max": xray["top3_weight"][0]["crest_max"],
        "top_w_layer": xray["top3_weight"][0]["layer"],
        "act_max_med": xray["top3_act"][0]["max_med"],
        "top_a_layer": xray["top3_act"][0]["layer"],
        "FP32": fp32_res,
        "RTN": {},
    }
    for tag, wb, ab in bits_list:
        mq = copy.deepcopy(m_fold).to(device).eval()
        disable_inplace_activations(mq)
        hooks = apply_rtn_inplace(mq, w_bits=wb, a_bits=ab, keep_first_last_8bit=True)
        q_res, _ = eval_pet(mq, test_items, data_root, device, fp32_preds=fp32_p)
        for h in hooks:
            h.remove()
        out["RTN"][tag] = q_res
        del mq; gc.collect(); torch.cuda.empty_cache()
    return out


def condition_pet(orig_ckpt: Path, mode: str, train_items, data_root: Path, device: torch.device, epochs: int = 30, lr: float = 1e-5, lam: float = 0.2) -> nn.Module:
    teacher = build_and_load_pet(orig_ckpt, device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model = build_and_load_pet(orig_ckpt, device)
    disable_inplace_activations(model)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

    if mode == "qready":
        reg = DualHingeAblationLoss(model, enable_w=True, enable_a=True, lambda_w=lam, lambda_a=lam, tau_w=3.5, tau_a=3.5).to(device)
    elif mode == "kure":
        reg = KURELoss(model, lambda_kure=1.0).to(device)
    elif mode == "tweo":
        reg = TWEODirectActSuppressionLoss(model, lambda_tweo=0.01, tau_abs=3.0, p=4.0).to(device)
    else:
        raise ValueError(mode)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    ema = copy.deepcopy(model).eval()

    imgs_ram = [TRANSFORM(_open_rgb(it, data_root)) for it in train_items]
    rng = np.random.RandomState(42)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        order = rng.permutation(len(imgs_ram))
        d_sum, r_sum, nb = 0.0, 0.0, 0
        for i in range(0, len(order), 4):
            batch_idx = order[i:i + 4]
            if len(batch_idx) < 2:
                continue
            crops = []
            for j in batch_idx:
                x = imgs_ram[j]
                _, h, w = x.shape
                if h < 256 or w < 256:
                    x = F.pad(x, (0, max(0, 256 - w), 0, max(0, 256 - h)))
                    _, h, w = x.shape
                y0, x0 = rng.randint(0, h - 256 + 1), rng.randint(0, w - 256 + 1)
                crops.append(x[:, y0:y0 + 256, x0:x0 + 256])
            samples = nested_tensor_from_tensor_list([c for c in crops]).to(device)

            with torch.no_grad():
                t_feats, _ = teacher.backbone(samples)
                t_f4 = teacher.input_proj[0](t_feats["4x"].tensors)
                t_f8 = teacher.input_proj[1](t_feats["8x"].tensors)

            opt.zero_grad(set_to_none=True)
            feats, _ = model.backbone(samples)
            f4 = model.input_proj[0](feats["4x"].tensors)
            f8 = model.input_proj[1](feats["8x"].tensors)
            l_dist = 10.0 * (
                F.mse_loss(f4, t_f4) / (t_f4.var().clamp(min=1e-5))
                + F.mse_loss(f8, t_f8) / (t_f8.var().clamp(min=1e-5))
            )
            l_reg, _ = reg(device)
            loss = l_dist + l_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.995).add_(p, alpha=0.005)
                for be, b in zip(ema.buffers(), model.buffers()):
                    be.copy_(b)
            d_sum += float(l_dist.item())
            r_sum += float(l_reg.item())
            nb += 1
        sched.step()
        if ep in (1, 10, 20, epochs):
            print(f"Ep {ep:02d}/{epochs} [pet|{mode}] distill={d_sum/max(nb,1):.4f} reg={r_sum/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    if hasattr(reg, "remove_hooks"):
        reg.remove_hooks()
    del teacher, model, opt
    gc.collect(); torch.cuda.empty_cache()
    return ema.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--only-mode", type=str, default="")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lam", type=float, default=0.2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data"
    ckpt = REPO_ROOT / "pretrained_external/PET/SHA_model.pth"
    train_items = load_manifest(data_root / "sha_a_train_all.jsonl")
    test_items = load_manifest(data_root / "sha_a_test.jsonl")
    calib_batches = make_sha_crops(train_items, data_root, n_samples=32, bs=1)

    out_p = REPO_ROOT / "artifacts/milestone_e_tcsvt/pet_sha_diagnosis_and_qready.json"
    out = json.loads(out_p.read_text(encoding="utf-8")) if (args.only_mode and out_p.exists()) else {}

    if not args.only_mode:
        orig_m = build_and_load_pet(ckpt, device)
        n_params = sum(p.numel() for p in orig_m.parameters())
        print(f"=== PET (ICCV'23, VGG16-BN + Quadtree Transformer) Params={n_params:,} ===", flush=True)
        out["params"] = n_params
        out["orig"] = diagnose_pet(
            orig_m, test_items, calib_batches, data_root, device,
            [("W8A8", 8, 8), ("W6A6", 6, 6), ("W4A8", 4, 8), ("W4A4", 4, 4)],
        )
        print("[Orig]", json.dumps(out["orig"]), flush=True)
        del orig_m; gc.collect(); torch.cuda.empty_cache()

    modes = [args.only_mode] if args.only_mode else ["qready", "kure", "tweo"]
    for mode in modes:
        ema_m = condition_pet(ckpt, mode, train_items, data_root, device, epochs=args.epochs, lr=args.lr, lam=args.lam)
        save_dir = REPO_ROOT / f"runs_e_tcsvt/pet_sha_{mode}"
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"ema_model": ema_m.state_dict()}, save_dir / "last.pt")
        out[mode] = diagnose_pet(
            ema_m, test_items, calib_batches, data_root, device,
            [("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)],
        )
        print(f"[{mode}]", json.dumps(out[mode]), flush=True)
        del ema_m; gc.collect(); torch.cuda.empty_cache()

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
