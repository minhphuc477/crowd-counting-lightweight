#!/usr/bin/env python3
"""Official CLIP-EBC ResNet50 (ICME'25, ModifiedResNet50-BN + EBC-Bins) on SHA (n=182):
1. Strict FP32 reproduction
2. BN-folded 4-bit collapse diagnosis (W8A8 / W6A6 / W4A8 / W4A4 RTN, MRR, ZPR%)
3. Label-free (0 GT) Q-Ready-KL vs KURE vs exact TWEO (CVPR'26)."""
from __future__ import annotations

import argparse
import copy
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
from PIL import Image
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
CLIP_EBC_DIR = Path("/tmp/clip_ebc")
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR), str(CLIP_EBC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import get_model  # noqa: E402
from utils import sliding_window_predict  # noqa: E402
from probe_mpq_path import disable_inplace_activations  # noqa: E402
from probe_quantization import fold_conv_bn_in_place  # noqa: E402
from run_milestone_b_diagnosis import apply_rtn_inplace, load_manifest, xray_outliers  # noqa: E402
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


def build_and_load_clip_r50(ckpt_path: Path, device: torch.device) -> nn.Module:
    cfg = json.loads((CLIP_EBC_DIR / "configs/reduction_8.json").read_text(encoding="utf-8"))["4"]["sha"]
    bins = [(float(b[0]), float(b[1])) for b in cfg["bins"]["fine"]]
    anchors = [float(a) for a in cfg["anchor_points"]["fine"]["average"]]

    # Pre-populate clip_ebc's internal weights/configs from best_mae.pth so get_model does not re-download
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["ema_model"] if isinstance(ck, dict) and "ema_model" in ck else ck

    cfg_dir = CLIP_EBC_DIR / "models" / "clip" / "_clip" / "configs"
    wt_dir = CLIP_EBC_DIR / "models" / "clip" / "_clip" / "weights"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    wt_dir.mkdir(parents=True, exist_ok=True)
    img_cfg = {
        "embed_dim": 1024, "image_resolution": 224,
        "vision_layers": [3, 4, 6, 3], "vision_width": 64, "vision_heads": 32, "vision_patch_size": None,
    }
    txt_cfg = {
        "embed_dim": 1024, "context_length": 77, "vocab_size": 49408,
        "transformer_width": 512, "transformer_heads": 8, "transformer_layers": 12,
    }
    (cfg_dir / "clip_image_encoder_resnet50.json").write_text(json.dumps(img_cfg, indent=2), encoding="utf-8")
    (cfg_dir / "clip_text_encoder_resnet50.json").write_text(json.dumps(txt_cfg, indent=2), encoding="utf-8")
    img_sd = {k[len("image_encoder."):]: v for k, v in sd.items() if k.startswith("image_encoder.")}
    txt_sd = {k[len("text_encoder."):]: v for k, v in sd.items() if k.startswith("text_encoder.")}
    torch.save(img_sd, wt_dir / "clip_image_encoder_resnet50.pth")
    torch.save(txt_sd, wt_dir / "clip_text_encoder_resnet50.pth")

    model = get_model(
        backbone="clip_resnet50",
        input_size=448,
        reduction=8,
        bins=bins,
        anchor_points=anchors,
        prompt_type="word",
        num_vpt=32,
        vpt_drop=0.0,
        deep_vpt=True,
    )
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def eval_clip_r50(
    model: nn.Module,
    items: List[Dict],
    data_root: Path,
    device: torch.device,
    fp32_preds: List[float] | None = None,
) -> Tuple[Dict[str, float], List[float]]:
    model.eval()
    preds: List[float] = []
    gts: List[float] = []
    for idx, it in enumerate(items):
        x = TRANSFORM(_open_rgb(it, data_root)).unsqueeze(0).to(device)
        if x.shape[2] >= 448 and x.shape[3] >= 448:
            dmap = sliding_window_predict(model, x, 448, 448)
        else:
            _, _, h, w = x.shape
            x_pad = F.pad(x, (0, max(0, 448 - w), 0, max(0, 448 - h)))
            dmap = sliding_window_predict(model, x_pad, 448, 448)
        cnt = float(dmap.sum().item())
        preds.append(cnt)
        gts.append(float(it.get("count", len(it.get("points", [])))))
        del x, dmap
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


def make_sha_crops(items: List[Dict], data_root: Path, n_samples: int = 32, bs: int = 8) -> List[torch.Tensor]:
    rng = np.random.RandomState(42)
    idx = rng.choice(len(items), size=min(n_samples, len(items)), replace=False)
    crops = []
    for i in idx:
        x = TRANSFORM(_open_rgb(items[i], data_root))
        _, h, w = x.shape
        if h < 448 or w < 448:
            x = F.pad(x, (0, max(0, 448 - w), 0, max(0, 448 - h)))
            _, h, w = x.shape
        y0, x0 = (h - 448) // 2, (w - 448) // 2
        crops.append(x[:, y0:y0 + 448, x0:x0 + 448].unsqueeze(0))
    return [torch.cat(crops[i:i + bs], dim=0) for i in range(0, len(crops), bs)]


def diagnose_r50(model_raw: nn.Module, test_items, calib_batches, data_root, device, bits_list) -> Dict:
    m_fold = copy.deepcopy(model_raw).to(device).eval()
    disable_inplace_activations(m_fold)
    n_fused = fold_conv_bn_in_place(m_fold)
    xray = xray_outliers(m_fold, calib_batches, device)
    fp32_res, fp32_p = eval_clip_r50(m_fold, test_items, data_root, device)
    print(f"  [CLIP-EBC-R50 FP32] MAE={fp32_res['MAE']:.2f} RMSE={fp32_res['RMSE']:.2f} crest={xray['top3_weight'][0]['crest_max']} act={xray['top3_act'][0]['max_med']}x", flush=True)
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
        q_res, _ = eval_clip_r50(mq, test_items, data_root, device, fp32_preds=fp32_p)
        for h in hooks:
            h.remove()
        out["RTN"][tag] = q_res
        del mq; gc.collect(); torch.cuda.empty_cache()
    return out


def condition_r50(orig_ckpt: Path, mode: str, train_items, data_root: Path, device: torch.device, epochs: int = 30, lr: float = 2e-5) -> nn.Module:
    teacher = build_and_load_clip_r50(orig_ckpt, device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model = build_and_load_clip_r50(orig_ckpt, device)
    disable_inplace_activations(model)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    # Freeze text encoder; condition visual backbone + decoder only
    if hasattr(model, "text_encoder"):
        for p in model.text_encoder.parameters():
            p.requires_grad_(False)

    if mode == "qready":
        reg = DualHingeAblationLoss(model, enable_w=True, enable_a=True, lambda_w=1.0, lambda_a=1.0, tau_w=3.0, tau_a=3.0).to(device)
    elif mode == "kure":
        reg = KURELoss(model, lambda_kure=1.0).to(device)
    elif mode == "tweo":
        reg = TWEODirectActSuppressionLoss(model, lambda_tweo=0.01, tau_abs=3.0, p=4.0).to(device)
    else:
        raise ValueError(mode)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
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
        for i in range(0, len(order), 8):
            batch_idx = order[i:i + 8]
            if len(batch_idx) < 2:
                continue
            crops = []
            for j in batch_idx:
                x = imgs_ram[j]
                _, h, w = x.shape
                if h < 448 or w < 448:
                    x = F.pad(x, (0, max(0, 448 - w), 0, max(0, 448 - h)))
                    _, h, w = x.shape
                y0, x0 = rng.randint(0, h - 448 + 1), rng.randint(0, w - 448 + 1)
                crops.append(x[:, y0:y0 + 448, x0:x0 + 448])
            xb = torch.stack(crops, dim=0).to(device)

            with torch.no_grad():
                t_logits, t_dmap = teacher(xb)
                t_probs = F.softmax(t_logits, dim=1)

            opt.zero_grad(set_to_none=True)
            logits, dmap = model(xb)
            l_kl = F.kl_div(F.log_softmax(logits, dim=1), t_probs, reduction="batchmean")
            l_cnt = F.smooth_l1_loss(dmap.sum(dim=(1, 2, 3)), t_dmap.sum(dim=(1, 2, 3)), beta=1.0)
            l_dist = l_kl + 0.05 * l_cnt
            l_reg, _ = reg(device)
            loss = l_dist + l_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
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
            print(f"Ep {ep:02d}/{epochs} [clip_r50|{mode}] distill={d_sum/max(nb,1):.4f} reg={r_sum/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

    if hasattr(reg, "remove_hooks"):
        reg.remove_hooks()
    del teacher, model, opt
    gc.collect(); torch.cuda.empty_cache()
    return ema.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data"
    ckpt = REPO_ROOT / "pretrained_external/CLIP-EBC-R50/best_mae.pth"
    train_items = load_manifest(data_root / "sha_a_train_all.jsonl")
    test_items = load_manifest(data_root / "sha_a_test.jsonl")
    calib_batches = make_sha_crops(train_items, data_root, n_samples=32, bs=8)

    orig_m = build_and_load_clip_r50(ckpt, device)
    n_params = sum(p.numel() for p in orig_m.parameters())
    print(f"=== CLIP-EBC ResNet50 (ICME'25, ResNet50-BN + EBC-Bins) Params={n_params:,} ===", flush=True)

    out = {"params": n_params}
    out["orig"] = diagnose_r50(
        orig_m, test_items, calib_batches, data_root, device,
        [("W8A8", 8, 8), ("W6A6", 6, 6), ("W4A8", 4, 8), ("W4A4", 4, 4)],
    )
    print("[Orig]", json.dumps(out["orig"]), flush=True)
    del orig_m; gc.collect(); torch.cuda.empty_cache()

    for mode in ("qready", "kure", "tweo"):
        ema_m = condition_r50(ckpt, mode, train_items, data_root, device, epochs=args.epochs)
        save_dir = REPO_ROOT / f"runs_e_tcsvt/clip_ebc_r50_sha_{mode}"
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"ema_model": ema_m.state_dict()}, save_dir / "last.pt")
        out[mode] = diagnose_r50(
            ema_m, test_items, calib_batches, data_root, device,
            [("W8A8", 8, 8), ("W4A8", 4, 8), ("W4A4", 4, 4)],
        )
        print(f"[{mode}]", json.dumps(out[mode]), flush=True)
        del ema_m; gc.collect(); torch.cuda.empty_cache()

    out_p = REPO_ROOT / "artifacts/milestone_e_tcsvt/clip_ebc_r50_sha_diagnosis_and_qready.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
