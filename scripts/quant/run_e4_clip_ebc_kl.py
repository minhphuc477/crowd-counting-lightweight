#!/usr/bin/env python3
"""E4: Valid Transformer Generalization on CLIP-EBC ViT-B/16 (NWPU-val n=500).
1) Verify W4A8/W4A4 collapse persists under Percentile-99.9% RTN (not a MinMax artifact)
2) Label-free Q-Ready with KL-divergence on discrete bin logits y[0] + FP32MeasureDistill on y[1]
   (lr=2e-6, wd=0.0, lambda_w=0.5, lambda_a=0.5, 15 ep, frozen text encoder)."""
from __future__ import annotations

import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_clip_ebc_vit import (  # noqa: E402
    UnlabeledCrop224,
    apply_vit_rtn_inplace,
    eval_vit,
    get_quant_layers,
    load_clip_ebc_vit,
    load_manifest,
    xray_vit,
)
from rmr_v3.losses.quant_ablation_losses import FP32MeasureDistillLoss  # noqa: E402


def apply_vit_p999_rtn_inplace(model: nn.Module, w_bits: int, a_bits: int) -> List:
    layers = get_quant_layers(model)
    first_n, last_n = layers[0][0], layers[-1][0]
    hooks = []
    for name, mod in layers:
        wb = 8 if name in (first_n, last_n) else w_bits
        ab = 8 if name in (first_n, last_n) else a_bits
        wqmax = (1 << (wb - 1)) - 1
        w = mod.weight.data.float()
        dims = tuple(range(1, w.ndim))
        s = w.abs().amax(dim=dims, keepdim=True).clamp(min=1e-8) / wqmax
        mod.weight.data = ((w / s).round().clamp(-wqmax - 1, wqmax) * s).to(mod.weight.dtype)
        if ab < 8:
            aqmax_u = (1 << ab) - 1
            aqmax_s = (1 << (ab - 1)) - 1
            def _mk_h(qu: int, qs: int):
                def _hk(_m, inp):
                    x = inp[0].float()
                    flat = x.abs().reshape(-1)
                    k = max(1, int(0.999 * flat.numel()))
                    clip_v = flat.kthvalue(k).values.clamp(min=1e-8)
                    if x.min() >= 0:
                        sa = clip_v / qu
                        return ((x / sa).round().clamp(0, qu) * sa).to(inp[0].dtype)
                    sa = clip_v / qs
                    return ((x / sa).round().clamp(-qs - 1, qs) * sa).to(inp[0].dtype)
                return _hk
            hooks.append(mod.register_forward_pre_hook(_mk_h(aqmax_u, aqmax_s)))
    return hooks


def run_vit_qready_kl(orig_m: nn.Module, train_items, data_root: Path, device: torch.device, epochs: int = 15) -> nn.Module:
    model = copy.deepcopy(orig_m).to(device)
    orig_m.to(device).eval()
    for p in orig_m.parameters():
        p.requires_grad_(False)
    for n, p in model.named_parameters():
        p.requires_grad_("text" not in n.lower())

    layers = get_quant_layers(model)
    w_layers, a_layers = layers[1:-1], layers[1:]
    act_terms: List[torch.Tensor] = []
    hooks = []
    tau_w, tau_a = 3.5, 3.5
    for _, mod in a_layers:
        def _h(_m, inp):
            if not torch.is_grad_enabled():
                return
            x = inp[0].float()
            ch_max = x.abs().amax(dim=(0, 2, 3)) if x.ndim == 4 else (x.abs().amax(dim=(0, 1)) if x.ndim == 3 else x.abs().amax(dim=0))
            ch_med = ch_max.detach().median().clamp(min=1e-3)
            ch_ex = F.relu(ch_max / ch_med - tau_a)
            n_ch = (ch_ex > 0).float().sum()
            if n_ch > 0:
                act_terms.append(F.smooth_l1_loss(ch_ex, torch.zeros_like(ch_ex), reduction="sum", beta=1.0) / n_ch)
        hooks.append(mod.register_forward_pre_hook(_h))

    ds = UnlabeledCrop224(train_items[:500], data_root)
    loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=4, drop_last=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-6, weight_decay=0.0)
    distill_fn = FP32MeasureDistillLoss()

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot_kl, tot_d, tot_q = 0.0, 0.0, 0.0
        for xb in loader:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            act_terms.clear()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out0 = orig_m(xb)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out1 = model(xb)

            # KL divergence on discrete bin logits y[0] + measure distill on y[1]
            if isinstance(out1, tuple) and isinstance(out0, tuple):
                log_p1 = F.log_softmax(out1[0].float(), dim=1)
                p0 = F.softmax(out0[0].detach().float(), dim=1)
                l_kl = F.kl_div(log_p1, p0, reduction="batchmean")
                l_d, _ = distill_fn(out1[1], out0[1])
            else:
                l_kl = torch.zeros((), device=device)
                l_d, _ = distill_fn(out1, out0)

            w_terms = []
            for _, mod in w_layers:
                wf = mod.weight.float().reshape(mod.weight.shape[0], -1)
                if wf.shape[1] < 4:
                    continue
                rms = (wf.pow(2).mean(dim=1) + 1e-6).sqrt()
                ex = F.relu(wf.abs().amax(dim=1) / rms - tau_w)
                nv = (ex > 0).float().sum()
                if nv > 0:
                    w_terms.append(F.smooth_l1_loss(ex, torch.zeros_like(ex), reduction="sum", beta=1.0) / nv)
            l_w = torch.stack(w_terms).mean() if w_terms else torch.zeros((), device=device)
            l_a = torch.stack(act_terms).mean() if act_terms else torch.zeros((), device=device)
            loss = 2.0 * l_kl + 0.5 * l_d + 0.5 * l_w + 0.5 * l_a
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_kl += float(l_kl.item())
            tot_d += float(l_d.item())
            tot_q += float((0.5 * l_w + 0.5 * l_a).item())
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [E4 ViT KL-QReady] Ep {ep:02d}/{epochs} | kl={tot_kl/len(loader):.4f} | d={tot_d/len(loader):.3f} | qr={tot_q/len(loader):.3f} | {time.time()-t0:.0f}s", flush=True)

    for h in hooks:
        h.remove()
    return model.eval()


def main():
    dev = torch.device("cuda")
    data_root = REPO_ROOT / "data"
    train_items = load_manifest(data_root / "nwpu_train.jsonl")
    val_items = load_manifest(data_root / "nwpu_val.jsonl")
    calib_x = torch.stack([UnlabeledCrop224(train_items, data_root)[i] for i in range(32)], dim=0)

    out = {}
    m_orig = load_clip_ebc_vit(dev)
    fp32_res, fp32_p = eval_vit(m_orig, val_items, data_root, dev)
    out["orig_FP32"] = fp32_res
    out["orig_P999_RTN"] = {}
    for tag, wb, ab in [("W4A8", 4, 8), ("W4A4", 4, 4)]:
        mq = copy.deepcopy(m_orig).to(dev).eval()
        hooks = apply_vit_p999_rtn_inplace(mq, wb, ab)
        q_res, _ = eval_vit(mq, val_items, data_root, dev, fp32_preds=fp32_p)
        for h in hooks:
            h.remove()
        out["orig_P999_RTN"][tag] = q_res
        print(f"  [Orig {tag} P99.9 RTN] MAE={q_res['MAE']} | dMAE={q_res['dMAE']} | MRR={q_res['MRR']} | ZPR={q_res['ZPR_pct']}%", flush=True)
        del mq; gc.collect(); torch.cuda.empty_cache()

    m_qr = run_vit_qready_kl(m_orig, train_items, data_root, dev, epochs=15)
    out["qready_kl_xray"] = xray_vit(m_qr, calib_x, dev)
    qr_fp32, qr_p = eval_vit(m_qr, val_items, data_root, dev)
    out["qready_kl_FP32"] = qr_fp32
    print(f"[E4 Q-Ready-KL ViT-B/16] FP32 MAE={qr_fp32['MAE']} | TopW={out['qready_kl_xray']['top3_weight'][0]} | TopA={out['qready_kl_xray']['top3_act'][0]}", flush=True)

    out["qready_kl_RTN"] = {}
    out["qready_kl_P999_RTN"] = {}
    for tag, wb, ab in [("W4A8", 4, 8), ("W4A4", 4, 4)]:
        for rname, fn, bucket in [("MinMax", apply_vit_rtn_inplace, out["qready_kl_RTN"]), ("P99.9", apply_vit_p999_rtn_inplace, out["qready_kl_P999_RTN"])]:
            mq = copy.deepcopy(m_qr).to(dev).eval()
            hooks = fn(mq, wb, ab)
            q_res, _ = eval_vit(mq, val_items, data_root, dev, fp32_preds=qr_p)
            for h in hooks:
                h.remove()
            bucket[tag] = q_res
            print(f"  [Q-Ready-KL {tag} {rname}] MAE={q_res['MAE']} | dMAE={q_res['dMAE']} | MRR={q_res['MRR']} | ZPR={q_res['ZPR_pct']}%", flush=True)
            del mq; gc.collect(); torch.cuda.empty_cache()

    out_dir = REPO_ROOT / "artifacts" / "milestone_e_proofs"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "e4_clip_ebc_kl.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved E4 -> {p}")


if __name__ == "__main__":
    main()
