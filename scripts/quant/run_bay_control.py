#!/usr/bin/env python3
"""30s Diagnostic Control on official Bay (QNRF, 334 imgs) with keep_first_last_8bit=False."""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from verify_official_external_fp32 import BayesianVGG19, _cal_new_size, _unwrap_state_dict


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = repo / "pretrained_external/Bayesian/bl_qnrf_official.pth"
    sd = _unwrap_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
    m = BayesianVGG19()
    m.load_state_dict(sd, strict=True)
    m.to(device).eval()

    norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    items = [json.loads(l) for l in (repo / "data/qnrf_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(items) == 334

    def eval_m(mod: nn.Module, fp32_p: np.ndarray | None = None):
        preds, gts = [], []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            for it in items:
                img = Image.open(repo / "data" / it["image"]).convert("RGB")
                w, h = img.size
                nh, nw = _cal_new_size(h, w, 512, 2048)
                if (nh, nw) != (h, w):
                    img = img.resize((nw, nh), Image.BICUBIC)
                x = norm(img).unsqueeze(0).to(device)
                out = mod(x)
                preds.append(float(out.float().sum().item()))
                gts.append(float(len(it["points"])))
                del x, out
        p, g = np.asarray(preds, dtype=np.float64), np.asarray(gts, dtype=np.float64)
        res = {
            "MAE": round(float(np.mean(np.abs(p - g))), 2),
            "RMSE": round(float(np.sqrt(np.mean((p - g) ** 2))), 2),
            "mean_pred": round(float(p.mean()), 2),
        }
        if fp32_p is not None:
            res["MRR"] = round(float(p.sum() / max(float(fp32_p.sum()), 1e-6)), 4)
            res["ZPR_pct"] = round(float(np.mean(p[g > 0] < 0.1 * fp32_p[g > 0]) * 100.0), 2)
        return res, p

    fp32_res, fp32_p = eval_m(m)
    w_last = m.reg_layer[4].weight.detach().float()
    crest_last = float((w_last.abs().amax(dim=(1, 2, 3)) / w_last.abs().mean(dim=(1, 2, 3)).clamp(min=1e-8)).max().item())
    print(f"Bay QNRF Official FP32: {fp32_res} | reg_layer.2 CrestMax={crest_last:.2f}", flush=True)

    out = {"FP32": fp32_res, "reg_layer_2_crest": round(crest_last, 2)}
    for tag, wb, ab in [("W4A8_all4b_RTN", 4, 8), ("W4A4_all4b_RTN", 4, 4)]:
        mq = copy.deepcopy(m)
        wqmax = (1 << (wb - 1)) - 1
        for mod in mq.modules():
            if isinstance(mod, nn.Conv2d):
                w = mod.weight.data.float()
                s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / wqmax
                mod.weight.data = (w / s).round().clamp(-wqmax - 1, wqmax) * s
        if ab < 8:
            aqmax_u = (1 << ab) - 1
            aqmax_s = (1 << (ab - 1)) - 1
            for mod in mq.modules():
                if isinstance(mod, nn.Conv2d):
                    def _hk(_m, inp):
                        x = inp[0].float()
                        if x.min() >= 0:
                            s = x.amax().clamp(min=1e-8) / aqmax_u
                            return ((x / s).round().clamp(0, aqmax_u) * s).to(inp[0].dtype)
                        s = x.abs().amax().clamp(min=1e-8) / aqmax_s
                        return ((x / s).round().clamp(-aqmax_s - 1, aqmax_s) * s).to(inp[0].dtype)
                    mod.register_forward_pre_hook(_hk)
        r, _ = eval_m(mq, fp32_p)
        out[tag] = r
        print(f"{tag}: {r}", flush=True)
        del mq
        gc.collect()
        torch.cuda.empty_cache()

    out_path = repo / "artifacts/milestone_a/bay_qnrf_all4b_control.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
