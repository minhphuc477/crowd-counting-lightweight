#!/usr/bin/env python3
"""H1 (Paired Wilcoxon / Bootstrap CI / 3-Seed Welch t-test) & H2 (CrowdCC LSQ Step/Clipping Mechanism)."""
from __future__ import annotations

import gc
import io
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter
from scipy import stats
import torch
import torch.nn as nn
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
DIAG_DIR = REPO_ROOT / "scripts" / "diagnostics"
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
for p in (str(REPO_ROOT), str(DIAG_DIR), str(QUANT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmr_core.data import CrowdManifestDataset  # noqa: E402
from rmr_v3.eval import load_model_from_ckpt  # noqa: E402
from probe_mpq_path import disable_inplace_activations, fold_conv_bn_in_place  # noqa: E402
from probe_quantization import extract_density_map  # noqa: E402
from train_lsq_qat import LSQConv2d, verify_all_hard, wrap_model_lsq  # noqa: E402


NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_lsq_model(cfg_p: Path, base_ckpt: Path, lsq_ckpt: Path, device: torch.device):
    m, _, cfg, _ = load_model_from_ckpt(base_ckpt, device, use_ema=True, config_path=str(cfg_p))
    disable_inplace_activations(m)
    fold_conv_bn_in_place(m)
    wrap_model_lsq(m, w_bits=4, a_bits=4, keep_first_last_8bit=True)
    sd = torch.load(lsq_ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(sd["model"], strict=True)
    verify_all_hard(m)
    return m.to(device).eval(), cfg


@torch.inference_mode()
def eval_preds_and_gts(model: nn.Module, dataset: CrowdManifestDataset, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, gts = [], []
    for i in range(len(dataset)):
        item = dataset[i]
        x = item["image"].unsqueeze(0).to(device)
        out = extract_density_map(model(x))
        preds.append(float(out.sum().item()))
        gts.append(float(item["target_y"].sum().item()))
        del x, out
    return np.asarray(preds, dtype=np.float64), np.asarray(gts, dtype=np.float64)


def apply_corruption(img: Image.Image, kind: str, seed: int = 42) -> Image.Image:
    if kind == "clean":
        return img
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if kind == "noise":
        rng = np.random.RandomState(seed)
        arr = np.clip(arr + rng.normal(0.0, 0.08, arr.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray((arr * 255.0).astype(np.uint8))
    if kind == "lowlight":
        arr = np.clip(np.power(arr * 0.45, 1.8), 0.0, 1.0)
        return Image.fromarray((arr * 255.0).astype(np.uint8))
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=25)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "fog":
        arr = np.clip(arr * 0.5 + 0.15, 0.0, 1.0)
        return Image.fromarray((arr * 255.0).astype(np.uint8))
    raise ValueError(kind)


def paired_stats(err_base: np.ndarray, err_ours: np.ndarray, n_boot: int = 10000) -> Dict:
    diff = err_ours - err_base
    mae_base = float(err_base.mean())
    mae_ours = float(err_ours.mean())
    delta = mae_ours - mae_base
    w_stat, p_val = stats.wilcoxon(err_ours, err_base, alternative="two-sided")
    win_rate = float(np.mean(err_ours < err_base) * 100.0)
    rng = np.random.RandomState(42)
    idx = rng.randint(0, len(diff), size=(n_boot, len(diff)))
    boot_deltas = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "n": int(len(diff)),
        "MAE_direct": round(mae_base, 2),
        "MAE_qready": round(mae_ours, 2),
        "delta_MAE": round(delta, 2),
        "boot95_CI": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "win_rate_pct": round(win_rate, 1),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(p_val),
    }


@torch.inference_mode()
def probe_lsq_clipping(model: nn.Module, items: List[Dict], data_root: Path, device: torch.device, kinds: List[str]) -> Dict:
    lsq4_mods = [(n, m) for n, m in model.named_modules() if isinstance(m, LSQConv2d) and m.a_bits == 4]
    a_scales = [float(m.a_scale.detach().abs().item()) for _, m in lsq4_mods]
    w_scales = [float(m.w_scale.detach().abs().mean().item()) for _, m in lsq4_mods]
    out: Dict = {
        "n_lsq4_layers": len(lsq4_mods),
        "mean_act_scale": round(float(np.mean(a_scales)), 5),
        "median_act_scale": round(float(np.median(a_scales)), 5),
        "max_act_scale": round(float(np.max(a_scales)), 5),
        "mean_w_scale": round(float(np.mean(w_scales)), 5),
        "corruptions": {},
    }

    clean_preds = None
    for kind in kinds:
        clip_fracs: List[float] = []
        zero_fracs: List[float] = []
        hooks = []

        def make_hook(mod: LSQConv2d):
            def _h(_m, inp):
                x = inp[0].detach().float()
                s = mod.a_scale.detach().float().abs().clamp(min=1e-6)
                if bool(mod.a_unsigned.item()):
                    qmin, qmax = 0, (1 << mod.a_bits) - 1
                else:
                    qmin, qmax = mod.a_qmin, mod.a_qmax
                xn = x / s
                clipped = ((xn < qmin) | (xn > qmax)).float().mean().item()
                zeroed = (xn.round().clamp(qmin, qmax) == 0).float().mean().item()
                clip_fracs.append(clipped)
                zero_fracs.append(zeroed)
            return _h

        for _, mod in lsq4_mods:
            hooks.append(mod.register_forward_pre_hook(make_hook(mod)))

        preds, gts = [], []
        for idx, it in enumerate(items):
            rel = it["image"]
            p = (data_root.parent / rel) if rel.startswith("data/") else (data_root / rel)
            img = Image.open(p).convert("RGB")
            w, h = img.size
            if max(h, w) > 2048:
                sc = 2048.0 / max(h, w)
                img = img.resize((int(round(w * sc)), int(round(h * sc))), Image.BICUBIC)
            img_c = apply_corruption(img, kind, seed=42 + idx)
            x = NORM(img_c).unsqueeze(0).to(device)
            y = extract_density_map(model(x))
            preds.append(float(y.sum().item()))
            gts.append(float(len(it["points"])))
            del x, y

        for h in hooks:
            h.remove()

        pa, ga = np.asarray(preds), np.asarray(gts)
        if kind == "clean":
            clean_preds = pa
        mrr = float(pa.sum() / max(float(clean_preds.sum()), 1e-6))
        out["corruptions"][kind] = {
            "MAE": round(float(np.mean(np.abs(pa - ga))), 2),
            "MRR_vs_clean": round(mrr, 4),
            "mean_pred": round(float(pa.mean()), 2),
            "mean_clip_pct": round(float(np.mean(clip_fracs) * 100.0), 3),
            "mean_zero_pct": round(float(np.mean(zero_fracs) * 100.0), 2),
        }
    return out


def jload(rel_path: str) -> dict:
    return json.loads((REPO_ROOT / "artifacts" / rel_path).read_text(encoding="utf-8"))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data"
    out_dir = REPO_ROOT / "artifacts" / "milestone_e_tcsvt"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict = {"H1_paired_wilcoxon": {}, "H1_seed_welch_t": {}, "H2_crowdcc_mechanism": {}}

    # ---- H1a: Exact canonical paired per-image Wilcoxon & bootstrap 95% CI ----
    datasets = [
        (
            "SHA",
            data_root / "sha_a_test.jsonl",
            REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_sha_plainfpn_std_s42/resolved_config.yaml",
            REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_sha_plainfpn_std_s42/best_val_mae.pt",
            REPO_ROOT / "artifacts/milestone_c2/lsq50_sha_direct/best_val_mae.pt",
            REPO_ROOT / "artifacts/milestone_d_plus1/lsq50_sha_lf_qready/best_val_mae.pt",
        ),
        (
            "SHB",
            data_root / "shb_test.jsonl",
            REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_shb_plainfpn_std_s42/resolved_config.yaml",
            REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_shb_plainfpn_std_s42/best_val_mae.pt",
            REPO_ROOT / "artifacts/milestone_c2/lsq50_shb_direct/best_val_mae.pt",
            REPO_ROOT / "artifacts/milestone_c2/lsq50_shb_qready/best_val_mae.pt",
        ),
        (
            "UCF-QNRF",
            data_root / "qnrf_test.jsonl",
            REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_qnrf_hdc_std_s42/resolved_config.yaml",
            REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_qnrf_hdc_std_s42/best_val_mae.pt",
            REPO_ROOT / "artifacts/milestone_a/lsq50_qnrf_direct/best_val_mae.pt",
            REPO_ROOT / "artifacts/milestone_a/lsq50_qnrf_qready_v2/best_val_mae.pt",
        ),
        (
            "JHU++",
            data_root / "jhu_test.jsonl",
            REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/resolved_config.yaml",
            REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt",
            REPO_ROOT / "artifacts/milestone_a/lsq50_jhu_direct/best_val_mae.pt",
            REPO_ROOT / "artifacts/milestone_a/lsq50_jhu_qready/best_val_mae.pt",
        ),
    ]

    for name, jsonl_p, cfg_p, base_ckpt, dir_ckpt, qr_ckpt in datasets:
        m_dir, cfg = load_lsq_model(cfg_p, base_ckpt, dir_ckpt, device)
        mc = m_dir.cfg
        stride = 2 if (getattr(mc, "subpixel_stride2", False) or getattr(mc, "subpixel_dm", False)) else int(mc.output_stride)
        d_cfg = cfg["data"]
        norm_mode = CrowdManifestDataset.resolve_norm(mc.backbone_name, d_cfg.get("norm_mode", "auto"))
        test_ds = CrowdManifestDataset(
            jsonl_p, train=False, output_stride=stride,
            data_root=d_cfg.get("data_root"), max_size=int(d_cfg.get("max_size", 2048)),
            norm_mode=norm_mode,
        )
        p_dir, gt = eval_preds_and_gts(m_dir, test_ds, device)
        del m_dir
        gc.collect()
        torch.cuda.empty_cache()

        m_qr, _ = load_lsq_model(cfg_p, base_ckpt, qr_ckpt, device)
        p_qr, gt2 = eval_preds_and_gts(m_qr, test_ds, device)
        assert np.allclose(gt, gt2, atol=1e-4)
        del m_qr
        gc.collect()
        torch.cuda.empty_cache()

        st = paired_stats(np.abs(p_dir - gt), np.abs(p_qr - gt))
        results["H1_paired_wilcoxon"][name] = st
        print(
            f"[H1 {name:8s} n={st['n']:4d}] Direct={st['MAE_direct']:.2f} vs QReady={st['MAE_qready']:.2f} "
            f"| dMAE={st['delta_MAE']:+.2f} CI95={st['boot95_CI']} | Win={st['win_rate_pct']:.1f}% | p={st['wilcoxon_p']:.3e}",
            flush=True,
        )

    # ---- H1b: 3-seed Welch t-tests across all 5 datasets ----
    def _3s(p42: str, p123: str, p2024: str) -> List[float]:
        return [jload(p42)["final_test"]["MAE"], jload(p123)["final_test"]["MAE"], jload(p2024)["final_test"]["MAE"]]

    seed_pairs = {
        "SHA": (
            _3s("milestone_c2/lsq50_sha_direct/summary.json", "milestone_e_tcsvt/lsq50_sha_direct_s123/summary.json", "milestone_e_tcsvt/lsq50_sha_direct_s2024/summary.json"),
            _3s("milestone_d_plus1/lsq50_sha_lf_qready/summary.json", "milestone_e_tcsvt/lsq50_sha_qready_s123/summary.json", "milestone_e_tcsvt/lsq50_sha_qready_s2024/summary.json"),
        ),
        "SHB": (
            _3s("milestone_c2/lsq50_shb_direct/summary.json", "milestone_e_tcsvt/lsq50_shb_direct_s123/summary.json", "milestone_e_tcsvt/lsq50_shb_direct_s2024/summary.json"),
            _3s("milestone_c2/lsq50_shb_qready/summary.json", "milestone_e_tcsvt/lsq50_shb_qready_s123/summary.json", "milestone_e_tcsvt/lsq50_shb_qready_s2024/summary.json"),
        ),
        "UCF-QNRF": (
            _3s("milestone_a/lsq50_qnrf_direct/summary.json", "milestone_d_plus2/lsq50_qnrf_direct_s123/summary.json", "milestone_d_plus2/lsq50_qnrf_direct_s2024/summary.json"),
            _3s("milestone_a/lsq50_qnrf_qready_v2/summary.json", "milestone_d_plus2/lsq50_qnrf_qready_s123/summary.json", "milestone_d_plus2/lsq50_qnrf_qready_s2024/summary.json"),
        ),
        "JHU++": (
            _3s("milestone_a/lsq50_jhu_direct/summary.json", "milestone_d_plus2/lsq50_jhu_direct_s123/summary.json", "milestone_d_plus2/lsq50_jhu_direct_s2024/summary.json"),
            _3s("milestone_a/lsq50_jhu_qready/summary.json", "milestone_d_plus2/lsq50_jhu_qready_s123/summary.json", "milestone_d_plus2/lsq50_jhu_qready_s2024/summary.json"),
        ),
        "NWPU-val": (
            _3s("milestone_c2/lsq50_nwpu_direct/summary.json", "milestone_e_tcsvt/lsq50_nwpu_direct_s123/summary.json", "milestone_e_tcsvt/lsq50_nwpu_direct_s2024/summary.json"),
            _3s("milestone_d_plus1/lsq50_nwpu_lf_qready/summary.json", "milestone_e_tcsvt/lsq50_nwpu_qready_s123/summary.json", "milestone_e_tcsvt/lsq50_nwpu_qready_s2024/summary.json"),
        ),
    }
    for ds_name, (dv, qv) in seed_pairs.items():
        t_stat, p_val = stats.ttest_ind(qv, dv, equal_var=False)
        results["H1_seed_welch_t"][ds_name] = {
            "direct": [round(x, 2) for x in dv],
            "qready": [round(x, 2) for x in qv],
            "t_stat": round(float(t_stat), 3),
            "p_val": round(float(p_val), 5),
        }
        print(f"[H1 3-Seed Welch {ds_name:8s}] Direct={dv} vs QReady={qv} | t={t_stat:.3f}, p={p_val:.5f}", flush=True)

    # ---- H2: CrowdCC LSQ activation step-size & clipping/zeroing diagnosis on JHU_200 ----
    jhu_all = [json.loads(l) for l in (data_root / "jhu_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jhu_counts = np.array([len(it["points"]) for it in jhu_all])
    jhu_200 = [jhu_all[int(i)] for i in np.argsort(jhu_counts)[np.linspace(0, len(jhu_all) - 1, 200).astype(int)]]

    jhu_cfg = REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/resolved_config.yaml"
    jhu_base = REPO_ROOT / "runs_fixed/benchmarks/dsimr_matrix/m1_datasets/m1_jhu_plainfpn_std_s42/best_val_mae.pt"
    kinds = ["clean", "noise", "lowlight", "blur"]

    for label, ckpt in [
        ("Direct_W4A4_LSQ", REPO_ROOT / "artifacts/milestone_a/lsq50_jhu_direct/best_val_mae.pt"),
        ("QReady_W4A4_LSQ", REPO_ROOT / "artifacts/milestone_a/lsq50_jhu_qready/best_val_mae.pt"),
    ]:
        m, _ = load_lsq_model(jhu_cfg, jhu_base, ckpt, device)
        diag = probe_lsq_clipping(m, jhu_200, data_root, device, kinds)
        results["H2_crowdcc_mechanism"][label] = diag
        print(
            f"[H2 {label}] mean_s_a={diag['mean_act_scale']} med_s_a={diag['median_act_scale']} max_s_a={diag['max_act_scale']} mean_s_w={diag['mean_w_scale']}",
            flush=True,
        )
        for k, v in diag["corruptions"].items():
            print(f"    {k:8s}: MAE={v['MAE']:6.2f} MRR={v['MRR_vs_clean']:.4f} clip={v['mean_clip_pct']:.3f}% zero={v['mean_zero_pct']:.2f}%", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    out_p = out_dir / "tcsvt_hardening_stats_h1_h2.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
