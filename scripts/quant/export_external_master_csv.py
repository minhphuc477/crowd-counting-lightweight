#!/usr/bin/env python3
"""Aggregate ALL verified external paper checkpoints (Orig, KURE, TWEO CVPR'26, Q-Ready, LSQ-QAT)
into a single clean master CSV: artifacts/external_models_master.csv."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
ART = REPO_ROOT / "artifacts"
OUT_CSV = ART / "external_models_master.csv"


def jload_opt(rel: str) -> Optional[dict]:
    p = ART / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main() -> None:
    rows: List[Dict] = []

    def add(
        paper: str, venue: str, arch: str, norm_head: str, params_m: float, dataset: str,
        method: str, crest_max, act_max_med, fp32_mae, fp32_rmse,
        w8_mae, w48_mae, w48_mrr, w44_mae, w44_rmse, w44_mrr, w44_zpr,
        lsq30_mae="", lsq30_mrr="", source_json: str = "",
    ) -> None:
        rows.append({
            "paper": paper,
            "venue": venue,
            "arch": arch,
            "norm_head": norm_head,
            "params_M": params_m,
            "dataset": dataset,
            "method": method,
            "crest_max": crest_max,
            "act_max_med": act_max_med,
            "FP32_MAE": fp32_mae,
            "FP32_RMSE": fp32_rmse,
            "W8A8_RTN_MAE": w8_mae,
            "W4A8_RTN_MAE": w48_mae,
            "W4A8_RTN_MRR": w48_mrr,
            "W4A4_RTN_MAE": w44_mae,
            "W4A4_RTN_RMSE": w44_rmse,
            "W4A4_RTN_MRR": w44_mrr,
            "W4A4_RTN_ZPR_pct": w44_zpr,
            "W4A4_LSQ30_MAE": lsq30_mae,
            "W4A4_LSQ30_MRR": lsq30_mrr,
            "source_json": source_json,
        })

    # 1. CSRNet (CVPR'18, VGG16, SHA)
    b_csr = jload_opt("milestone_b_external/diag_csrnet_sha.json")
    c1 = jload_opt("milestone_c1/c1_external_eval.json")
    c2 = jload_opt("milestone_c2/c2_external_and_mixed.json")
    g12 = jload_opt("milestone_e_tcsvt/g1_g2_external_parity.json")
    p3 = jload_opt("milestone_d_plus1/table_p3_vgg_lsq.json")
    e2_dm_t = jload_opt("milestone_e_proofs/e2_dmcount_tweo_cvpr26.json")

    if b_csr:
        s = b_csr["sweep"]
        add("CSRNet", "CVPR'18", "VGG16", "None/ReLU", 16.26, "SHA (182)", "Orig",
            b_csr["xray"]["top3_weight"][0]["crest_max"], b_csr["xray"]["top3_act"][0]["max_med"],
            b_csr["FP32"]["MAE"], b_csr["FP32"]["RMSE"],
            s["W8A8_RTN"]["MAE"], s["W4A8_RTN"]["MAE"], s["W4A8_RTN"]["MRR"],
            s["W4A4_RTN"]["MAE"], s["W4A4_RTN"]["RMSE"], s["W4A4_RTN"]["MRR"], s["W4A4_RTN"]["ZPR_pct"],
            source_json="milestone_b_external/diag_csrnet_sha.json")
    if c1 and "csrnet_sha_kure" in c1:
        d = c1["csrnet_sha_kure"]; s = d["sweep"]
        add("CSRNet", "CVPR'18", "VGG16", "None/ReLU", 16.26, "SHA (182)", "KURE (NeurIPS'20)",
            d["xray"]["top3_weight"][0]["crest_max"], d["xray"]["top3_act"][0]["max_med"],
            d["FP32"]["MAE"], d["FP32"]["RMSE"],
            s["W8A8_RTN"]["MAE"], s["W4A8_RTN"]["MAE"], s["W4A8_RTN"]["MRR"],
            s["W4A4_RTN"]["MAE"], s["W4A4_RTN"]["RMSE"], s["W4A4_RTN"]["MRR"], s["W4A4_RTN"]["ZPR_pct"],
            source_json="milestone_c1/c1_external_eval.json")
    if g12 and "csrnet_sha_tweo_cvpr26" in g12:
        d = g12["csrnet_sha_tweo_cvpr26"]; r = d["RTN"]
        add("CSRNet", "CVPR'18", "VGG16", "None/ReLU", 16.26, "SHA (182)", "TWEO (CVPR'26)",
            d["crest_max"], d["act_max_med"], d["FP32"]["MAE"], d["FP32"]["RMSE"],
            r["W8A8"]["MAE"], r["W4A8"]["MAE"], r["W4A8"]["MRR"],
            r["W4A4"]["MAE"], r["W4A4"]["RMSE"], r["W4A4"]["MRR"], r["W4A4"]["ZPR_pct"],
            source_json="milestone_e_tcsvt/g1_g2_external_parity.json")
    if c2 and "csrnet_sha_qready_v2" in c2["c2_ptq"]:
        d = c2["c2_ptq"]["csrnet_sha_qready_v2"]; s = d["sweep"]
        add("CSRNet", "CVPR'18", "VGG16", "None/ReLU", 16.26, "SHA (182)", "Q-Ready (Ours, 0 GT)",
            d["xray"]["top3_weight"][0]["crest_max"], d["xray"]["top3_act"][0]["max_med"],
            d["FP32"]["MAE"], d["FP32"]["RMSE"],
            s["W8A8_RTN"]["MAE"], s["W4A8_RTN"]["MAE"], s["W4A8_RTN"]["MRR"],
            s["W4A4_RTN"]["MAE"], s["W4A4_RTN"]["RMSE"], s["W4A4_RTN"]["MRR"], s["W4A4_RTN"]["ZPR_pct"],
            source_json="milestone_c2/c2_external_and_mixed.json")

    # 2. DM-Count (NeurIPS'20, VGG19, QNRF)
    b_dm = jload_opt("milestone_b_external/diag_dmcount_qnrf.json")
    if b_dm:
        s = b_dm["sweep"]
        add("DM-Count", "NeurIPS'20", "VGG19", "None/ReLU", 21.50, "UCF-QNRF (334)", "Orig",
            b_dm["xray"]["top3_weight"][0]["crest_max"], b_dm["xray"]["top3_act"][0]["max_med"],
            b_dm["FP32"]["MAE"], b_dm["FP32"]["RMSE"],
            s["W8A8_RTN"]["MAE"], s["W4A8_RTN"]["MAE"], s["W4A8_RTN"]["MRR"],
            s["W4A4_RTN"]["MAE"], s["W4A4_RTN"]["RMSE"], s["W4A4_RTN"]["MRR"], s["W4A4_RTN"]["ZPR_pct"],
            lsq30_mae=p3["dmcount_direct"]["W4A4_LSQ30"]["MAE"] if p3 else "",
            lsq30_mrr=p3["dmcount_direct"]["W4A4_LSQ30"]["MRR"] if p3 else "",
            source_json="milestone_b_external/diag_dmcount_qnrf.json")
    if c1 and "dmcount_qnrf_kure" in c1:
        d = c1["dmcount_qnrf_kure"]; s = d["sweep"]
        add("DM-Count", "NeurIPS'20", "VGG19", "None/ReLU", 21.50, "UCF-QNRF (334)", "KURE (NeurIPS'20)",
            d["xray"]["top3_weight"][0]["crest_max"], d["xray"]["top3_act"][0]["max_med"],
            d["FP32"]["MAE"], d["FP32"]["RMSE"],
            s["W8A8_RTN"]["MAE"], s["W4A8_RTN"]["MAE"], s["W4A8_RTN"]["MRR"],
            s["W4A4_RTN"]["MAE"], s["W4A4_RTN"]["RMSE"], s["W4A4_RTN"]["MRR"], s["W4A4_RTN"]["ZPR_pct"],
            source_json="milestone_c1/c1_external_eval.json")
    if e2_dm_t:
        r = e2_dm_t["RTN"]
        add("DM-Count", "NeurIPS'20", "VGG19", "None/ReLU", 21.50, "UCF-QNRF (334)", "TWEO (CVPR'26)",
            e2_dm_t["crest_max"], e2_dm_t["act_max_med"], e2_dm_t["FP32"]["MAE"], e2_dm_t["FP32"]["RMSE"],
            "", r["W4A8"]["MAE"], r["W4A8"]["MRR"],
            r["W4A4"]["MAE"], r["W4A4"]["RMSE"], r["W4A4"]["MRR"], r["W4A4"]["ZPR_pct"],
            source_json="milestone_e_proofs/e2_dmcount_tweo_cvpr26.json")
    if c1 and "dmcount_qnrf_qready" in c1:
        d = c1["dmcount_qnrf_qready"]; s = d["sweep"]
        add("DM-Count", "NeurIPS'20", "VGG19", "None/ReLU", 21.50, "UCF-QNRF (334)", "Q-Ready (Ours, 0 GT)",
            d["xray"]["top3_weight"][0]["crest_max"], d["xray"]["top3_act"][0]["max_med"],
            d["FP32"]["MAE"], d["FP32"]["RMSE"],
            s["W8A8_RTN"]["MAE"], s["W4A8_RTN"]["MAE"], s["W4A8_RTN"]["MRR"],
            s["W4A4_RTN"]["MAE"], s["W4A4_RTN"]["RMSE"], s["W4A4_RTN"]["MRR"], s["W4A4_RTN"]["ZPR_pct"],
            lsq30_mae=p3["dmcount_qready"]["W4A4_LSQ30"]["MAE"] if p3 else "",
            lsq30_mrr=p3["dmcount_qready"]["W4A4_LSQ30"]["MRR"] if p3 else "",
            source_json="milestone_c1/c1_external_eval.json")

    # 3. BL (ICCV'19, VGG19, QNRF)
    b_bl = jload_opt("milestone_b_external/diag_bl_qnrf.json")
    if b_bl:
        s = b_bl["sweep"]
        add("BL", "ICCV'19", "VGG19", "None/ReLU", 21.50, "UCF-QNRF (334)", "Orig",
            b_bl["xray"]["top3_weight"][0]["crest_max"], b_bl["xray"]["top3_act"][0]["max_med"],
            b_bl["FP32"]["MAE"], b_bl["FP32"]["RMSE"],
            s["W8A8_RTN"]["MAE"], s["W4A8_RTN"]["MAE"], s["W4A8_RTN"]["MRR"],
            s["W4A4_RTN"]["MAE"], s["W4A4_RTN"]["RMSE"], s["W4A4_RTN"]["MRR"], s["W4A4_RTN"]["ZPR_pct"],
            lsq30_mae=p3["bl_direct"]["W4A4_LSQ30"]["MAE"] if p3 else "",
            lsq30_mrr=p3["bl_direct"]["W4A4_LSQ30"]["MRR"] if p3 else "",
            source_json="milestone_b_external/diag_bl_qnrf.json")
    if c1 and "bl_qnrf_kure" in c1:
        d = c1["bl_qnrf_kure"]; s = d["sweep"]
        add("BL", "ICCV'19", "VGG19", "None/ReLU", 21.50, "UCF-QNRF (334)", "KURE (NeurIPS'20)",
            d["xray"]["top3_weight"][0]["crest_max"], d["xray"]["top3_act"][0]["max_med"],
            d["FP32"]["MAE"], d["FP32"]["RMSE"],
            s["W8A8_RTN"]["MAE"], s["W4A8_RTN"]["MAE"], s["W4A8_RTN"]["MRR"],
            s["W4A4_RTN"]["MAE"], s["W4A4_RTN"]["RMSE"], s["W4A4_RTN"]["MRR"], s["W4A4_RTN"]["ZPR_pct"],
            source_json="milestone_c1/c1_external_eval.json")
    if g12 and "bl_qnrf_tweo_cvpr26" in g12:
        d = g12["bl_qnrf_tweo_cvpr26"]; r = d["RTN"]
        add("BL", "ICCV'19", "VGG19", "None/ReLU", 21.50, "UCF-QNRF (334)", "TWEO (CVPR'26)",
            d["crest_max"], d["act_max_med"], d["FP32"]["MAE"], d["FP32"]["RMSE"],
            r["W8A8"]["MAE"], r["W4A8"]["MAE"], r["W4A8"]["MRR"],
            r["W4A4"]["MAE"], r["W4A4"]["RMSE"], r["W4A4"]["MRR"], r["W4A4"]["ZPR_pct"],
            source_json="milestone_e_tcsvt/g1_g2_external_parity.json")
    if c2 and "bl_qnrf_qready_v2_best" in c2["c2_ptq"]:
        d = c2["c2_ptq"]["bl_qnrf_qready_v2_best"]; s = d["sweep"]
        add("BL", "ICCV'19", "VGG19", "None/ReLU", 21.50, "UCF-QNRF (334)", "Q-Ready (Ours, 0 GT)",
            d["xray"]["top3_weight"][0]["crest_max"], d["xray"]["top3_act"][0]["max_med"],
            d["FP32"]["MAE"], d["FP32"]["RMSE"],
            s["W8A8_RTN"]["MAE"], s["W4A8_RTN"]["MAE"], s["W4A8_RTN"]["MRR"],
            s["W4A4_RTN"]["MAE"], s["W4A4_RTN"]["RMSE"], s["W4A4_RTN"]["MRR"], s["W4A4_RTN"]["ZPR_pct"],
            lsq30_mae=p3["bl_qready"]["W4A4_LSQ30"]["MAE"] if p3 else "",
            lsq30_mrr=p3["bl_qready"]["W4A4_LSQ30"]["MRR"] if p3 else "",
            source_json="milestone_c2/c2_external_and_mixed.json")

    # 4. CLIP-EBC ViT-B/16 (ICME'25, NWPU)
    e4 = jload_opt("milestone_e_proofs/e4_clip_ebc_kl.json")
    clip_orig = jload_opt("milestone_d_plus2/clip_ebc_vit_b16_nwpu.json")
    if e4 and clip_orig:
        add("CLIP-EBC ViT-B/16", "ICME'25", "ViT-B/16", "LN/EBC-Bins", 86.00, "NWPU-val (500)", "Orig (P99.9)",
            clip_orig["orig_xray"]["top3_weight"][0]["crest_max"], clip_orig["orig_xray"]["top3_act"][0]["max_med"],
            e4["orig_FP32"]["MAE"], e4["orig_FP32"].get("RMSE", ""),
            clip_orig["orig_RTN"]["W8A8"]["MAE"],
            e4["orig_P999_RTN"]["W4A8"]["MAE"], e4["orig_P999_RTN"]["W4A8"]["MRR"],
            e4["orig_P999_RTN"]["W4A4"]["MAE"], e4["orig_P999_RTN"]["W4A4"].get("RMSE", ""),
            e4["orig_P999_RTN"]["W4A4"]["MRR"], e4["orig_P999_RTN"]["W4A4"]["ZPR_pct"],
            source_json="milestone_e_proofs/e4_clip_ebc_kl.json")
        add("CLIP-EBC ViT-B/16", "ICME'25", "ViT-B/16", "LN/EBC-Bins", 86.00, "NWPU-val (500)", "Q-Ready-KL (Ours, 0 GT)",
            "", "", e4["qready_kl_FP32"]["MAE"], e4["qready_kl_FP32"].get("RMSE", ""),
            "",
            e4["qready_kl_RTN"]["W4A8"]["MAE"], e4["qready_kl_RTN"]["W4A8"]["MRR"],
            e4["qready_kl_RTN"]["W4A4"]["MAE"], e4["qready_kl_RTN"]["W4A4"].get("RMSE", ""),
            e4["qready_kl_RTN"]["W4A4"]["MRR"], e4["qready_kl_RTN"]["W4A4"]["ZPR_pct"],
            source_json="milestone_e_proofs/e4_clip_ebc_kl.json")

    # 5. P2PNet (ICCV'21, VGG16-BN + FPN + Point Head, SHA)
    p2p = jload_opt("milestone_e_tcsvt/p2pnet_sha_diagnosis_and_qready.json")
    if p2p:
        pm = round(p2p["params"] / 1e6, 2)
        for key, label in [("orig", "Orig"), ("kure", "KURE (NeurIPS'20)"), ("tweo", "TWEO (CVPR'26)"), ("qready", "Q-Ready (Ours, 0 GT)")]:
            if key in p2p:
                d = p2p[key]; r = d["RTN"]
                add("P2PNet", "ICCV'21", "VGG16-BN+FPN", "BN/PointHead", pm, "SHA (182)", label,
                    d["crest_max"], d["act_max_med"], d["FP32"]["MAE"], d["FP32"]["RMSE"],
                    r["W8A8"]["MAE"], r["W4A8"]["MAE"], r["W4A8"]["MRR"],
                    r["W4A4"]["MAE"], r["W4A4"]["RMSE"], r["W4A4"]["MRR"], r["W4A4"]["ZPR_pct"],
                    source_json="milestone_e_tcsvt/p2pnet_sha_diagnosis_and_qready.json")

    # 6. PET (ICCV'23, VGG16-BN + Quadtree Point-Query Transformer, SHA)
    pet = jload_opt("milestone_e_tcsvt/pet_sha_diagnosis_and_qready.json")
    if pet:
        pm = round(pet["params"] / 1e6, 2)
        for key, label in [("orig", "Orig"), ("kure", "KURE (NeurIPS'20)"), ("tweo", "TWEO (CVPR'26)"), ("qready", "Q-Ready (Ours, 0 GT)")]:
            if key in pet:
                d = pet[key]; r = d["RTN"]
                add("PET", "ICCV'23", "VGG16-BN+Transformer", "BN+LN/Quadtree", pm, "SHA (182)", label,
                    d["crest_max"], d["act_max_med"], d["FP32"]["MAE"], d["FP32"]["RMSE"],
                    r["W8A8"]["MAE"], r["W4A8"]["MAE"], r["W4A8"]["MRR"],
                    r["W4A4"]["MAE"], r["W4A4"]["RMSE"], r["W4A4"]["MRR"], r["W4A4"]["ZPR_pct"],
                    source_json="milestone_e_tcsvt/pet_sha_diagnosis_and_qready.json")

    # 7. CLIP-EBC ResNet50 (ICME'25, ResNet50-BN, SHA)
    r50 = jload_opt("milestone_e_tcsvt/clip_ebc_r50_sha_diagnosis_and_qready.json")
    if r50:
        pm = round(r50["params"] / 1e6, 2)
        for key, label in [("orig", "Orig"), ("kure", "KURE (NeurIPS'20)"), ("tweo", "TWEO (CVPR'26)"), ("qready", "Q-Ready (Ours, 0 GT)")]:
            if key in r50:
                d = r50[key]; r = d["RTN"]
                add("CLIP-EBC ResNet50", "ICME'25", "ResNet50-BN", "BN/EBC-Bins", pm, "SHA (182)", label,
                    d["crest_max"], d["act_max_med"], d["FP32"]["MAE"], d["FP32"]["RMSE"],
                    r["W8A8"]["MAE"], r["W4A8"]["MAE"], r["W4A8"]["MRR"],
                    r["W4A4"]["MAE"], r["W4A4"]["RMSE"], r["W4A4"]["MRR"], r["W4A4"]["ZPR_pct"],
                    source_json="milestone_e_tcsvt/clip_ebc_r50_sha_diagnosis_and_qready.json")

    # 7. ZIP-N (MobileNetV4-Conv-S, 3.37M) & ZIP-T (MobileNetV4-Conv-M, 12.40M) on SHA
    zip_nt = jload_opt("milestone_e_tcsvt/zip_nt_sha_diagnosis_and_qready.json")
    if zip_nt:
        for zkey, pname, arch in [
            ("zip_n_sha", "ZIP-N (MobileNetV4-S)", "MobileNetV4-Conv-S"),
            ("zip_t_sha", "ZIP-T (MobileNetV4-M)", "MobileNetV4-Conv-M"),
        ]:
            if zkey in zip_nt:
                zd = zip_nt[zkey]
                pm = round(zd["params"] / 1e6, 2)
                for key, label in [("orig", "Orig"), ("kure", "KURE (NeurIPS'20)"), ("tweo", "TWEO (CVPR'26)"), ("qready", "Q-Ready (Ours, 0 GT)")]:
                    if key in zd:
                        d = zd[key]; r = d["RTN"]
                        add(pname, "HF'25", arch, "BN/ZIP-Bins", pm, "SHA (182)", label,
                            d["crest_max"], d["act_max_med"], d["FP32"]["MAE"], d["FP32"]["RMSE"],
                            r["W8A8"]["MAE"], r["W4A8"]["MAE"], r["W4A8"]["MRR"],
                            r["W4A4"]["MAE"], r["W4A4"]["RMSE"], r["W4A4"]["MRR"], r["W4A4"]["ZPR_pct"],
                            source_json="milestone_e_tcsvt/zip_nt_sha_diagnosis_and_qready.json")

    # 8. Multi-dataset sweep (SHB, UCF-QNRF, NWPU-val) for PET, ZIP-N, ZIP-T
    mds = jload_opt("milestone_e_tcsvt/multidataset_external_sweep.json")
    if mds:
        for k, d in mds.items():
            r = d["RTN"]
            venue = "ICCV'23" if k.startswith("pet") else "HF'25"
            add(d["paper"], venue, d["arch"], d["norm_head"], round(d["params"] / 1e6, 2),
                d["dataset"], "Orig", d["crest_max"], d["act_max_med"],
                d["FP32"]["MAE"], d["FP32"]["RMSE"],
                r["W8A8"]["MAE"], r["W4A8"]["MAE"], r["W4A8"]["MRR"],
                r["W4A4"]["MAE"], r["W4A4"]["RMSE"], r["W4A4"]["MRR"], r["W4A4"]["ZPR_pct"],
                source_json="milestone_e_tcsvt/multidataset_external_sweep.json")

    fieldnames = list(rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} verified external model rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
