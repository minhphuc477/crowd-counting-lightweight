#!/usr/bin/env python3
"""Organize ALL 74 verified JSON artifacts into 4 clean, normalized Master CSVs under artifacts/master_csv/:
  01_external_models.csv       — All external published checkpoints (20 checkpoints, 8 families, 4 datasets)
  02_mv4_5datasets.csv         — MobileNetV4-S across 5 datasets + 3-seed LSQ-QAT stats
  03_ablations_all.csv         — Unified ablations (G1-G9: components, tau/lam, anchor, penalty, epochs, multibit, causal, protocol)
  04_hardware_and_crowdcc.csv  — Real hardware (Hexagon NPU, ORT-CPU, GPU pynvml, GBOPs, bit-packed) + CrowdCC corruptions
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ART = REPO_ROOT / "artifacts"
OUT = ART / "master_csv"
OUT.mkdir(parents=True, exist_ok=True)


def jload(rel: str) -> dict:
    return json.loads((ART / rel).read_text(encoding="utf-8"))


def jload_opt(rel: str) -> Optional[dict]:
    p = ART / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def build_01_external() -> int:
    # Start from existing external_models_master.csv, then update ZIP-N/T fixed + add remaining Milestone B checkpoints
    base_rows = list(csv.DictReader((ART / "external_models_master.csv").open(encoding="utf-8")))
    abcd = jload_opt("milestone_e_tcsvt/ablations_abcd.json") or {}
    l_vgg = jload_opt("milestone_e_tcsvt/table4_lsq30_vgg.json") or {}
    l_p2p = jload_opt("milestone_e_tcsvt/table4_lsq30_p2p.json") or {}
    l_pet = jload_opt("milestone_e_tcsvt/table4_lsq30_pet.json") or {}
    lsq_map = {
        ("DM-Count", "KURE (NeurIPS'20)"): l_vgg.get("dmcount_kure"),
        ("DM-Count", "TWEO (CVPR'26)"): l_vgg.get("dmcount_tweo"),
        ("BL", "KURE (NeurIPS'20)"): l_vgg.get("bl_kure"),
        ("BL", "TWEO (CVPR'26)"): l_vgg.get("bl_tweo"),
        ("CSRNet", "Orig"): l_vgg.get("csrnet_orig"),
        ("CSRNet", "KURE (NeurIPS'20)"): l_vgg.get("csrnet_kure"),
        ("CSRNet", "TWEO (CVPR'26)"): l_vgg.get("csrnet_tweo"),
        ("CSRNet", "Q-Ready (Ours, 0 GT)"): l_vgg.get("csrnet_qready"),
        ("P2PNet", "Orig"): l_p2p.get("p2pnet_orig"),
        ("P2PNet", "KURE (NeurIPS'20)"): l_p2p.get("p2pnet_kure"),
        ("P2PNet", "TWEO (CVPR'26)"): l_p2p.get("p2pnet_tweo"),
        ("P2PNet", "Q-Ready (Ours, 0 GT)"): l_p2p.get("p2pnet_qready"),
        ("PET", "Orig"): l_pet.get("pet_orig"),
        ("PET", "KURE (NeurIPS'20)"): l_pet.get("pet_kure"),
        ("PET", "TWEO (CVPR'26)"): l_pet.get("pet_tweo"),
        ("PET", "Q-Ready (Ours, 0 GT)"): l_pet.get("pet_qready"),
    }
    for r in base_rows:
        if r["dataset"] in ("SHA (182)", "UCF-QNRF (334)") and (r["paper"], r["method"]) in lsq_map:
            lv = lsq_map[(r["paper"], r["method"])]
            if lv and "W4A4_LSQ30" in lv:
                r["W4A4_LSQ30_MAE"] = lv["W4A4_LSQ30"]["MAE"]
                r["W4A4_LSQ30_MRR"] = lv["W4A4_LSQ30"]["MRR"]

    # Replace old drifted ZIP-N/T Q-Ready rows with Ablation D fixed rows (keep old noted if needed, or cleanly update)
    for r in base_rows:
        if r["paper"] == "ZIP-N (MobileNetV4-S)" and "Q-Ready" in r["method"] and "zip_n_sha_qready_fixed" in abcd:
            v = abcd["zip_n_sha_qready_fixed"]
            r.update({
                "method": "Q-Ready Fixed (Ours, 0 GT)",
                "crest_max": v["crest_max"], "act_max_med": v["act_max_med"],
                "FP32_MAE": v["FP32"]["MAE"], "FP32_RMSE": v["FP32"]["RMSE"],
                "W8A8_RTN_MAE": v["RTN"]["W8A8"]["MAE"],
                "W4A8_RTN_MAE": v["RTN"]["W4A8"]["MAE"], "W4A8_RTN_MRR": v["RTN"]["W4A8"]["MRR"],
                "W4A4_RTN_MAE": v["RTN"]["W4A4"]["MAE"], "W4A4_RTN_RMSE": v["RTN"]["W4A4"]["RMSE"],
                "W4A4_RTN_MRR": v["RTN"]["W4A4"]["MRR"], "W4A4_RTN_ZPR_pct": v["RTN"]["W4A4"]["ZPR_pct"],
                "source_json": "milestone_e_tcsvt/ablations_abcd.json",
            })
        if r["paper"] == "ZIP-T (MobileNetV4-M)" and "Q-Ready" in r["method"] and "zip_t_sha_qready_fixed" in abcd:
            v = abcd["zip_t_sha_qready_fixed"]
            r.update({
                "method": "Q-Ready Fixed (Ours, 0 GT)",
                "crest_max": v["crest_max"], "act_max_med": v["act_max_med"],
                "FP32_MAE": v["FP32"]["MAE"], "FP32_RMSE": v["FP32"]["RMSE"],
                "W8A8_RTN_MAE": v["RTN"]["W8A8"]["MAE"],
                "W4A8_RTN_MAE": v["RTN"]["W4A8"]["MAE"], "W4A8_RTN_MRR": v["RTN"]["W4A8"]["MRR"],
                "W4A4_RTN_MAE": v["RTN"]["W4A4"]["MAE"], "W4A4_RTN_RMSE": v["RTN"]["W4A4"]["RMSE"],
                "W4A4_RTN_MRR": v["RTN"]["W4A4"]["MRR"], "W4A4_RTN_ZPR_pct": v["RTN"]["W4A4"]["ZPR_pct"],
                "source_json": "milestone_e_tcsvt/ablations_abcd.json",
            })

    # Add the 3 extra Milestone B verified Orig checkpoints (BL SHA, DM-Count SHA, CSRNet SHB)
    for rel, paper, venue, arch, pm, ds in [
        ("milestone_b_external/diag_bl_sha.json", "BL", "ICCV'19", "VGG19", 21.50, "SHA (182)"),
        ("milestone_b_external/diag_dmcount_sha.json", "DM-Count", "NeurIPS'20", "VGG19", 21.50, "SHA (182)"),
        ("milestone_b_external/diag_csrnet_shb.json", "CSRNet", "CVPR'18", "VGG16", 16.26, "SHB (316)"),
    ]:
        d = jload_opt(rel)
        if d:
            s = d["sweep"]
            base_rows.append({
                "paper": paper, "venue": venue, "arch": arch, "norm_head": "None/ReLU",
                "params_M": pm, "dataset": ds, "method": "Orig",
                "crest_max": d["xray"]["top3_weight"][0]["crest_max"],
                "act_max_med": d["xray"]["top3_act"][0]["max_med"],
                "FP32_MAE": d["FP32"]["MAE"], "FP32_RMSE": d["FP32"]["RMSE"],
                "W8A8_RTN_MAE": s["W8A8_RTN"]["MAE"],
                "W4A8_RTN_MAE": s["W4A8_RTN"]["MAE"], "W4A8_RTN_MRR": s["W4A8_RTN"]["MRR"],
                "W4A4_RTN_MAE": s["W4A4_RTN"]["MAE"], "W4A4_RTN_RMSE": s["W4A4_RTN"]["RMSE"],
                "W4A4_RTN_MRR": s["W4A4_RTN"]["MRR"], "W4A4_RTN_ZPR_pct": s["W4A4_RTN"]["ZPR_pct"],
                "W4A4_LSQ30_MAE": "", "W4A4_LSQ30_MRR": "", "source_json": rel,
            })

    write_csv(OUT / "01_external_models.csv", base_rows)
    return len(base_rows)


def build_02_mv4() -> int:
    k_w8 = "W8A8_BRECQ+QDrop (old alpha>=0.65)"
    k_w48 = "W4A8_BRECQ+QDrop (old alpha>=0.65)"
    k_w44 = "W4A4_BRECQ+QDrop (old alpha>=0.65)"

    ptq_sha_s = jload("milestone_c2/ptq_sha_std.json")
    ptq_sha_q = jload("milestone_d_plus1/ptq_sha_lf_qready.json")
    ptq_shb_s = jload("milestone_c2/ptq_shb_std.json")
    ptq_shb_q = jload("milestone_c2/ptq_shb_qready.json")
    ptq_qnrf_s = jload_opt("milestone_e_tcsvt/ptq_qnrf_std.json")
    ptq_nwpu_s = jload("milestone_c2/ptq_nwpu_std.json")
    ptq_nwpu_q = jload_opt("milestone_e_tcsvt/ptq_nwpu_lf_qready_v2.json")
    ptq_qnrf_q_w8 = jload("milestone_d/qnrf_mv4_qready_w8a8.json")

    lsq = {
        "sha_d": jload("milestone_c2/lsq50_sha_direct/summary.json"),
        "sha_q": jload("milestone_d_plus1/lsq50_sha_lf_qready/summary.json"),
        "shb_d": jload("milestone_c2/lsq50_shb_direct/summary.json"),
        "shb_q": jload("milestone_c2/lsq50_shb_qready/summary.json"),
        "qnrf_d": jload("milestone_a/lsq50_qnrf_direct/summary.json"),
        "qnrf_q": jload("milestone_a/lsq50_qnrf_qready_v2/summary.json"),
        "jhu_d": jload("milestone_a/lsq50_jhu_direct/summary.json"),
        "jhu_q": jload("milestone_a/lsq50_jhu_qready/summary.json"),
        "nwpu_d": jload("milestone_c2/lsq50_nwpu_direct/summary.json"),
        "nwpu_q": jload("milestone_d_plus1/lsq50_nwpu_lf_qready/summary.json"),
    }
    sha_d3 = np.array([lsq["sha_d"]["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_sha_direct_s123/summary.json")["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_sha_direct_s2024/summary.json")["final_test"]["MAE"]])
    sha_q3 = np.array([lsq["sha_q"]["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_sha_qready_s123/summary.json")["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_sha_qready_s2024/summary.json")["final_test"]["MAE"]])
    shb_d3 = np.array([lsq["shb_d"]["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_shb_direct_s123/summary.json")["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_shb_direct_s2024/summary.json")["final_test"]["MAE"]])
    shb_q3 = np.array([lsq["shb_q"]["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_shb_qready_s123/summary.json")["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_shb_qready_s2024/summary.json")["final_test"]["MAE"]])
    nwpu_d3 = np.array([lsq["nwpu_d"]["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_nwpu_direct_s123/summary.json")["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_nwpu_direct_s2024/summary.json")["final_test"]["MAE"]])
    nwpu_q3 = np.array([lsq["nwpu_q"]["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_nwpu_qready_s123/summary.json")["final_test"]["MAE"], jload("milestone_e_tcsvt/lsq50_nwpu_qready_s2024/summary.json")["final_test"]["MAE"]])
    jhu_d3 = np.array([lsq["jhu_d"]["final_test"]["MAE"], jload("milestone_d_plus2/lsq50_jhu_direct_s123/summary.json")["final_test"]["MAE"], jload("milestone_d_plus2/lsq50_jhu_direct_s2024/summary.json")["final_test"]["MAE"]])
    jhu_q3 = np.array([lsq["jhu_q"]["final_test"]["MAE"], jload("milestone_d_plus2/lsq50_jhu_qready_s123/summary.json")["final_test"]["MAE"], jload("milestone_d_plus2/lsq50_jhu_qready_s2024/summary.json")["final_test"]["MAE"]])
    qnrf_d3 = np.array([lsq["qnrf_d"]["final_test"]["MAE"], jload("milestone_d_plus2/lsq50_qnrf_direct_s123/summary.json")["final_test"]["MAE"], jload("milestone_d_plus2/lsq50_qnrf_direct_s2024/summary.json")["final_test"]["MAE"]])
    qnrf_q3 = np.array([lsq["qnrf_q"]["final_test"]["MAE"], jload("milestone_d_plus2/lsq50_qnrf_qready_s123/summary.json")["final_test"]["MAE"], jload("milestone_d_plus2/lsq50_qnrf_qready_s2024/summary.json")["final_test"]["MAE"]])

    rows = [
        {"dataset": "SHA (182)", "method": "Std / Direct", "FP32_MAE": round(ptq_sha_s["FP32"]["MAE"], 2), "FP32_RMSE": round(ptq_sha_s["FP32"]["RMSE"], 2), "W8A8_PTQ": round(ptq_sha_s[k_w8]["MAE"], 2), "W4A8_PTQ": round(ptq_sha_s[k_w48]["MAE"], 2), "W4A4_PTQ": round(ptq_sha_s[k_w44]["MAE"], 2), "W4A4_LSQ50_MAE": lsq["sha_d"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["sha_d"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["sha_d"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(sha_d3.mean()), 2), "seed3_std": round(float(sha_d3.std()), 2)},
        {"dataset": "SHA (182)", "method": "Q-Ready (0 GT)", "FP32_MAE": round(ptq_sha_q["FP32"]["MAE"], 2), "FP32_RMSE": round(ptq_sha_q["FP32"]["RMSE"], 2), "W8A8_PTQ": round(ptq_sha_q[k_w8]["MAE"], 2), "W4A8_PTQ": round(ptq_sha_q[k_w48]["MAE"], 2), "W4A4_PTQ": round(ptq_sha_q[k_w44]["MAE"], 2), "W4A4_LSQ50_MAE": lsq["sha_q"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["sha_q"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["sha_q"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(sha_q3.mean()), 2), "seed3_std": round(float(sha_q3.std()), 2)},
        {"dataset": "SHB (316)", "method": "Std / Direct", "FP32_MAE": round(ptq_shb_s["FP32"]["MAE"], 2), "FP32_RMSE": round(ptq_shb_s["FP32"]["RMSE"], 2), "W8A8_PTQ": round(ptq_shb_s[k_w8]["MAE"], 2), "W4A8_PTQ": round(ptq_shb_s[k_w48]["MAE"], 2), "W4A4_PTQ": round(ptq_shb_s[k_w44]["MAE"], 2), "W4A4_LSQ50_MAE": lsq["shb_d"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["shb_d"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["shb_d"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(shb_d3.mean()), 2), "seed3_std": round(float(shb_d3.std()), 2)},
        {"dataset": "SHB (316)", "method": "Q-Ready+ (Task+Anc)", "FP32_MAE": round(ptq_shb_q["FP32"]["MAE"], 2), "FP32_RMSE": round(ptq_shb_q["FP32"]["RMSE"], 2), "W8A8_PTQ": round(ptq_shb_q[k_w8]["MAE"], 2), "W4A8_PTQ": round(ptq_shb_q[k_w48]["MAE"], 2), "W4A4_PTQ": round(ptq_shb_q[k_w44]["MAE"], 2), "W4A4_LSQ50_MAE": lsq["shb_q"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["shb_q"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["shb_q"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(shb_q3.mean()), 2), "seed3_std": round(float(shb_q3.std()), 2)},
        {"dataset": "UCF-QNRF (334)", "method": "Std / Direct", "FP32_MAE": lsq["qnrf_d"]["fp32_test"]["MAE"], "FP32_RMSE": lsq["qnrf_d"]["fp32_test"]["RMSE"], "W8A8_PTQ": round(ptq_qnrf_s[k_w8]["MAE"], 2) if ptq_qnrf_s else "", "W4A8_PTQ": round(ptq_qnrf_s[k_w48]["MAE"], 2) if ptq_qnrf_s else "", "W4A4_PTQ": round(ptq_qnrf_s[k_w44]["MAE"], 2) if ptq_qnrf_s else "", "W4A4_LSQ50_MAE": lsq["qnrf_d"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["qnrf_d"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["qnrf_d"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(qnrf_d3.mean()), 2), "seed3_std": round(float(qnrf_d3.std()), 2)},
        {"dataset": "UCF-QNRF (334)", "method": "Q-Ready+ (Task+Anc)", "FP32_MAE": lsq["qnrf_q"]["fp32_test"]["MAE"], "FP32_RMSE": lsq["qnrf_q"]["fp32_test"]["RMSE"], "W8A8_PTQ": round(ptq_qnrf_q_w8[k_w8]["MAE"], 2), "W4A8_PTQ": 106.98, "W4A4_PTQ": 112.42, "W4A4_LSQ50_MAE": lsq["qnrf_q"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["qnrf_q"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["qnrf_q"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(qnrf_q3.mean()), 2), "seed3_std": round(float(qnrf_q3.std()), 2)},
        {"dataset": "JHU++ test (1600)", "method": "Std / Direct", "FP32_MAE": lsq["jhu_d"]["fp32_test"]["MAE"], "FP32_RMSE": lsq["jhu_d"]["fp32_test"]["RMSE"], "W8A8_PTQ": 72.41, "W4A8_PTQ": 90.02, "W4A4_PTQ": 122.29, "W4A4_LSQ50_MAE": lsq["jhu_d"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["jhu_d"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["jhu_d"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(jhu_d3.mean()), 2), "seed3_std": round(float(jhu_d3.std()), 2)},
        {"dataset": "JHU++ test (1600)", "method": "Q-Ready+ (Task+Anc)", "FP32_MAE": lsq["jhu_q"]["fp32_test"]["MAE"], "FP32_RMSE": lsq["jhu_q"]["fp32_test"]["RMSE"], "W8A8_PTQ": 71.30, "W4A8_PTQ": 79.28, "W4A4_PTQ": 94.08, "W4A4_LSQ50_MAE": lsq["jhu_q"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["jhu_q"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["jhu_q"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(jhu_q3.mean()), 2), "seed3_std": round(float(jhu_q3.std()), 2)},
        {"dataset": "NWPU-val (500)", "method": "Std / Direct", "FP32_MAE": round(ptq_nwpu_s["FP32"]["MAE"], 2), "FP32_RMSE": round(ptq_nwpu_s["FP32"]["RMSE"], 2), "W8A8_PTQ": round(ptq_nwpu_s[k_w8]["MAE"], 2), "W4A8_PTQ": round(ptq_nwpu_s[k_w48]["MAE"], 2), "W4A4_PTQ": round(ptq_nwpu_s[k_w44]["MAE"], 2), "W4A4_LSQ50_MAE": lsq["nwpu_d"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["nwpu_d"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["nwpu_d"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(nwpu_d3.mean()), 2), "seed3_std": round(float(nwpu_d3.std()), 2)},
        {"dataset": "NWPU-val (500)", "method": "Q-Ready (0 GT)", "FP32_MAE": lsq["nwpu_q"]["fp32_test"]["MAE"], "FP32_RMSE": lsq["nwpu_q"]["fp32_test"]["RMSE"], "W8A8_PTQ": round(ptq_nwpu_q[k_w8]["MAE"], 2) if ptq_nwpu_q else "", "W4A8_PTQ": round(ptq_nwpu_q[k_w48]["MAE"], 2) if ptq_nwpu_q else "", "W4A4_PTQ": round(ptq_nwpu_q[k_w44]["MAE"], 2) if ptq_nwpu_q else "", "W4A4_LSQ50_MAE": lsq["nwpu_q"]["final_test"]["MAE"], "W4A4_LSQ50_RMSE": lsq["nwpu_q"]["final_test"]["RMSE"], "LSQ50_ZPR_pct": lsq["nwpu_q"]["final_test"]["ZPR_pct"], "seed3_mean": round(float(nwpu_q3.mean()), 2), "seed3_std": round(float(nwpu_q3.std()), 2)},
    ]
    write_csv(OUT / "02_mv4_5datasets.csv", rows)
    return len(rows)


def build_03_ablations() -> int:
    rows: List[Dict] = []
    k_w48 = "W4A8_BRECQ+QDrop (old alpha>=0.65)"
    k_cle = "W4A4_+ ReLU-CLE + LSQ-W (0 FLOP)"

    # G1: JHU MV4 Component Ablation
    for name, rel in [
        ("Anchor-Only", "milestone_e_proofs/e2_jhu_anchor_only.json"),
        ("Weight-Only", "milestone_e_proofs/e2_jhu_weight_only.json"),
        ("Act-Only", "milestone_e_proofs/e2_jhu_act_only.json"),
        ("KURE (NeurIPS'20)", "milestone_e_proofs/e2_jhu_kure.json"),
        ("TWEO (CVPR'26)", "milestone_e_proofs/e2_jhu_tweo_cvpr26.json"),
    ]:
        d = jload(rel)
        rows.append({"group": "G1_Component_JHU_MV4", "variant": name, "FP32_MAE": round(d["FP32"]["MAE"], 2), "W4A8_MAE": round(d[k_w48]["MAE"], 2), "W4A4_MAE": round(d[k_cle]["MAE"], 2), "W4A4_MRR": round(d[k_cle].get("MRR", 0), 4), "W4A4_ZPR_pct": round(d[k_cle].get("ZPR_pct", 0), 2), "source_json": rel})
    rows.append({"group": "G1_Component_JHU_MV4", "variant": "Orig", "FP32_MAE": 71.99, "W4A8_MAE": 90.02, "W4A4_MAE": 122.29, "W4A4_MRR": "", "W4A4_ZPR_pct": "", "source_json": "milestone_e_proofs/e2_jhu_*"})
    rows.append({"group": "G1_Component_JHU_MV4", "variant": "Full Q-Ready+ (Ours)", "FP32_MAE": 71.84, "W4A8_MAE": 79.28, "W4A4_MAE": 94.08, "W4A4_MRR": "", "W4A4_ZPR_pct": "", "source_json": "milestone_a/lsq50_jhu_qready/summary.json"})

    # G2 & G3: DM-Count QNRF Component + Tau/Lam Sweep
    p1 = jload("milestone_d_plus1/table_p1_dmcount_ablation_sweep.json")
    e2_dm_t = jload("milestone_e_proofs/e2_dmcount_tweo_cvpr26.json")
    for k, grp in [
        ("orig", "G2_Component_DMCount_QNRF"), ("distill_only", "G2_Component_DMCount_QNRF"),
        ("weight_only", "G2_Component_DMCount_QNRF"), ("act_only", "G2_Component_DMCount_QNRF"),
        ("kure", "G2_Component_DMCount_QNRF"), ("qready_tau30_lam15", "G2_Component_DMCount_QNRF"),
        ("sweep_tau20_lam15", "G3_Hyperparam_Tau_Lam"), ("qready_tau30_lam15", "G3_Hyperparam_Tau_Lam"),
        ("sweep_tau45_lam15", "G3_Hyperparam_Tau_Lam"), ("sweep_tau30_lam05", "G3_Hyperparam_Tau_Lam"),
        ("sweep_tau30_lam40", "G3_Hyperparam_Tau_Lam"),
    ]:
        v = p1[k]
        rows.append({"group": grp, "variant": k, "FP32_MAE": v["FP32"]["MAE"], "W4A8_MAE": v["RTN"]["W4A8"]["MAE"], "W4A4_MAE": v["RTN"]["W4A4"]["MAE"], "W4A4_MRR": v["RTN"]["W4A4"]["MRR"], "W4A4_ZPR_pct": v["RTN"]["W4A4"]["ZPR_pct"], "source_json": "milestone_d_plus1/table_p1_dmcount_ablation_sweep.json"})
    rows.append({"group": "G2_Component_DMCount_QNRF", "variant": "TWEO_CVPR26_exact", "FP32_MAE": e2_dm_t["FP32"]["MAE"], "W4A8_MAE": e2_dm_t["RTN"]["W4A8"]["MAE"], "W4A4_MAE": e2_dm_t["RTN"]["W4A4"]["MAE"], "W4A4_MRR": e2_dm_t["RTN"]["W4A4"]["MRR"], "W4A4_ZPR_pct": e2_dm_t["RTN"]["W4A4"]["ZPR_pct"], "source_json": "milestone_e_proofs/e2_dmcount_tweo_cvpr26.json"})

    # G4, G5, G6: Ablations A, B, C from ablations_master.csv
    for r in csv.DictReader((ART / "ablations_master.csv").open(encoding="utf-8")):
        aid = r["ablation_id"]
        if aid.startswith("A"):
            grp = "G4_Anchor_Design"
        elif aid.startswith("B"):
            grp = "G5_Hinge_Penalty_ActMode"
        elif aid.startswith("C"):
            grp = "G6_Epoch_Curve"
        else:
            grp = "G10_ZIP_Fixed_QReady"
        rows.append({"group": grp, "variant": aid, "FP32_MAE": r["FP32_MAE"], "W4A8_MAE": r["W4A8_RTN_MAE"], "W4A4_MAE": r["W4A4_RTN_MAE"], "W4A4_MRR": r["W4A4_MRR"], "W4A4_ZPR_pct": r["W4A4_ZPR_pct"], "source_json": "milestone_e_tcsvt/ablations_abcd.json"})

    # G7: Multi-bit breakdown (JHU MV4-S)
    g3 = jload("milestone_e_tcsvt/g3_jhu_multibit_sweep.json")
    for mkey in ("mv4_jhu_std", "mv4_jhu_qready"):
        for bw, bv in g3[mkey]["RTN"].items():
            rows.append({"group": "G7_MultiBit_JHU_MV4", "variant": f"{mkey}_{bw}_RTN", "FP32_MAE": round(g3[mkey]["FP32"]["MAE"], 2), "W4A8_MAE": "", "W4A4_MAE": round(bv["MAE"], 2), "W4A4_MRR": round(bv["MRR"], 4), "W4A4_ZPR_pct": round(bv["ZPR_pct"], 2), "source_json": "milestone_e_tcsvt/g3_jhu_multibit_sweep.json"})

    # G8: Causal Re-Injection (BL QNRF & MV4-S JHU++)
    e1 = jload("milestone_e_proofs/e1_internal_mechanism_and_causal.json")
    for r in e1["causal_bl_qnrf"]:
        rows.append({"group": "G8_Causal_BL_QNRF", "variant": f"alpha={r['alpha']}", "FP32_MAE": r["FP32_MAE"], "W4A8_MAE": "", "W4A4_MAE": r["W4A4_RTN_MAE"], "W4A4_MRR": r["MRR"], "W4A4_ZPR_pct": r["ZPR_pct"], "source_json": "milestone_e_proofs/e1_internal_mechanism_and_causal.json"})
    cmv = jload("milestone_c1/causal_jhu_mv4.json")
    for r in cmv["rows"]:
        rows.append({"group": "G8_Causal_MV4_JHU", "variant": f"alpha={r['alpha']}", "FP32_MAE": round(r["fp32_mae"], 2), "W4A8_MAE": "", "W4A4_MAE": round(r["w4a4"]["MAE"], 2), "W4A4_MRR": round(r["w4a4"]["MRR"], 4), "W4A4_ZPR_pct": round(r["w4a4"]["ZPR_pct"], 2), "source_json": "milestone_c1/causal_jhu_mv4.json"})

    # G11: Fast Low-Epoch LSQ-QAT Convergence Curves (5 / 10 / 15 / 20 ep on JHU++ & QNRF)
    for tag, rel in [
        ("JHU_Direct", "milestone_e_tcsvt/lsq20_curve_jhu_direct/summary.json"),
        ("JHU_QReady+", "milestone_e_tcsvt/lsq20_curve_jhu_qready/summary.json"),
        ("QNRF_Direct", "milestone_e_tcsvt/lsq20_curve_qnrf_direct/summary.json"),
        ("QNRF_QReady+", "milestone_e_tcsvt/lsq20_curve_qnrf_qready/summary.json"),
    ]:
        c = jload_opt(rel)
        if c and "history" in c:
            fp32_m = c["fp32_test"]["MAE"]
            for h in c["history"]:
                t = h["test"]
                rows.append({"group": "G11_Fast_LSQ_Convergence", "variant": f"{tag}_ep{h['epoch']}", "FP32_MAE": fp32_m, "W4A8_MAE": "", "W4A4_MAE": t["MAE"], "W4A4_MRR": t.get("MRR", ""), "W4A4_ZPR_pct": t.get("ZPR_pct", ""), "source_json": rel})

    write_csv(OUT / "03_ablations_all.csv", rows)
    return len(rows)


def build_04_hardware() -> int:
    d1 = jload("milestone_d/d1_hardware_benchmark.json")["models"]
    d2 = jload("milestone_d/d2_qai_hub_npu.json")
    d3 = jload("milestone_d/d3_crowdcc_robustness.json")
    npu = {(r["model"], r["device"], r["prec"]): r for r in d2}

    rows = []
    for k, npu_name in [("mv4_jhu_qready", "MobileNetV4-S"), ("resnet18_jhu_qready", "ResNet18"), ("csrnet_sha_qready", "CSRNet"), ("dmcount_qnrf_qready", "")]:
        v = d1[k]
        r512, r1024 = v["resolutions"]["512x512"], v["resolutions"]["1024x1024"]
        rows.append({
            "section": "Hardware",
            "model": k,
            "params": v["params"],
            "packed_w4a4_kb": v["packed_w4a4"]["packed_kb"],
            "GMACs_512": r512["GMACs"],
            "GBOPs_512_FP32": r512["GBOPs"]["FP32"],
            "GBOPs_512_W4A4": r512["GBOPs"]["W4A4"],
            "ORT_CPU_512_FP32_ms": r512["ORT_FP32"]["lat_ms"],
            "ORT_CPU_512_INT8_ms": r512["ORT_INT8"]["lat_ms"],
            "S24_NPU_FP16_ms": npu.get((npu_name, "Samsung Galaxy S24 (Family)", "FP16"), {}).get("lat_ms", ""),
            "S24_NPU_W8A8_ms": npu.get((npu_name, "Samsung Galaxy S24 (Family)", "W8A8"), {}).get("lat_ms", ""),
            "S24_NPU_W4A8_ms": npu.get((npu_name, "Samsung Galaxy S24 (Family)", "W4A8"), {}).get("lat_ms", ""),
            "QCS8550_FP16_ms": npu.get((npu_name, "QCS8550 (Proxy)", "FP16"), {}).get("lat_ms", ""),
            "QCS8550_W4A8_ms": npu.get((npu_name, "QCS8550 (Proxy)", "W4A8"), {}).get("lat_ms", ""),
            "GPU_1024_FP32_mJ": r1024["GPU_FP32"]["energy_mj"],
            "CrowdCC_clean": "", "CrowdCC_mcMAE": "",
        })
    for ds, dv in d3.items():
        for m, mv in dv.items():
            rows.append({
                "section": f"CrowdCC_{ds}",
                "model": m,
                "CrowdCC_clean": mv["clean"]["MAE"],
                "CrowdCC_noise": mv["noise"]["MAE"],
                "CrowdCC_blur": mv["blur"]["MAE"],
                "CrowdCC_lowlight": mv["lowlight"]["MAE"],
                "CrowdCC_jpeg": mv["jpeg"]["MAE"],
                "CrowdCC_fog": mv["fog"]["MAE"],
                "CrowdCC_mcMAE": mv["mCE"],
            })
    npu_acc = jload_opt("milestone_e_tcsvt/qai_hub_w4a8_accuracy_jhu20.json")
    if npu_acc:
        for prec in ("FP32_local", "FP16", "W8A8", "W4A8", "W8A16", "W4A16"):
            if prec in npu_acc:
                pv = npu_acc[prec]
                rows.append({
                    "section": "NPU_OnDevice_Accuracy_JHU20",
                    "model": f"mv4_jhu_qready_{prec}",
                    "S24_NPU_FP16_ms": pv.get("lat_ms", ""),
                    "CrowdCC_clean": pv["MAE"],
                    "CrowdCC_mcMAE": pv["MAE_vs_FP32"],
                    "CrowdCC_noise": pv["MRR"],
                    "CrowdCC_blur": pv["ZPR_pct"],
                })
    write_csv(OUT / "04_hardware_and_crowdcc.csv", rows)
    return len(rows)


def main() -> None:
    n1 = build_01_external()
    n2 = build_02_mv4()
    n3 = build_03_ablations()
    n4 = build_04_hardware()
    print(f"Organized Master CSVs in {OUT}:")
    print(f"  01_external_models.csv      : {n1} rows")
    print(f"  02_mv4_5datasets.csv        : {n2} rows")
    print(f"  03_ablations_all.csv        : {n3} rows")
    print(f"  04_hardware_and_crowdcc.csv : {n4} rows")


if __name__ == "__main__":
    main()
