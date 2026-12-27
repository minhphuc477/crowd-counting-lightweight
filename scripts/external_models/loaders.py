#!/usr/bin/env python3
"""Strict=True dispatcher for verified Milestone B external models (BL, DM-Count, CSRNet)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
QUANT_DIR = REPO_ROOT / "scripts" / "quant"
if str(QUANT_DIR) not in sys.path:
    sys.path.insert(0, str(QUANT_DIR))

from verify_official_external_fp32 import (  # noqa: E402
    BayesianVGG19,
    CSRNet,
    DMCountVGG19,
)


def _unwrap(ckpt: object) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("ema_model", "state_dict", "model_state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint type: {type(ckpt)}")
    if any(k.startswith("module.") for k in ckpt.keys()):
        ckpt = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ckpt.items()}
    return ckpt


def build_and_load_strict(arch: str, ckpt_path: str | Path, device: torch.device) -> nn.Module:
    arch = arch.lower()
    if arch in ("bl", "bayesian"):
        model: nn.Module = BayesianVGG19()
    elif arch == "dmcount":
        model = DMCountVGG19()
    elif arch == "csrnet":
        model = CSRNet()
    else:
        raise ValueError(f"Unknown external arch: {arch}")

    raw = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    sd = _unwrap(raw)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()
