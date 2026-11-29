"""Checkpoint format: weights + the exact config / threshold / calibration they were tuned with."""
from __future__ import annotations

from pathlib import Path

import torch

from ..utils import env_info, to_builtin
from .networks import AudioClassifier, build_model


def save_checkpoint(path, model: AudioClassifier, cfg: dict, extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "cfg": to_builtin(cfg),
        "env": to_builtin(env_info()),
        "threshold": None,     # logit threshold chosen on DEV data only
        "calibration": None,   # {"a":..,"b":..}: prob = sigmoid(a*logit+b), fit on DEV data only
    }
    payload.update(to_builtin(extra or {}))
    torch.save(payload, path)


def load_checkpoint(path, device="cpu") -> tuple[AudioClassifier, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["cfg"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def update_checkpoint(path, **fields) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    ckpt.update(to_builtin(fields))
    torch.save(ckpt, path)
