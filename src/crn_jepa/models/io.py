"""Checkpoint loading helpers for Phase-0 models."""

from __future__ import annotations

from pathlib import Path

import torch

from ..features import FEATURE_SCHEMA_VERSION
from .jepa import EMATarget
from .world_model import CRNJEPA


_LEGACY_CONDITIONING = {
    "BC_init": "first_action",
    "C0_bc_continue": "first_action",
    "C1_h1_jepa": "sequence_jepa",
    "C2_h124_jepa": "sequence_jepa",
}


def load_phase0_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str,
    strict_feature_schema: bool = True,
) -> tuple[CRNJEPA, EMATarget | None, dict]:
    payload = torch.load(path, map_location=device)
    checkpoint_feature_version = payload.get("feature_schema_version")
    if strict_feature_schema and checkpoint_feature_version != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint feature schema mismatch: "
            f"checkpoint={checkpoint_feature_version}, "
            f"runtime={FEATURE_SCHEMA_VERSION}"
        )

    hidden_dim = int(payload["hidden_dim"])
    max_horizon = int(payload.get("max_horizon", 8))
    conditioning = payload.get("predictor_conditioning")
    if conditioning is None:
        conditioning = _LEGACY_CONDITIONING.get(payload.get("condition"))
    if conditioning is None:
        raise ValueError(
            "checkpoint lacks a known predictor conditioning contract"
        )
    model = CRNJEPA(
        hidden_dim=hidden_dim,
        max_horizon=max_horizon,
        predictor_conditioning=conditioning,
    ).to(device)
    incompatible = model.load_state_dict(payload["model"], strict=False)
    missing = set(incompatible.missing_keys)
    if incompatible.unexpected_keys or (
        missing and (
            payload.get("condition") not in _LEGACY_CONDITIONING
            or any(not key.startswith("scalar_critic.") for key in missing)
        )
    ):
        raise ValueError(
            "checkpoint model weights are incompatible: "
            f"missing={sorted(missing)}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    target = None
    if "target_encoder" in payload:
        target = EMATarget(model.state_encoder).to(device)
        target.load_state_dict(payload["target_encoder"])

    return model, target, payload
