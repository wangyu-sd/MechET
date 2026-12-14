"""No-fit schedule audit and synthetic-only optimizer preflight for PR12."""

from __future__ import annotations

from collections import Counter
import math
from typing import Callable, Sequence, TypeVar

import torch

from ..models.directional_grounded_event_policy import (
    DirectionalGroundedElectronFlowPolicy,
)
from .multisource_grounded import SourceNeutralGroundedExample
from .pr12_prepared_grounded import prepared_event_loss


_FIT_ARMS = ("flower_only", "mixed_pretrained")
_ALL_ARMS = frozenset((*_FIT_ARMS, "mixed_scratch"))
_EXPECTED_COUNTS = {
    "flower_only": {"flower": 1024},
    "mixed_pretrained": {"flower": 512, "pmech_manual": 512},
    "mixed_scratch": {"flower": 512, "pmech_manual": 512},
}
_Item = TypeVar("_Item")


def build_fit_schedule(arms: dict[str, Sequence], contract: dict) -> dict:
    """Count the two future fits; scratch has no pretraining updates."""
    if set(arms) != _ALL_ARMS:
        raise ValueError("frozen fit arm set mismatch")
    epochs = contract["epochs"]
    examples_per_epoch = contract["examples_per_epoch"]
    accumulation = contract["gradient_accumulation_examples"]
    expected_steps = contract["expected_optimizer_steps_per_fit"]
    if any(type(value) is not int or value < 1 for value in (
        epochs, examples_per_epoch, accumulation, expected_steps,
    )):
        raise ValueError("invalid frozen optimization budget")
    if (epochs, examples_per_epoch, accumulation, expected_steps) != (
        5, 1024, 8, 640,
    ):
        raise ValueError("frozen optimization schedule mismatch")
    identifiers = {}
    for name, rows in arms.items():
        if len(rows) != examples_per_epoch:
            raise ValueError(f"{name} denominator differs from 1024")
        if dict(Counter(row.source_family for row in rows)) != _EXPECTED_COUNTS[name]:
            raise ValueError(f"{name} source exposure mismatch")
        identifiers[name] = tuple((row.source_family, row.example_id) for row in rows)
        if len(set(identifiers[name])) != len(rows):
            raise ValueError(f"{name} repeats a prepared example")
    if identifiers["mixed_pretrained"] != identifiers["mixed_scratch"]:
        raise ValueError("mixed scratch/pretrained order mismatch")
    epoch_steps = {}
    for name in _FIT_ARMS:
        steps = []
        for _epoch in range(epochs):
            count = 0
            for position, _row in enumerate(arms[name], 1):
                if position % accumulation == 0 or position == examples_per_epoch:
                    count += 1
            steps.append(count)
        epoch_steps[name] = steps
    per_epoch = math.ceil(examples_per_epoch / accumulation)
    if any(step != per_epoch for steps in epoch_steps.values() for step in steps):
        raise ValueError("optimizer-window accounting mismatch")
    total = per_epoch * epochs
    if any(sum(steps) != expected_steps for steps in epoch_steps.values()):
        raise ValueError("frozen optimizer-step budget mismatch")
    return {
        "epochs": epochs,
        "examples_per_epoch": examples_per_epoch,
        "accumulation_examples": accumulation,
        "fit_arms": {
            name: {"steps_per_epoch": per_epoch, "total_steps": total}
            for name in _FIT_ARMS
        },
        "epoch_steps": epoch_steps,
        "scratch_pretraining_steps": 0,
        "total_pretraining_steps": 2 * total,
    }


def run_preflight_epoch(
    model: torch.nn.Module,
    examples: Sequence[_Item],
    loss_fn: Callable[[torch.nn.Module, _Item, int], torch.Tensor],
    *,
    accumulation: int,
    lr: float,
    weight_decay: float,
    clip_norm: float,
) -> dict:
    """Exercise AdamW on caller-owned synthetic data with exact windows."""
    if (not examples or accumulation < 1 or lr <= 0 or weight_decay < 0
            or clip_norm <= 0):
        raise ValueError("invalid synthetic preflight budget")
    initial = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay,
    )
    optimizer.zero_grad(set_to_none=True)
    model.train()
    losses = []
    window_sizes = []
    maximum_grad_norm = 0.0
    for position, example in enumerate(examples):
        window_start = (position // accumulation) * accumulation
        window_size = min(accumulation, len(examples) - window_start)
        loss = loss_fn(model, example, position)
        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise ValueError("synthetic preflight loss is not finite scalar")
        (loss / window_size).backward()
        losses.append(float(loss.detach()))
        if position + 1 == window_start + window_size:
            gradients = [parameter.grad for parameter in model.parameters()
                         if parameter.grad is not None]
            if not gradients or any(not bool(torch.isfinite(gradient).all())
                                    for gradient in gradients):
                raise ValueError("synthetic preflight gradient is not finite")
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), clip_norm, error_if_nonfinite=True,
            )
            maximum_grad_norm = max(maximum_grad_norm, float(norm))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            window_sizes.append(window_size)
    delta_squared = sum(
        float((parameter.detach() - before).square().sum())
        for parameter, before in zip(model.parameters(), initial, strict=True)
    )
    if not math.isfinite(delta_squared) or delta_squared == 0:
        raise ValueError("synthetic preflight did not change finite parameters")
    return {
        "examples": len(examples),
        "optimizer_steps": len(window_sizes),
        "window_sizes": window_sizes,
        "mean_loss": sum(losses) / len(losses),
        "finite_loss": True,
        "max_gradient_norm": maximum_grad_norm,
        "parameter_delta_norm": delta_squared ** 0.5,
    }


def train_synthetic_epoch(
    model: DirectionalGroundedElectronFlowPolicy,
    examples: Sequence[SourceNeutralGroundedExample],
    *,
    seed: int,
    accumulation: int,
    lr: float,
    weight_decay: float,
    clip_norm: float,
) -> dict:
    """Run the real grounded objective only on generated preflight examples."""
    if not isinstance(model, DirectionalGroundedElectronFlowPolicy):
        raise TypeError("synthetic preflight requires a direction-aware policy")
    if not examples or any(not row.example_id.startswith("synthetic-preflight-")
                           or row.source_family != "synthetic" for row in examples):
        raise ValueError("synthetic preflight forbids selected private examples")
    torch.manual_seed(seed)
    def loss_fn(network, row, index):
        return prepared_event_loss(
            network, row, seed=seed, epoch=0, example_index=index,
        )[0]
    return run_preflight_epoch(
        model, examples, loss_fn, accumulation=accumulation, lr=lr,
        weight_decay=weight_decay, clip_norm=clip_norm,
    )
