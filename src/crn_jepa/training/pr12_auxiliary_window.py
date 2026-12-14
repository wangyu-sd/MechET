"""Frozen PR12 P1k 8-core plus 4-auxiliary first-step optimizer window."""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch

from ..models.directional_grounded_event_policy import DirectionalGroundedElectronFlowPolicy
from .multisource_grounded import SourceNeutralGroundedExample
from .pr12_prepared_grounded import prepared_event_loss


def auxiliary_window_step(
    model: DirectionalGroundedElectronFlowPolicy,
    optimizer: torch.optim.Optimizer,
    core: Sequence[SourceNeutralGroundedExample],
    auxiliary: Sequence[SourceNeutralGroundedExample],
    *,
    seed: int,
    epoch: int,
    window: int,
) -> dict[str, float | int]:
    """Apply equal 1/8 per-example loss weights; core always precedes auxiliary."""
    if len(core) != 8 or len(auxiliary) != 4:
        raise ValueError("P1k requires 8 core and 4 auxiliary examples")
    if not isinstance(model, DirectionalGroundedElectronFlowPolicy) or model.max_event_moves != 6:
        raise ValueError("P1k directional model or move capacity mismatch")
    if seed != 17 or not 0 <= epoch < 5 or not 0 <= window < 128:
        raise ValueError("P1k seed, epoch, or window index mismatch")
    if any(not isinstance(row, SourceNeutralGroundedExample) for row in (*core, *auxiliary)):
        raise TypeError("P1k requires source-neutral prepared examples")
    if any(row.source_family != "flower" or row.direction != "retrosynthetic_inverse" for row in core):
        raise ValueError("P1k common Flower core source or direction mismatch")
    aux_family = auxiliary[0].source_family
    expected_direction = {
        "flower": "retrosynthetic_inverse",
        "pmech_manual": "chemical_forward",
    }.get(aux_family)
    if expected_direction is None or any(
        row.source_family != aux_family or row.direction != expected_direction for row in auxiliary
    ):
        raise ValueError("P1k auxiliary source or direction mismatch")
    keys = [(row.source_family, row.example_id) for row in (*core, *auxiliary)]
    if len(set(keys)) != 12:
        raise ValueError("P1k duplicate prepared example in optimizer window")
    if not isinstance(optimizer, torch.optim.AdamW) or len(optimizer.param_groups) != 1:
        raise ValueError("P1k requires one AdamW parameter group")
    group = optimizer.param_groups[0]
    if (not math.isclose(float(group["lr"]), 3e-4, rel_tol=0, abs_tol=1e-12)
            or not math.isclose(float(group["weight_decay"]), 1e-4, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("P1k optimizer hyperparameter mismatch")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    sums = {"core": 0.0, "auxiliary": 0.0}
    for index, row in enumerate(core):
        loss = prepared_event_loss(
            model, row, seed=seed, epoch=epoch, example_index=window * 8 + index,
        )[0]
        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise ValueError("P1k core loss is not finite scalar")
        sums["core"] += float(loss.detach())
        (loss / 8).backward()
    for index, row in enumerate(auxiliary):
        loss = prepared_event_loss(
            model, row, seed=seed, epoch=epoch,
            example_index=1024 + window * 4 + index,
        )[0]
        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise ValueError("P1k auxiliary loss is not finite scalar")
        sums["auxiliary"] += float(loss.detach())
        (loss / 8).backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not gradients or any(not bool(torch.isfinite(grad).all()) for grad in gradients):
        raise ValueError("P1k nonfinite or missing gradient")
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    core_mean = sums["core"] / 8
    auxiliary_mean = sums["auxiliary"] / 4
    return {
        "core_mean_loss": core_mean,
        "auxiliary_mean_loss": auxiliary_mean,
        "weighted_total_loss": core_mean + 0.5 * auxiliary_mean,
        "preclip_gradient_norm": float(norm),
        "optimizer_updates": 1,
    }
