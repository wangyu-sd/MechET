"""Soft multi-positive objective for bounded-set future reachability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from .world_objective import _covariance_loss, _variance_loss


@dataclass(frozen=True)
class SetWorldLossTerms:
    total: torch.Tensor
    alignment: torch.Tensor
    soft_contrastive: torch.Tensor
    variance: torch.Tensor
    covariance: torch.Tensor


def jaccard_soft_targets(
    sets: Sequence[Sequence[str]], group_ids: Sequence[str], *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Row-normalized within-root Jaccard targets, including exact duplicates."""
    if not sets or len(sets) != len(group_ids):
        raise ValueError("set/group lengths must match and be nonempty")
    normalized = [frozenset(ids) for ids in sets]
    if any(not ids for ids in normalized):
        raise ValueError("future sets must be nonempty")
    n = len(sets)
    weights = torch.zeros((n, n), dtype=torch.float32, device=device)
    for i in range(n):
        for j in range(n):
            if group_ids[i] != group_ids[j]:
                continue
            intersection = len(normalized[i] & normalized[j])
            union = len(normalized[i] | normalized[j])
            weights[i, j] = intersection / union
    return weights / weights.sum(dim=1, keepdim=True)


def set_world_loss(
    prediction: torch.Tensor,
    target_ema: torch.Tensor,
    sets: Sequence[Sequence[str]],
    group_ids: Sequence[str],
    *,
    alignment_weight: float = 1.0,
    contrastive_weight: float = 1.0,
    variance_weight: float = 1.0,
    covariance_weight: float = 0.04,
    temperature: float = 0.1,
) -> SetWorldLossTerms:
    if (
        prediction.ndim != 2 or prediction.shape != target_ema.shape
        or prediction.shape[0] != len(sets)
        or len(sets) != len(group_ids)
        or temperature <= 0
    ):
        raise ValueError("invalid set world loss inputs")
    target = target_ema.detach()
    weights = jaccard_soft_targets(sets, group_ids, device=prediction.device)
    group_mask = torch.tensor(
        [[left == right for right in group_ids] for left in group_ids],
        dtype=torch.bool, device=prediction.device,
    )
    logits = F.normalize(prediction, dim=-1) @ F.normalize(target, dim=-1).T
    logits = (logits / temperature).masked_fill(~group_mask, -1e9)
    soft_contrastive = -(weights * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
    alignment = 1.0 - F.cosine_similarity(prediction, target, dim=-1).mean()
    variance = _variance_loss(prediction)
    covariance = _covariance_loss(prediction)
    total = (
        alignment_weight * alignment
        + contrastive_weight * soft_contrastive
        + variance_weight * variance
        + covariance_weight * covariance
    )
    return SetWorldLossTerms(
        total=total, alignment=alignment, soft_contrastive=soft_contrastive,
        variance=variance, covariance=covariance,
    )
