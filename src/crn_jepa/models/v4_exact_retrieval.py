"""Exact root-local retrieval in the same normalized V4 JEPA geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ExactCatalogLossTerms:
    total: torch.Tensor
    contrastive: torch.Tensor
    prediction_variance: torch.Tensor
    target_variance: torch.Tensor
    prediction_covariance: torch.Tensor
    target_covariance: torch.Tensor


def retrieval_projection(value: torch.Tensor) -> torch.Tensor:
    """The only projection used by training geometry and retrieval."""
    # Normalize half-precision inputs in float32: 1e-12 underflows in fp16.
    working = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    return F.normalize(working, dim=-1)


def _catalog_indices(
    row_roots: Sequence[str], row_actual_keys: Sequence[str],
    row_positive_keys: Sequence[frozenset[str]],
    catalog_roots: Sequence[str], catalog_keys: Sequence[str],
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    if (
        not row_roots or len(row_roots) != len(row_actual_keys)
        or len(row_roots) != len(row_positive_keys)
        or len(catalog_roots) != len(catalog_keys)
    ):
        raise ValueError("invalid catalog label lengths")
    pairs = tuple(zip(catalog_roots, catalog_keys))
    if len(set(pairs)) != len(pairs):
        raise ValueError("duplicate root/catalog target key")
    by_root: dict[str, list[int]] = {}
    for index, root in enumerate(catalog_roots):
        by_root.setdefault(root, []).append(index)
    result = []
    for root, actual, positives in zip(
        row_roots, row_actual_keys, row_positive_keys,
    ):
        local = tuple(by_root.get(root, ()))
        if not local:
            raise ValueError("queried root has no catalog keys")
        if not positives or actual not in positives:
            raise ValueError("actual key must be an admissible positive")
        positive = tuple(
            index for index in local if catalog_keys[index] in positives
        )
        if len(positive) != len(positives):
            raise ValueError("missing positive key in root catalog")
        result.append((local, positive))
    return tuple(result)


def _check_tensors(
    prediction: torch.Tensor, targets: torch.Tensor,
    row_count: int, target_count: int,
) -> None:
    if (
        prediction.ndim != 2 or targets.ndim != 2
        or prediction.shape[0] != row_count
        or targets.shape[0] != target_count
        or prediction.shape[1] != targets.shape[1]
        or not prediction.is_floating_point()
        or not targets.is_floating_point()
        or not torch.isfinite(prediction).all()
        or not torch.isfinite(targets).all()
    ):
        raise ValueError("invalid retrieval tensors")
    if prediction.shape[1] == 0:
        raise ValueError("retrieval vector width must be positive")
    if (
        torch.linalg.vector_norm(prediction.float(), dim=-1).eq(0).any()
        or torch.linalg.vector_norm(targets.float(), dim=-1).eq(0).any()
    ):
        raise ValueError("retrieval vectors must be nonzero")


def _normalized_variance(value: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(value.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(0.04 - std).mean()


def _normalized_covariance(value: torch.Tensor) -> torch.Tensor:
    if value.shape[0] < 2:
        return value.new_zeros(())
    centered = value - value.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / (value.shape[0] - 1)
    off_diagonal = covariance - torch.diag(torch.diagonal(covariance))
    return off_diagonal.square().sum() / value.shape[1]


def exact_catalog_objective(
    prediction: torch.Tensor,
    ema_targets: torch.Tensor,
    online_targets: torch.Tensor,
    row_roots: Sequence[str],
    row_actual_keys: Sequence[str],
    row_positive_keys: Sequence[frozenset[str]],
    catalog_roots: Sequence[str],
    catalog_keys: Sequence[str],
    *, temperature: float = 0.1,
) -> ExactCatalogLossTerms:
    """Maximize mass on exact admissible target keys in each root catalog."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if len(catalog_keys) < 2:
        raise ValueError("training catalog needs at least two distinct keys")
    index_sets = _catalog_indices(
        row_roots, row_actual_keys, row_positive_keys,
        catalog_roots, catalog_keys,
    )
    _check_tensors(prediction, ema_targets, len(row_roots), len(catalog_keys))
    if online_targets.shape != ema_targets.shape:
        raise ValueError("online/EMA target shape mismatch")
    _check_tensors(prediction, online_targets, len(row_roots), len(catalog_keys))

    predicted = retrieval_projection(prediction)
    target_ema = retrieval_projection(ema_targets.detach())
    target_online = retrieval_projection(online_targets)
    scores = predicted @ target_ema.T / temperature
    losses = [
        torch.logsumexp(scores[index, list(local)], dim=0)
        - torch.logsumexp(scores[index, list(positive)], dim=0)
        for index, (local, positive) in enumerate(index_sets)
    ]
    contrastive = torch.stack(losses).mean()
    prediction_variance = _normalized_variance(predicted)
    target_variance = _normalized_variance(target_online)
    prediction_covariance = _normalized_covariance(predicted)
    target_covariance = _normalized_covariance(target_online)
    total = (
        contrastive + prediction_variance + target_variance
        + 0.04 * (prediction_covariance + target_covariance)
    )
    return ExactCatalogLossTerms(
        total, contrastive, prediction_variance, target_variance,
        prediction_covariance, target_covariance,
    )


@torch.no_grad()
def actual_row_top1(
    prediction: torch.Tensor,
    targets: torch.Tensor,
    row_roots: Sequence[str],
    row_actual_keys: Sequence[str],
    row_positive_keys: Sequence[frozenset[str]],
    catalog_roots: Sequence[str],
    catalog_keys: Sequence[str],
) -> dict[str, float | int]:
    """Report actual observed-target Top-1 and separate ambiguity coverage."""
    index_sets = _catalog_indices(
        row_roots, row_actual_keys, row_positive_keys,
        catalog_roots, catalog_keys,
    )
    _check_tensors(prediction, targets, len(row_roots), len(catalog_keys))
    scores = retrieval_projection(prediction) @ retrieval_projection(targets).T
    actual_hits = 0
    covered_hits = 0
    for index, (local, _) in enumerate(index_sets):
        best = min(local, key=lambda target_index: (
            -float(scores[index, target_index].item()), catalog_keys[target_index],
        ))
        selected_key = catalog_keys[best]
        actual_hits += int(selected_key == row_actual_keys[index])
        covered_hits += int(selected_key in row_positive_keys[index])
    return {
        "rows": len(row_roots),
        "actual_row_top1": actual_hits / len(row_roots),
        "ambiguity_aware_top1": covered_hits / len(row_roots),
    }
