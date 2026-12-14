"""Non-collapsed first-action future-representation objective."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class WorldLossTerms:
    total: torch.Tensor
    alignment: torch.Tensor
    contrastive: torch.Tensor
    variance: torch.Tensor
    covariance: torch.Tensor


def _variance_loss(value: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    std = torch.sqrt(value.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(gamma - std).mean()


def _covariance_loss(value: torch.Tensor) -> torch.Tensor:
    if value.shape[0] <= 1:
        return value.new_zeros(())
    centered = value - value.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / (value.shape[0] - 1)
    diagonal = torch.diagonal(covariance)
    off_diagonal = covariance - torch.diag(diagonal)
    return off_diagonal.square().sum() / value.shape[1]


def _contrastive_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    prediction = F.normalize(prediction, dim=-1)
    target = F.normalize(target.detach(), dim=-1)
    logits = prediction @ target.T / temperature
    labels = torch.arange(prediction.shape[0], device=prediction.device)
    return F.cross_entropy(logits, labels)


def noncollapsed_world_loss(
    prediction: torch.Tensor,
    target_ema: torch.Tensor,
    online_future: torch.Tensor,
    *,
    alignment_weight: float = 1.0,
    contrastive_weight: float = 1.0,
    variance_weight: float = 1.0,
    covariance_weight: float = 0.04,
    temperature: float = 0.1,
) -> WorldLossTerms:
    if not (
        prediction.shape == target_ema.shape == online_future.shape
    ):
        raise ValueError("world loss tensors must share shape")
    target_ema = target_ema.detach()
    alignment = 1.0 - F.cosine_similarity(
        prediction,
        target_ema,
        dim=-1,
    ).mean()
    contrastive = _contrastive_loss(
        prediction,
        target_ema,
        temperature,
    )
    variance = _variance_loss(prediction) + _variance_loss(online_future)
    covariance = _covariance_loss(prediction) + _covariance_loss(online_future)
    total = (
        alignment_weight * alignment
        + contrastive_weight * contrastive
        + variance_weight * variance
        + covariance_weight * covariance
    )
    return WorldLossTerms(
        total=total,
        alignment=alignment,
        contrastive=contrastive,
        variance=variance,
        covariance=covariance,
    )


@torch.no_grad()
def mean_pairwise_cosine(value: torch.Tensor) -> float:
    if value.shape[0] < 2:
        return float("nan")
    normalized = F.normalize(value, dim=-1)
    similarity = normalized @ normalized.T
    mask = ~torch.eye(
        value.shape[0],
        dtype=torch.bool,
        device=value.device,
    )
    return float(similarity[mask].mean().cpu())
