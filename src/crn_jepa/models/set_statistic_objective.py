"""Fixed distributional future-set descriptor head and objective for E2c."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .set_reachability_objective import jaccard_soft_targets
from .world_objective import _covariance_loss, _variance_loss


class SetStatisticHead(nn.Module):
    def __init__(
        self, *, input_dim: int = 256, hidden_dim: int = 512,
        output_dim: int = 512,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


@dataclass(frozen=True)
class SetStatisticLossTerms:
    total: torch.Tensor
    bitwise_bce: torch.Tensor
    soft_contrastive: torch.Tensor
    variance: torch.Tensor
    covariance: torch.Tensor


def set_statistic_loss(
    logits: torch.Tensor,
    target_descriptor: torch.Tensor,
    sets: Sequence[Sequence[str]],
    group_ids: Sequence[str],
    *,
    bce_weight: float = 1.0,
    contrastive_weight: float = 1.0,
    variance_weight: float = 1.0,
    covariance_weight: float = 0.04,
    temperature: float = 0.1,
) -> SetStatisticLossTerms:
    if (
        logits.ndim != 2 or logits.shape != target_descriptor.shape
        or logits.shape[0] != len(sets) or len(sets) != len(group_ids)
        or temperature <= 0
    ):
        raise ValueError("invalid E2c loss input shapes")
    target = target_descriptor.detach()
    if (target < 0).any() or (target > 1).any():
        raise ValueError("fixed descriptor must lie in [0,1]")
    weights = jaccard_soft_targets(sets, group_ids, device=logits.device)
    group_mask = torch.tensor(
        [[left == right for right in group_ids] for left in group_ids],
        dtype=torch.bool, device=logits.device,
    )
    prediction = torch.sigmoid(logits)
    similarity = F.normalize(prediction, dim=-1) @ F.normalize(target, dim=-1).T
    similarity = (similarity / temperature).masked_fill(~group_mask, -1e9)
    soft_contrastive = -(weights * F.log_softmax(similarity, dim=-1)).sum(dim=-1).mean()
    bitwise_bce = F.binary_cross_entropy_with_logits(logits, target)
    variance = _variance_loss(logits)
    covariance = _covariance_loss(logits)
    total = (
        bce_weight * bitwise_bce
        + contrastive_weight * soft_contrastive
        + variance_weight * variance
        + covariance_weight * covariance
    )
    return SetStatisticLossTerms(
        total=total, bitwise_bce=bitwise_bce,
        soft_contrastive=soft_contrastive,
        variance=variance, covariance=covariance,
    )
