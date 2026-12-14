"""Fixed h1 local-change plus h4 set-statistic objective for Phase-4 E3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .set_statistic_objective import SetStatisticHead, set_statistic_loss


class MultiScaleHeads(nn.Module):
    def __init__(
        self, *, input_dim: int = 256, hidden_dim: int = 512,
        output_dim: int = 512,
    ) -> None:
        super().__init__()
        self.local_head = SetStatisticHead(
            input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim,
        )
        self.global_head = SetStatisticHead(
            input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim,
        )

    def forward(
        self, local_latent: torch.Tensor, global_latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.local_head(local_latent), self.global_head(global_latent)


@dataclass(frozen=True)
class MultiScaleLossTerms:
    total: torch.Tensor
    global_loss: torch.Tensor
    global_bce: torch.Tensor
    global_contrastive: torch.Tensor
    global_variance: torch.Tensor
    global_covariance: torch.Tensor
    local_bce: torch.Tensor
    local_contrastive: torch.Tensor


def local_positive_weights(
    local_targets: torch.Tensor, group_ids: Sequence[str],
) -> torch.Tensor:
    """Uniform exact-target positives within a root; zero rows are inactive."""
    if (
        local_targets.ndim != 2
        or local_targets.shape[0] != len(group_ids)
        or not len(group_ids)
    ):
        raise ValueError("invalid local target/group shape")
    target = local_targets.detach()
    if ((target != 0) & (target != 1)).any():
        raise ValueError("local target must be binary")
    active = target.sum(dim=-1) > 0
    same_target = (target[:, None, :] == target[None, :, :]).all(dim=-1)
    same_root = torch.tensor(
        [[left == right for right in group_ids] for left in group_ids],
        dtype=torch.bool, device=target.device,
    )
    positive = same_target & same_root & active[:, None] & active[None, :]
    weights = positive.to(target.dtype)
    return weights / weights.sum(dim=1, keepdim=True).clamp_min(1)


def multiscale_loss(
    local_logits: torch.Tensor,
    global_logits: torch.Tensor,
    local_targets: torch.Tensor,
    global_targets: torch.Tensor,
    future_sets: Sequence[Sequence[str]],
    group_ids: Sequence[str],
    *,
    local_positive_bit_weight: float = 4.0,
    temperature: float = 0.1,
) -> MultiScaleLossTerms:
    if (
        local_logits.ndim != 2
        or local_logits.shape != local_targets.shape
        or global_logits.shape != global_targets.shape
        or global_logits.shape[0] != local_logits.shape[0]
        or len(future_sets) != local_logits.shape[0]
        or len(group_ids) != local_logits.shape[0]
        or local_positive_bit_weight <= 0 or temperature <= 0
    ):
        raise ValueError("invalid multiscale loss shape or weights")
    local = local_targets.detach()
    if ((local != 0) & (local != 1)).any():
        raise ValueError("local target must be binary")
    weights = local_positive_weights(local, group_ids)
    active = weights.sum(dim=1) > 0
    local_bce = F.binary_cross_entropy_with_logits(
        local_logits, local,
        pos_weight=local_logits.new_tensor(local_positive_bit_weight),
    )
    if active.any():
        same_root = torch.tensor(
            [[left == right for right in group_ids] for left in group_ids],
            dtype=torch.bool, device=local_logits.device,
        )
        candidate = same_root & (local.sum(dim=-1) > 0)[None, :]
        logits = (
            F.normalize(torch.sigmoid(local_logits), dim=-1)
            @ F.normalize(local, dim=-1).T / temperature
        ).masked_fill(~candidate, -1e9)
        local_contrastive = -(
            weights[active] * F.log_softmax(logits[active], dim=-1)
        ).sum(dim=-1).mean()
    else:
        local_contrastive = local_logits.new_zeros(())
    global_terms = set_statistic_loss(
        global_logits, global_targets, future_sets, group_ids,
        bce_weight=1.0, contrastive_weight=1.0,
        variance_weight=1.0, covariance_weight=0.04,
        temperature=temperature,
    )
    return MultiScaleLossTerms(
        total=global_terms.total + local_bce + local_contrastive,
        global_loss=global_terms.total,
        global_bce=global_terms.bitwise_bce,
        global_contrastive=global_terms.soft_contrastive,
        global_variance=global_terms.variance,
        global_covariance=global_terms.covariance,
        local_bce=local_bce,
        local_contrastive=local_contrastive,
    )
