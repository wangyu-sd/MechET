"""Predeclared MT2 active-branch objective; MT0 scorer remains unchanged."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from .structured_future import (
    EMAStructuredFutureTarget,
    StructuredFutureTokens,
    StructuredFutureWorld,
    _hungarian_max,
    structured_set_similarity,
)


def branch_specific_terms(
    learned: StructuredFutureTokens,
    fixed: StructuredFutureTokens,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Active-branch alignment and positive pairwise cosine excess."""
    learned.validate(learned.tokens.shape[-1])
    fixed.validate(fixed.tokens.shape[-1])
    if learned.tokens.shape != fixed.tokens.shape or not torch.equal(
        learned.branch_active, fixed.branch_active
    ):
        raise ValueError("MT2 active branch masks or widths differ")
    count = int(fixed.branch_active.sum())
    if count == 0:
        zero = learned.tokens.sum() * 0
        return zero, zero

    target = F.normalize(fixed.tokens[1:16][fixed.branch_active], dim=-1)
    output = F.normalize(learned.tokens[1:16][learned.branch_active], dim=-1)
    cosine = target @ output.T
    assignment = _hungarian_max(cosine)
    columns = torch.tensor(assignment, device=cosine.device)
    aligned = output[columns]
    alignment = 1.0 - (target * aligned).sum(dim=-1).mean()
    if count < 2:
        return alignment, alignment * 0
    triangle = torch.triu_indices(count, count, offset=1, device=cosine.device)
    target_pairs = target @ target.T
    learned_pairs = aligned @ aligned.T
    excess = F.relu(
        learned_pairs[triangle[0], triangle[1]]
        - target_pairs[triangle[0], triangle[1]]
    ).mean()
    return alignment, excess


def branch_augmented_teacher_step(
    model: StructuredFutureWorld,
    ema: EMAStructuredFutureTarget,
    optimizer: torch.optim.Optimizer,
    futures,
    fixed_targets: Sequence[StructuredFutureTokens],
    roots: Sequence[str],
) -> dict[str, torch.Tensor]:
    """MT1 base objective plus fixed MT2 branch terms."""
    if not futures or len(futures) != len(fixed_targets) or len(futures) != len(roots):
        raise ValueError("invalid MT2 teacher batch")
    learned = model.encode_targets(futures)
    alignment = torch.stack([
        1.0 - structured_set_similarity(predicted, anchor)
        for predicted, anchor in zip(learned, fixed_targets)
    ]).mean()
    local_losses = []
    for index, root in enumerate(roots):
        local = [
            slot for slot, candidate_root in enumerate(roots)
            if candidate_root == root
        ]
        logits = torch.stack([
            structured_set_similarity(learned[index], fixed_targets[slot])
            for slot in local
        ]) / 0.1
        local_losses.append(torch.logsumexp(logits, dim=0) - logits[local.index(index)])
    local_ce = torch.stack(local_losses).mean()
    branch_terms = [
        branch_specific_terms(predicted, anchor)
        for predicted, anchor in zip(learned, fixed_targets)
    ]
    branch_alignment = torch.stack([pair[0] for pair in branch_terms]).mean()
    pairwise_excess = torch.stack([pair[1] for pair in branch_terms]).mean()
    total = alignment + 0.1 * local_ce + 0.5 * branch_alignment + 0.1 * pairwise_excess
    if not torch.isfinite(total):
        raise ValueError("nonfinite MT2 teacher loss")

    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(
        (parameter for group in optimizer.param_groups for parameter in group["params"]),
        1.0,
    )
    optimizer.step()
    ema.update(model)
    return {
        "total": total.detach(),
        "alignment": alignment.detach(),
        "root_local_cross_entropy": local_ce.detach(),
        "branch_alignment": branch_alignment.detach(),
        "pairwise_excess": pairwise_excess.detach(),
    }
