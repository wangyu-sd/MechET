"""Train-only utilities for the frozen PR12 structured-future teacher."""

from __future__ import annotations

import statistics
from typing import Sequence

import torch
import torch.nn.functional as F

from .structured_future import (
    BRANCH_SLOTS,
    EMAStructuredFutureTarget,
    StructuredFutureTokens,
    StructuredFutureWorld,
    _hungarian_max,
    structured_set_similarity,
)


def structured_teacher_optimizer(
    model: StructuredFutureWorld,
) -> torch.optim.Optimizer:
    """Optimize only target-side chemistry/topology encoders."""
    for module in (
        model.action_projector,
        model.horizon_embedding,
        model.predictor_trunk,
        model.successor_head,
        model.branch_head,
        model.topology_head,
    ):
        module.requires_grad_(False)
    model.branch_slots.requires_grad_(False)
    return torch.optim.AdamW(
        list(model.state_encoder.parameters())
        + list(model.target_encoder.parameters()),
        lr=3e-4,
        weight_decay=1e-4,
    )


def structured_teacher_step(
    model: StructuredFutureWorld,
    ema: EMAStructuredFutureTarget,
    optimizer: torch.optim.Optimizer,
    futures,
    fixed_targets: Sequence[StructuredFutureTokens],
    roots: Sequence[str],
) -> dict[str, torch.Tensor]:
    """One MT0 teacher update: fixed-anchor alignment plus root-local CE."""
    if (
        not futures
        or len(futures) != len(fixed_targets)
        or len(futures) != len(roots)
    ):
        raise ValueError("invalid structured teacher batch")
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
        positive = local.index(index)
        local_losses.append(
            torch.logsumexp(logits, dim=0) - logits[positive]
        )
    local_ce = torch.stack(local_losses).mean()
    total = alignment + 0.1 * local_ce
    if not torch.isfinite(total):
        raise ValueError("nonfinite structured teacher loss")

    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(
        (
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ),
        1.0,
    )
    optimizer.step()
    ema.update(model)
    return {
        "total": total.detach(),
        "alignment": alignment.detach(),
        "root_local_cross_entropy": local_ce.detach(),
    }


def _branch_collapse_count(
    learned: Sequence[StructuredFutureTokens],
    fixed: Sequence[StructuredFutureTokens],
) -> int:
    """Count fixed-distinct real branch pairs collapsed by the teacher."""
    collapsed = 0
    for predicted, anchor in zip(learned, fixed):
        count = int(anchor.branch_active.sum())
        if count < 2:
            continue
        target = F.normalize(anchor.tokens[1:1 + count].float(), dim=1)
        output = F.normalize(predicted.tokens[1:1 + count].float(), dim=1)
        assignment = _hungarian_max(target @ output.T)
        aligned = output[list(assignment)]
        for left in range(count):
            for right in range(left + 1, count):
                if (
                    float(torch.dot(target[left], target[right])) < 0.999999
                    and float(torch.dot(aligned[left], aligned[right])) >= 0.99
                ):
                    collapsed += 1
    return collapsed


def structured_teacher_preflight(
    learned: Sequence[StructuredFutureTokens],
    fixed: Sequence[StructuredFutureTokens],
    catalog_pairs: Sequence[tuple[str, str]],
) -> dict:
    """Compute the exact train-only MT0 teacher eligibility gates."""
    if (
        not learned
        or len(learned) != len(fixed)
        or len(learned) != len(catalog_pairs)
    ):
        raise ValueError("invalid structured teacher preflight inputs")
    for item in (*learned, *fixed):
        item.validate()

    paired = [
        float(structured_set_similarity(predicted, anchor))
        for predicted, anchor in zip(learned, fixed)
    ]
    hits = 0
    exact_collisions = 0
    pair_scores = []
    directional_scores = []
    for left, (root, key) in enumerate(catalog_pairs):
        local = [
            index for index, (candidate_root, _) in enumerate(catalog_pairs)
            if candidate_root == root
        ]
        scores = [
            float(structured_set_similarity(learned[left], fixed[index]))
            for index in local
        ]
        best_position = min(
            range(len(local)),
            key=lambda position: (
                -scores[position], catalog_pairs[local[position]][1],
            ),
        )
        hits += catalog_pairs[local[best_position]][1] == key

        for right in local:
            if right <= left:
                continue
            exact_collisions += int(
                torch.equal(learned[left].branch_active, learned[right].branch_active)
                and torch.equal(learned[left].tokens, learned[right].tokens)
            )
            forward = float(
                structured_set_similarity(learned[left], learned[right])
            )
            reverse = float(
                structured_set_similarity(learned[right], learned[left])
            )
            directional_scores.extend((forward, reverse))
            pair_scores.append(max(forward, reverse))

    if not pair_scores:
        raise ValueError("no same-root structured target pairs")
    ordered = sorted(pair_scores)
    cross_top1 = hits / len(catalog_pairs)
    paired_mean = statistics.mean(paired)
    maximum = max(pair_scores)
    branch_collapses = _branch_collapse_count(learned, fixed)
    return {
        "targets": len(catalog_pairs),
        "mean_paired_set_similarity": paired_mean,
        "cross_retrieval_hits": hits,
        "cross_retrieval_top1": cross_top1,
        "same_root_exact_collision_pairs": exact_collisions,
        "same_root_target_pairs": len(pair_scores),
        "same_root_similarity_mean": statistics.mean(pair_scores),
        "same_root_similarity_median": statistics.median(pair_scores),
        "same_root_similarity_p95": ordered[
            min(len(ordered) - 1, int(0.95 * len(ordered)))
        ],
        "same_root_similarity_max": maximum,
        "directional_similarity_max": max(directional_scores),
        "branch_collapse_pairs": branch_collapses,
        "preflight_passed": (
            exact_collisions == 0
            and branch_collapses == 0
            and maximum < 0.99
            and paired_mean >= 0.90
            and cross_top1 >= 0.95
        ),
    }
