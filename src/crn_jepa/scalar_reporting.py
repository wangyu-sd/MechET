"""Reaction-grouped decision metrics for bounded productive first actions."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Mapping, Sequence

from sklearn.metrics import average_precision_score, roc_auc_score


_POSITIVE = {"reference_productive", "alternate_productive_verified"}
_NEGATIVE = "bounded_unproductive"


def eligible_branch_rows(rows: Sequence[Mapping]) -> tuple[Mapping, ...]:
    return tuple(
        row for row in rows
        if row["proposed_by_policy"]
        and row["executor_accepted"]
        and row["label"] in _POSITIVE | {_NEGATIVE}
    )


def _expected_random_hit(total: int, positives: int, k: int) -> float:
    if total == 0 or positives == 0:
        return 0.0
    draw = min(k, total)
    if draw > total - positives:
        return 1.0
    return 1.0 - math.comb(total - positives, draw) / math.comb(total, draw)


def _ece(y: list[int], probabilities: list[float], bins: int = 10) -> float:
    total = len(y)
    if not total:
        return float("nan")
    error = 0.0
    for index in range(bins):
        chosen = [
            j for j, probability in enumerate(probabilities)
            if min(int(probability * bins), bins - 1) == index
        ]
        if not chosen:
            continue
        confidence = sum(probabilities[j] for j in chosen) / len(chosen)
        frequency = sum(y[j] for j in chosen) / len(chosen)
        error += len(chosen) / total * abs(confidence - frequency)
    return error


def summarize_scored_branches(
    rows: Sequence[Mapping],
    *,
    score_key: str,
    probability_key: str | None = None,
) -> dict:
    """Score only policy-proposed, executor-accepted, bounded-labeled actions."""
    eligible = eligible_branch_rows(rows)
    seen = set()
    grouped: dict[str, list[Mapping]] = defaultdict(list)
    for row in eligible:
        key = (row["case_id"], row["first_event_id"])
        if key in seen:
            raise ValueError("duplicate case/action score")
        seen.add(key)
        score = float(row[score_key])
        if not math.isfinite(score):
            raise ValueError("nonfinite branch score")
        grouped[row["case_id"]].append(row)

    y = [int(row["label"] in _POSITIVE) for row in eligible]
    scores = [float(row[score_key]) for row in eligible]
    positive_count = sum(y)
    metrics = {
        "eligible_rows": len(eligible),
        "positive_rows": positive_count,
        "negative_rows": len(eligible) - positive_count,
        "cases": len(grouped),
        "positive_cases": sum(
            any(row["label"] in _POSITIVE for row in group)
            for group in grouped.values()
        ),
        "auroc": (
            float(roc_auc_score(y, scores))
            if 0 < positive_count < len(eligible) else None
        ),
        "auprc": (
            float(average_precision_score(y, scores))
            if positive_count else None
        ),
    }
    if probability_key is not None:
        probabilities = [float(row[probability_key]) for row in eligible]
        if any(not math.isfinite(p) or p < 0 or p > 1 for p in probabilities):
            raise ValueError("calibration probabilities must lie in [0,1]")
        metrics["brier"] = (
            sum((p - target) ** 2 for p, target in zip(probabilities, y))
            / len(y) if y else None
        )
        metrics["ece10"] = _ece(y, probabilities) if y else None
    else:
        metrics["brier"] = None
        metrics["ece10"] = None

    pair_correct = pair_total = 0.0
    ndcg_sum = 0.0
    for k in (1, 3, 8):
        metrics[f"productive_at_{k}"] = 0
        metrics[f"random_expected_productive_at_{k}"] = 0.0
    for group in grouped.values():
        ordered = sorted(
            group, key=lambda row: (-float(row[score_key]), row["first_event_id"]),
        )
        labels = [int(row["label"] in _POSITIVE) for row in ordered]
        positives = [row for row in group if row["label"] in _POSITIVE]
        negatives = [row for row in group if row["label"] == _NEGATIVE]
        for pos in positives:
            for neg in negatives:
                difference = float(pos[score_key]) - float(neg[score_key])
                pair_correct += 1.0 if difference > 0 else 0.5 if difference == 0 else 0.0
                pair_total += 1.0
        ideal = sum(1 / math.log2(i + 2) for i in range(min(8, len(positives))))
        actual = sum(
            label / math.log2(i + 2)
            for i, label in enumerate(labels[:8])
        )
        ndcg_sum += actual / ideal if ideal else 0.0
        for k in (1, 3, 8):
            metrics[f"productive_at_{k}"] += int(any(labels[:k]))
            metrics[f"random_expected_productive_at_{k}"] += _expected_random_hit(
                len(group), len(positives), k,
            )
    metrics["pairwise_accuracy"] = pair_correct / pair_total if pair_total else None
    metrics["pairwise_pairs"] = int(pair_total)
    metrics["ndcg_at_8"] = ndcg_sum / len(grouped) if grouped else None
    return metrics
