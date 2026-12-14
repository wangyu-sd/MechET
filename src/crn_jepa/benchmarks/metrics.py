"""Dependency-light benchmark metrics for Phase-0."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from .records import RankingCase, ReachabilityExample, RetrievalExample


def recall_at_k(examples: Iterable[RetrievalExample], k: int) -> float:
    if k < 1:
        raise ValueError("k must be >= 1")
    rows = list(examples)
    if not rows:
        return float("nan")
    hits = sum(
        ex.positive_id in ex.ranked_candidate_ids[:k]
        for ex in rows
    )
    return hits / len(rows)


def mean_reciprocal_rank(examples: Iterable[RetrievalExample]) -> float:
    rows = list(examples)
    if not rows:
        return float("nan")
    total = 0.0
    for ex in rows:
        try:
            rank = ex.ranked_candidate_ids.index(ex.positive_id) + 1
        except ValueError:
            continue
        total += 1.0 / rank
    return total / len(rows)


def pairwise_ranking_accuracy(cases: Iterable[RankingCase]) -> float:
    correct = 0.0
    total = 0
    for case in cases:
        n = len(case.item_ids)
        for i in range(n):
            for j in range(i + 1, n):
                if case.relevance[i] == case.relevance[j]:
                    continue
                expected = case.relevance[i] > case.relevance[j]
                if case.predicted_scores[i] == case.predicted_scores[j]:
                    correct += 0.5
                else:
                    predicted = case.predicted_scores[i] > case.predicted_scores[j]
                    correct += float(expected == predicted)
                total += 1
    return correct / total if total else float("nan")


def _dcg(relevance: Sequence[float]) -> float:
    return sum(
        (2.0 ** rel - 1.0) / math.log2(index + 2.0)
        for index, rel in enumerate(relevance)
    )


def ndcg(case: RankingCase, k: int | None = None) -> float:
    if k is not None and k < 1:
        raise ValueError("k must be >= 1")
    order = sorted(
        range(len(case.item_ids)),
        key=lambda i: case.predicted_scores[i],
        reverse=True,
    )
    ideal = sorted(case.relevance, reverse=True)
    if k is not None:
        order = order[:k]
        ideal = ideal[:k]
    ranked_rel = [case.relevance[i] for i in order]
    denominator = _dcg(ideal)
    if denominator == 0.0:
        return 1.0
    return _dcg(ranked_rel) / denominator


def _clamp_probability(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def brier_score(examples: Iterable[ReachabilityExample]) -> float:
    rows = list(examples)
    if not rows:
        return float("nan")
    return sum(
        (_clamp_probability(ex.probability) - float(ex.label)) ** 2
        for ex in rows
    ) / len(rows)


def expected_calibration_error(
    examples: Iterable[ReachabilityExample],
    *,
    bins: int = 10,
) -> float:
    if bins < 1:
        raise ValueError("bins must be >= 1")
    rows = list(examples)
    if not rows:
        return float("nan")
    grouped: list[list[tuple[ReachabilityExample, float]]] = [
        [] for _ in range(bins)
    ]
    for ex in rows:
        probability = _clamp_probability(ex.probability)
        index = min(bins - 1, int(probability * bins))
        grouped[index].append((ex, probability))
    error = 0.0
    for group in grouped:
        if not group:
            continue
        confidence = sum(prob for _, prob in group) / len(group)
        accuracy = sum(float(ex.label) for ex, _ in group) / len(group)
        error += (len(group) / len(rows)) * abs(confidence - accuracy)
    return error


def _auc_roc(rows: Sequence[ReachabilityExample]) -> float:
    """Rank-based AUROC in O(N log N), including average ranks for ties."""
    positives = sum(bool(x.label) for x in rows)
    negatives = len(rows) - positives
    if positives == 0 or negatives == 0:
        return float("nan")

    ranked = sorted(
        ((_clamp_probability(x.probability), bool(x.label)) for x in rows),
        key=lambda item: item[0],
    )
    rank_sum_positive = 0.0
    index = 0
    while index < len(ranked):
        stop = index + 1
        while stop < len(ranked) and ranked[stop][0] == ranked[index][0]:
            stop += 1
        average_rank = ((index + 1) + stop) / 2.0
        positive_in_tie = sum(label for _, label in ranked[index:stop])
        rank_sum_positive += positive_in_tie * average_rank
        index = stop

    u = rank_sum_positive - positives * (positives + 1) / 2.0
    return u / (positives * negatives)


def _average_precision(rows: Sequence[ReachabilityExample]) -> float:
    positives = sum(bool(x.label) for x in rows)
    if positives == 0:
        return float("nan")
    ranked = sorted(
        rows,
        key=lambda x: _clamp_probability(x.probability),
        reverse=True,
    )
    hits = 0
    precision_sum = 0.0
    for rank, item in enumerate(ranked, start=1):
        if item.label:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / positives


def binary_classification_metrics(
    examples: Iterable[ReachabilityExample],
) -> dict[str, float]:
    rows = list(examples)
    return {
        "auroc": _auc_roc(rows),
        "auprc": _average_precision(rows),
        "brier": brier_score(rows),
        "ece": expected_calibration_error(rows),
    }
