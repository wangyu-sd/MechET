"""Frozen first-step development metrics for PR12 R1-P1."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import math
import random
from typing import Sequence

from ..grounded_actions import (
    GroundedMove, canonicalize_lp_atom_move, unordered_event_key,
)
from ..models.grounded_event_policy import DecodedEvent


_EXECUTOR_STATUSES = frozenset({
    "accepted", "rejected", "missing", "unsupported",
})
_BOOTSTRAP_METRICS = (
    "event_at_5", "executor_top1_acceptance_all_records",
)


@dataclass(frozen=True)
class RowScore:
    event_at_1: bool
    event_at_5: bool
    event_at_10: bool
    executor_status: str
    supported: bool


@dataclass(frozen=True)
class CaseOutcome:
    record_id: str
    group_key: str
    score: RowScore


def score_first_step(
    gold_moves: Sequence[GroundedMove],
    predictions: Sequence[DecodedEvent],
    executor_status: str,
    *,
    supported: bool,
) -> RowScore:
    """Score one complete event slate with a separately observed Top-1 result."""
    if not gold_moves:
        raise ValueError("first-step gold event is empty")
    if (executor_status not in _EXECUTOR_STATUSES
            or (executor_status == "unsupported") == bool(supported)
            or (executor_status == "missing" and bool(predictions))
            or (executor_status in {"accepted", "rejected"} and not predictions)):
        raise ValueError("executor status and prediction slate disagree")
    gold_key = unordered_event_key(tuple(
        canonicalize_lp_atom_move(move) for move in gold_moves
    ))
    hits = tuple(
        unordered_event_key(tuple(
            canonicalize_lp_atom_move(move) for move in item.moves
        )) == gold_key
        for item in predictions[:10]
    )
    return RowScore(
        event_at_1=any(hits[:1]),
        event_at_5=any(hits[:5]),
        event_at_10=any(hits[:10]),
        executor_status=executor_status,
        supported=bool(supported),
    )


def aggregate_first_steps(rows: Sequence[CaseOutcome]) -> dict:
    """Keep every frozen record in the event and acceptance denominator."""
    rows = tuple(rows)
    if not rows or len({item.record_id for item in rows}) != len(rows):
        raise ValueError("first-step rows are empty or duplicate record IDs")
    supported = sum(item.score.supported for item in rows)
    accepted = sum(item.score.executor_status == "accepted" for item in rows)
    status = Counter(item.score.executor_status for item in rows)
    return {
        "rows": len(rows),
        "unique_reaction_groups": len({item.group_key for item in rows}),
        "event_at_1": sum(item.score.event_at_1 for item in rows) / len(rows),
        "event_at_5": sum(item.score.event_at_5 for item in rows) / len(rows),
        "event_at_10": sum(item.score.event_at_10 for item in rows) / len(rows),
        "executor_top1_acceptance_all_records": accepted / len(rows),
        "executor_top1_acceptance_supported_records": (
            accepted / supported if supported else None
        ),
        "executor_supported_rows": supported,
        "executor_status_counts": dict(sorted(status.items())),
    }


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    left = int(math.floor(position))
    right = int(math.ceil(position))
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def paired_group_bootstrap(
    flower: Sequence[CaseOutcome], mixed: Sequence[CaseOutcome], *,
    draws: int = 1000, seed: int = 29,
) -> dict:
    """Resample paired structural groups, retaining all rows in each draw."""
    if draws < 1:
        raise ValueError("bootstrap draws must be positive")
    flower_by_id = {item.record_id: item for item in flower}
    mixed_by_id = {item.record_id: item for item in mixed}
    if (not flower_by_id or len(flower_by_id) != len(flower)
            or len(mixed_by_id) != len(mixed)
            or set(flower_by_id) != set(mixed_by_id)):
        raise ValueError("paired record IDs mismatch")
    groups: dict[str, list[tuple[RowScore, RowScore]]] = {}
    for record_id in sorted(flower_by_id):
        left = flower_by_id[record_id]
        right = mixed_by_id[record_id]
        if not left.group_key or left.group_key != right.group_key:
            raise ValueError("paired reaction group mismatch")
        groups.setdefault(left.group_key, []).append((left.score, right.score))
    names = sorted(groups)
    rng = random.Random(seed)
    result = {
        "rows": len(flower_by_id),
        "groups": len(names),
        "draws": draws,
        "seed": seed,
        "lower_bound": -0.02,
    }
    def value(score: RowScore, metric: str) -> float:
        if metric == "event_at_5":
            return float(score.event_at_5)
        return float(score.executor_status == "accepted")
    for metric in _BOOTSTRAP_METRICS:
        grouped = {
            name: (
                len(rows), sum(value(right, metric) - value(left, metric)
                               for left, right in rows),
            )
            for name, rows in groups.items()
        }
        point = sum(item[1] for item in grouped.values()) / len(flower_by_id)
        # Reinitialize per metric so paired draws use the same sampled groups.
        rng.seed(seed)
        samples = []
        for _ in range(draws):
            sampled = [grouped[names[rng.randrange(len(names))]]
                       for _ in names]
            samples.append(
                sum(item[1] for item in sampled)
                / sum(item[0] for item in sampled)
            )
        lower = _quantile(samples, 0.025)
        result[metric] = {
            "point_difference": point,
            "lower_95": lower,
            "upper_95": _quantile(samples, 0.975),
            "nondegradation_pass": lower >= -0.02,
        }
    result["smoke_nondegradation_pass"] = all(
        result[metric]["nondegradation_pass"] for metric in _BOOTSTRAP_METRICS
    )
    return result
