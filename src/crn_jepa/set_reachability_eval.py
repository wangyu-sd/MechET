"""Matched same-root retrieval and paired uncertainty for Phase 4 E2b."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import random

import numpy as np

from .model_inputs import EventView


def shuffle_within_root(
    rows: Sequence[Mapping], *, seed: int,
) -> tuple[dict[str, dict], dict[str, int]]:
    """Permute full EventViews only among branches of the same frozen root."""
    grouped: dict[str, list[Mapping]] = defaultdict(list)
    for row in rows:
        grouped[row["audit"]["root_key"]].append(row)
    rng = random.Random(seed)
    output = {}
    action_changed = 0
    set_changed = 0
    no_substitute = 0
    for root in sorted(grouped):
        ordered = list(grouped[root])
        rng.shuffle(ordered)
        ordered.sort(key=lambda row: EventView.from_dict(
            row["predictor_input"]["event_view"]
        ).semantic_key())
        signatures = [EventView.from_dict(
            row["predictor_input"]["event_view"]
        ).semantic_key() for row in ordered]
        if len(set(signatures)) == 1:
            no_substitute += len(ordered)
        shift = max(Counter(signatures).values()) % len(ordered)
        for index, row in enumerate(ordered):
            donor = ordered[(index + shift) % len(ordered)]
            qid = row["query_id"]
            if qid in output:
                raise ValueError("duplicate E2b query ID")
            output[qid] = donor["predictor_input"]["event_view"]
            action_changed += signatures[index] != signatures[(index + shift) % len(ordered)]
            set_changed += row["future_set_key"] != donor["future_set_key"]
    return output, {
        "total": len(rows),
        "semantic_action_changed": int(action_changed),
        "donor_set_key_changed": int(set_changed),
        "no_semantic_substitute": no_substitute,
    }


def random_derangement_within_root(
    rows: Sequence[Mapping], *, seed: int,
) -> tuple[dict[str, dict], dict[str, int]]:
    """E2c control: sample root-local donor derangements without semantic sort."""
    grouped: dict[str, list[Mapping]] = defaultdict(list)
    for row in rows:
        grouped[row["audit"]["root_key"]].append(row)
    rng = random.Random(seed)
    output = {}
    action_changed = 0
    set_changed = 0
    no_substitute = 0
    for root in sorted(grouped):
        group = grouped[root]
        size = len(group)
        signatures = [EventView.from_dict(
            row["predictor_input"]["event_view"]
        ).semantic_key() for row in group]
        if len(set(signatures)) == 1:
            no_substitute += size
        if size == 1:
            donors = [0]
        else:
            for _ in range(10000):
                donors = list(range(size))
                rng.shuffle(donors)
                if all(index != donor for index, donor in enumerate(donors)):
                    break
            else:
                raise RuntimeError("could not sample root-local action derangement")
        for index, row in enumerate(group):
            donor = group[donors[index]]
            qid = row["query_id"]
            if qid in output:
                raise ValueError("duplicate E2c query ID")
            output[qid] = donor["predictor_input"]["event_view"]
            action_changed += signatures[index] != signatures[donors[index]]
            set_changed += row["future_set_key"] != donor["future_set_key"]
    return output, {
        "total": len(rows),
        "semantic_action_changed": int(action_changed),
        "donor_set_key_changed": int(set_changed),
        "no_semantic_substitute": no_substitute,
    }


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid retrieval vector shape or value")
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm else 0.0


def score_set_catalogs(
    eligible_rows: Sequence[Mapping],
    catalogs: Mapping[str, tuple[str, ...]],
    predictions: Mapping[str, Mapping[str, Sequence[float]]],
    target_vectors: Mapping[str, Mapping[str, Sequence[float]]],
) -> dict[str, tuple[dict, ...]]:
    """Use exactly the same queries and deduplicated catalogs for all controls."""
    ids = tuple(row["query_id"] for row in eligible_rows)
    if (
        not predictions or set(predictions) != set(target_vectors)
        or len(set(ids)) != len(ids) or set(ids) != set(catalogs)
        or any(set(values) != set(ids) for values in predictions.values())
    ):
        raise ValueError("controls must have identical eligible query IDs")
    result = {}
    for condition, values in predictions.items():
        targets = target_vectors[condition]
        scored = []
        for row in eligible_rows:
            qid = row["query_id"]
            candidate_keys = catalogs[qid]
            true_key = row["future_set_key"]
            if (
                len(candidate_keys) < 2 or len(set(candidate_keys)) != len(candidate_keys)
                or true_key not in candidate_keys
                or any(key not in targets for key in candidate_keys)
            ):
                raise ValueError("invalid same-root set catalog")
            similarities = {
                key: _cosine(values[qid], targets[key])
                for key in candidate_keys
            }
            ranked = sorted(candidate_keys, key=lambda key: (-similarities[key], key))
            scored.append({
                "query_id": qid,
                "rank": ranked.index(true_key) + 1,
                "pool_size": len(candidate_keys),
                "positive_cosine": similarities[true_key],
            })
        result[condition] = tuple(scored)
    return result


def _metrics(rows: Sequence[Mapping]) -> dict[str, float]:
    count = len(rows)
    return {
        "top1": sum(row["rank"] == 1 for row in rows) / count,
        "top5": sum(row["rank"] <= 5 for row in rows) / count,
        "mrr": sum(1 / row["rank"] for row in rows) / count,
        "positive_cosine": sum(row["positive_cosine"] for row in rows) / count,
    }


def summarize_set_scores(
    scored: Mapping[str, Sequence[Mapping]],
    eligible_rows: Sequence[Mapping],
    *,
    pairs: Sequence[tuple[str, str]],
    resamples: int = 500,
    seed: int = 17,
) -> dict:
    """Bootstrap conditions and differences by independent reaction roots."""
    ids = tuple(row["query_id"] for row in eligible_rows)
    if not ids or len(set(ids)) != len(ids) or not scored:
        raise ValueError("invalid eligible query IDs")
    ordered = {}
    for condition, rows in scored.items():
        by_id = {row["query_id"]: row for row in rows}
        if len(by_id) != len(rows) or set(by_id) != set(ids):
            raise ValueError("controls have different eligible query IDs")
        ordered[condition] = tuple(by_id[qid] for qid in ids)
    for index in range(len(ids)):
        if len({rows[index]["pool_size"] for rows in ordered.values()}) != 1:
            raise ValueError("controls have different same-root catalogs")
    by_reaction: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(eligible_rows):
        by_reaction[row["audit"]["reaction_id"]].append(index)
    reactions = sorted(by_reaction)
    points = {condition: _metrics(rows) for condition, rows in ordered.items()}
    intervals = {condition: {key: [] for key in values}
                 for condition, values in points.items()}
    differences = {f"{left}_minus_{right}": {key: [] for key in
                   ("top1", "top5", "mrr")}
                   for left, right in pairs}
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        draw = rng.choice(reactions, size=len(reactions), replace=True)
        indices = tuple(index for reaction in draw for index in by_reaction[reaction])
        replicate = {condition: _metrics(tuple(rows[index] for index in indices))
                     for condition, rows in ordered.items()}
        for condition, metrics in replicate.items():
            for key, value in metrics.items():
                intervals[condition][key].append(value)
        for left, right in pairs:
            for key in differences[f"{left}_minus_{right}"]:
                differences[f"{left}_minus_{right}"][key].append(
                    replicate[left][key] - replicate[right][key]
                )

    def ci(samples):
        return [float(np.percentile(samples, 2.5)),
                float(np.percentile(samples, 97.5))]

    return {
        "eligible_queries": len(ids),
        "eligible_independent_reactions": len(reactions),
        "conditions": {
            condition: {**values,
                        "bootstrap_95_interval": {
                            key: ci(intervals[condition][key]) for key in values
                        }}
            for condition, values in points.items()
        },
        "paired_differences": {
            f"{left}_minus_{right}": {
                key: {
                    "difference": points[left][key] - points[right][key],
                    "bootstrap_95_interval": ci(differences[f"{left}_minus_{right}"][key]),
                }
                for key in differences[f"{left}_minus_{right}"]
            }
            for left, right in pairs
        },
    }
