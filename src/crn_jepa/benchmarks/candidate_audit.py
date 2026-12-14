"""Candidate shortcut and executor-acceptance audit for frozen views."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Mapping, Sequence

from ..model_inputs import EventView, event_to_view
from ..schema import ElectronEvent
from ..training.candidates import PolicyCandidateSet


def proposal_hit_rank(
    reference: ElectronEvent | EventView,
    proposals: Sequence[ElectronEvent | EventView],
) -> int | None:
    """One-based reference rank in a slate generated without that reference."""
    key = event_to_view(reference).semantic_key()
    for rank, proposal in enumerate(proposals, start=1):
        if event_to_view(proposal).semantic_key() == key:
            return rank
    return None


def shortcut_signature(event: EventView) -> tuple:
    """Only the cheap family/direction/cardinality/delta features."""
    return (
        event.event_family,
        event.direction.value,
        len(event.moves),
        sum(abs(move.electron_delta) for move in event.moves),
        sum(abs(move.charge_delta) for move in event.moves),
        sum(abs(move.radical_delta) for move in event.moves),
    )


def _distribution(rows: list[PolicyCandidateSet]) -> dict:
    ref_family: Counter[str] = Counter()
    alt_family: Counter[str] = Counter()
    ref_moves: Counter[str] = Counter()
    alt_moves: Counter[str] = Counter()
    ref_direction: Counter[str] = Counter()
    alt_direction: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    ref_site = alt_site = ref_total = alt_total = 0
    for row in rows:
        sizes[str(len(row.candidates))] += 1
        for event in row.candidates:
            is_ref = event.event_id == row.gold_event_id
            has_site = any(
                move.source_site_code is not None
                or move.sink_site_code is not None
                for move in event.moves
            )
            if is_ref:
                ref_family[event.event_family] += 1
                ref_moves[str(len(event.moves))] += 1
                ref_direction[event.direction.value] += 1
                ref_total += 1
                ref_site += int(has_site)
            else:
                alt_family[event.event_family] += 1
                alt_moves[str(len(event.moves))] += 1
                alt_direction[event.direction.value] += 1
                alt_total += 1
                alt_site += int(has_site)
    rankable = [row for row in rows if len(row.candidates) >= 2]
    return {
        "groups": len(rows),
        "rankable_groups": len(rankable),
        "singleton_groups": len(rows) - len(rankable),
        "candidate_set_size": dict(sizes),
        "reference_family": dict(ref_family),
        "alternative_family": dict(alt_family),
        "reference_direction": dict(ref_direction),
        "alternative_direction": dict(alt_direction),
        "reference_move_count": dict(ref_moves),
        "alternative_move_count": dict(alt_moves),
        "reference_site_code_presence_rate": (
            ref_site / ref_total if ref_total else None
        ),
        "alternative_site_code_presence_rate": (
            alt_site / alt_total if alt_total else None
        ),
        "random_top1": (
            sum(1 / len(row.candidates) for row in rankable) / len(rankable)
            if rankable else None
        ),
    }


def audit_candidate_views(
    train_accepted: Iterable[PolicyCandidateSet],
    valid_raw: Iterable[PolicyCandidateSet],
    valid_accepted: Iterable[PolicyCandidateSet],
    valid_execution_audit: Iterable[Mapping],
) -> dict:
    train = list(train_accepted)
    raw = list(valid_raw)
    accepted = list(valid_accepted)
    audit = {row["example_id"]: row for row in valid_execution_audit}
    accepted_by_id = {row.example_id: row for row in accepted}
    proposal_total = proposal_accepted = 0

    for row in raw:
        if row.example_id not in audit or row.example_id not in accepted_by_id:
            raise ValueError(f"candidate view or audit missing {row.example_id}")
        flags = audit[row.example_id]["accepted_flags"]
        reference = row.candidates[row.gold_index]
        expected = {
            item.event_id for item in row.candidates
            if flags.get(item.event_id) is True
            and item.event_family == reference.event_family
            and len(item.moves) == len(reference.moves)
        }
        observed = {
            item.event_id for item in accepted_by_id[row.example_id].candidates
        }
        if expected != observed or row.gold_event_id not in expected:
            raise ValueError(f"candidate acceptance mismatch: {row.example_id}")
        for item in row.candidates:
            if item.event_id == row.gold_event_id:
                continue
            proposal_total += 1
            proposal_accepted += int(flags[item.event_id])

    counts: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for row in train:
        for item in row.candidates:
            counts[shortcut_signature(item)][
                1 if item.event_id == row.gold_event_id else 0
            ] += 1

    rankable = [row for row in accepted if len(row.candidates) >= 2]
    credit = 0.0
    for row in rankable:
        scores = []
        for item in row.candidates:
            negatives, positives = counts[shortcut_signature(item)]
            scores.append((positives + 1) / (positives + negatives + 2))
        highest = max(scores)
        winners = [i for i, score in enumerate(scores) if score == highest]
        credit += int(row.gold_index in winners) / len(winners)
    shortcut_top1 = credit / len(rankable) if rankable else None
    raw_report = _distribution(raw)
    accepted_report = _distribution(accepted)
    random_top1 = accepted_report["random_top1"]
    ratio = (
        shortcut_top1 / random_top1
        if shortcut_top1 is not None and random_top1
        else None
    )
    return {
        "raw_proposal": raw_report,
        "accepted_hard": accepted_report,
        "hard_stratification": "same_event_family_and_move_count_as_reference",
        "executor_acceptance": {
            "accepted_alternatives": proposal_accepted,
            "alternative_proposals": proposal_total,
            "rate": (
                proposal_accepted / proposal_total
                if proposal_total else None
            ),
        },
        "shortcut_baseline": {
            "features": [
                "family", "direction", "move_count",
                "absolute_electron_delta", "absolute_charge_delta",
                "absolute_radical_delta",
            ],
            "method": "train_frequency_laplace_smoothed",
            "top1": shortcut_top1,
            "training_groups": len(train),
        },
        "shortcut_gate": {
            "ratio_to_random": ratio,
            "threshold": 2.0,
            "passed": ratio is not None and ratio <= 2.0,
        },
    }
