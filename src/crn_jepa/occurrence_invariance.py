"""Fail-closed comparison of complete M2 futures for one semantic state."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from .exact_landscape import enumerate_successors
from .landscape_semantics import LandscapeMappedOccurrence


@dataclass(frozen=True)
class OccurrenceFutureFingerprint:
    occurrence_id: str
    mapped_smiles: str
    state_key: str
    complete: bool
    censor_reason: str | None
    candidate_count: int
    attempted_count: int
    accepted_count: int
    domain_rejection_counts: Mapping[str, int]
    signature_counts: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class OccurrenceInvarianceResult:
    state_key: str
    verdict: str
    fingerprints: tuple[OccurrenceFutureFingerprint, ...]
    witness: Mapping[str, str | int] | None


def compare_occurrence_futures(
    occurrences: Sequence[LandscapeMappedOccurrence],
    *,
    max_event_attempts: int,
    max_automorphisms: int = 100000,
) -> OccurrenceInvarianceResult:
    """Compare event-labelled successor multisets after complete local replay."""
    if len(occurrences) < 2:
        raise ValueError("occurrence comparison requires at least two occurrences")
    if any(not isinstance(item, LandscapeMappedOccurrence) for item in occurrences):
        raise TypeError("all occurrence comparisons need mapped occurrences")
    state_key = occurrences[0].state.key
    context_key = occurrences[0].state.context.key
    if any(item.state.key != state_key or item.state.context.key != context_key
           for item in occurrences[1:]):
        raise ValueError("occurrences must share one semantic state and context")
    if len({item.occurrence_id for item in occurrences}) != len(occurrences):
        raise ValueError("occurrence IDs must be unique within a comparison")

    fingerprints = []
    for item in occurrences:
        local = enumerate_successors(
            item, max_event_attempts=max_event_attempts,
            max_automorphisms=max_automorphisms)
        counts = Counter(
            (event.key, successor.state.key)
            for event, successor in local.successors)
        rows = tuple((event, target, count)
                     for (event, target), count in sorted(counts.items()))
        fingerprints.append(OccurrenceFutureFingerprint(
            occurrence_id=item.occurrence_id,
            mapped_smiles=item.mapped_smiles,
            state_key=item.state.key,
            complete=local.complete,
            censor_reason=local.censor_reason,
            candidate_count=local.candidate_count,
            attempted_count=local.attempted_count,
            accepted_count=local.executor_accepted_count,
            domain_rejection_counts=dict(local.domain_rejection_counts),
            signature_counts=rows,
        ))

    result_rows = tuple(fingerprints)
    if any(not row.complete for row in result_rows):
        return OccurrenceInvarianceResult(state_key, "UNKNOWN", result_rows, None)
    reference = {(event, target): count for event, target, count
                 in result_rows[0].signature_counts}
    for other in result_rows[1:]:
        actual = {(event, target): count for event, target, count
                  in other.signature_counts}
        for event, target in sorted(reference.keys() | actual.keys()):
            left_count = reference.get((event, target), 0)
            right_count = actual.get((event, target), 0)
            if left_count != right_count:
                witness = {
                    "event_key": event,
                    "target_state_key": target,
                    "left_occurrence_id": result_rows[0].occurrence_id,
                    "right_occurrence_id": other.occurrence_id,
                    "left_count": left_count,
                    "right_count": right_count,
                }
                return OccurrenceInvarianceResult(
                    state_key, "FAIL", result_rows, witness)
    return OccurrenceInvarianceResult(state_key, "PASS", result_rows, None)
