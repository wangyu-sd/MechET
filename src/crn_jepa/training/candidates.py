"""Frozen candidate-set records and gold-independent candidate assembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..execution import ExecutionSession
from ..model_inputs import EventView, event_to_view
from ..schema import ElectronEvent


def add_reference_after_generation(
    alternatives: Sequence[ElectronEvent],
    reference: ElectronEvent,
    *,
    limit: int,
) -> tuple[ElectronEvent, ...]:
    """Insert reference after GT-independent generation with semantic dedup.

    Executor-generated and dataset reference events may use different opaque
    event IDs for the same model-visible chemical action. Deduplication therefore
    uses EventView.semantic_key(), not event_id.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")

    reference_key = event_to_view(reference).semantic_key()
    output = [reference]
    seen = {reference_key}
    for event in alternatives:
        key = event_to_view(event).semantic_key()
        if key in seen:
            continue
        output.append(event)
        seen.add(key)
        if len(output) >= limit:
            break
    return tuple(output)


@dataclass(frozen=True)
class CandidateViewResult:
    raw_proposal: tuple[ElectronEvent, ...]
    accepted_hard: tuple[ElectronEvent, ...]
    accepted_flags: Mapping[str, bool]
    executor_codes: Mapping[str, str]


def build_candidate_views(
    session: ExecutionSession,
    alternatives: Sequence[ElectronEvent],
    reference: ElectronEvent,
    *,
    limit: int,
) -> CandidateViewResult:
    """Freeze model-visible raw and executor-accepted candidate groups."""
    raw = add_reference_after_generation(
        alternatives, reference, limit=limit
    )
    outcomes = {event.event_id: session.apply(event) for event in raw}
    if not outcomes[reference.event_id].accepted:
        raise ValueError("reference event failed executor replay")
    accepted = tuple(
        event for event in raw
        if outcomes[event.event_id].accepted
        and event.event_family == reference.event_family
        and len(event.moves) == len(reference.moves)
    )
    return CandidateViewResult(
        raw_proposal=raw,
        accepted_hard=accepted,
        accepted_flags={
            event.event_id: bool(outcomes[event.event_id].accepted)
            for event in raw
        },
        executor_codes={
            event.event_id: str(outcomes[event.event_id].code)
            for event in raw
        },
    )


@dataclass(frozen=True)
class PolicyCandidateSet:
    """Leakage-safe model candidate group stored as EventView."""

    example_id: str
    reaction_id: str
    segment_index: int
    position: int
    state_id: str
    occurrence_id: str
    gold_event_id: str
    candidates: tuple[EventView, ...]

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError("candidate set must be non-empty")
        ids = [event.event_id for event in self.candidates]
        if self.gold_event_id not in ids:
            raise ValueError("gold event missing from candidate set")
        if len(ids) != len(set(ids)):
            raise ValueError("candidate event IDs must be unique")
        semantic_keys = [event.semantic_key() for event in self.candidates]
        if len(semantic_keys) != len(set(semantic_keys)):
            raise ValueError(
                "candidate set contains duplicate model-visible chemical actions"
            )

    @property
    def gold_index(self) -> int:
        return next(
            index
            for index, event in enumerate(self.candidates)
            if event.event_id == self.gold_event_id
        )

    def to_dict(self) -> dict:
        return {
            "example_id": self.example_id,
            "reaction_id": self.reaction_id,
            "segment_index": self.segment_index,
            "position": self.position,
            "state_id": self.state_id,
            "occurrence_id": self.occurrence_id,
            "gold_event_id": self.gold_event_id,
            "candidates": [event.to_dict() for event in self.candidates],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PolicyCandidateSet":
        return cls(
            example_id=data["example_id"],
            reaction_id=data["reaction_id"],
            segment_index=int(data["segment_index"]),
            position=int(data["position"]),
            state_id=data["state_id"],
            occurrence_id=data["occurrence_id"],
            gold_event_id=data["gold_event_id"],
            candidates=tuple(
                EventView.from_dict(item)
                for item in data["candidates"]
            ),
        )
