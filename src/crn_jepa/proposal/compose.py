"""Composition and order-invariant identities for structured events."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from ..ids import canonical_json, stable_hash
from ..model_inputs import EventView, MoveView, event_to_view, move_to_view
from ..schema import ElectronEvent, EvidenceKind


def move_semantic_key(move: MoveView) -> tuple:
    return (
        move.move_type,
        int(move.electron_delta),
        int(move.charge_delta),
        int(move.radical_delta),
        move.source_site_code,
        move.sink_site_code,
    )


def event_set_semantic_key(event: ElectronEvent | EventView) -> tuple:
    """Order-invariant event identity for concerted/multi-arrow proposal recall."""
    view = event_to_view(event)
    return (
        view.event_family,
        view.direction.value,
        tuple(sorted(move_semantic_key(move) for move in view.moves)),
    )


def event_action_key(event: ElectronEvent) -> tuple:
    """Exact unordered executor action identity within a bound occurrence."""
    raw_moves = event.metadata.get("raw_moves") or ()
    if not raw_moves:
        raise ValueError("exact action identity requires raw executor moves")
    return (
        event.event_family,
        event.direction.value,
        tuple(sorted(executor_move_key(move) for move in raw_moves)),
    )


def executor_move_key(move: Mapping) -> str:
    """Drop inventory container IDs while keeping exact atom handles and deltas."""
    normalized = dict(move)
    for role in ("source", "sink"):
        container = normalized.get(role)
        if isinstance(container, Mapping):
            normalized[role] = {
                key: value for key, value in container.items() if key != "id"
            }
    return canonical_json(normalized)


def compose_primitive_events(
    events: Sequence[ElectronEvent],
    *,
    generator: str = "CRN-JEPA.structured_event_v1",
) -> ElectronEvent:
    """Compose single-move FLOW primitives into one executor-compatible event.

    Multi-move BE_DELTA/mixed-family composition is deliberately not invented
    here. Such chemistry needs a source/backend-specific contract.
    """
    if not events:
        raise ValueError("at least one primitive event is required")
    if len(events) == 1:
        return events[0]
    source_state_ids = {event.source_state_id for event in events}
    directions = {event.direction for event in events}
    domains = {event.domain for event in events}
    datasets = {event.source_dataset for event in events}
    records = {event.source_record_id for event in events}
    families = {event.event_family for event in events}
    if len(source_state_ids) != 1:
        raise ValueError("primitive events must share a source state")
    if len(directions) != 1 or len(domains) != 1:
        raise ValueError("primitive events must share direction/domain")
    if len(datasets) != 1 or len(records) != 1:
        raise ValueError("primitive events must share source lineage")
    if families != {"FLOW"}:
        raise ValueError("v1 multi-move composition supports FLOW primitives only")
    if any(len(event.moves) != 1 for event in events):
        raise ValueError("structured composition requires single-move primitives")

    ordered = tuple(
        event
        for _, event in sorted(
            (
                (
                    move_semantic_key(move_to_view(event.moves[0])),
                    event,
                )
                for event in events
            ),
            key=lambda item: item[0],
        )
    )
    raw_moves = []
    for event in ordered:
        event_raw = list(event.metadata.get("raw_moves") or ())
        if len(event_raw) != 1:
            raise ValueError("FLOW primitive must contain exactly one raw move")
        raw_moves.append(dict(event_raw[0]))

    event_id = stable_hash(
        {
            "source_state_id": ordered[0].source_state_id,
            "moves": [
                move_semantic_key(move_to_view(event.moves[0]))
                for event in ordered
            ],
            "generator": generator,
        },
        prefix="event",
    )
    return ElectronEvent(
        event_id=event_id,
        source_state_id=ordered[0].source_state_id,
        target_state_id=None,
        consumed_instance_ids=(),
        produced_instance_ids=(),
        moves=tuple(event.moves[0] for event in ordered),
        evidence=EvidenceKind.EXECUTOR_COUNTERFACTUAL,
        source_dataset=ordered[0].source_dataset,
        source_record_id=ordered[0].source_record_id,
        event_family="FLOW",
        domain=ordered[0].domain,
        direction=ordered[0].direction,
        metadata={
            "raw_moves": raw_moves,
            "source_occurrence_id": ordered[0].metadata.get(
                "source_occurrence_id"
            ),
            "candidate_generator": generator,
            "primitive_event_ids": [event.event_id for event in ordered],
        },
    )
