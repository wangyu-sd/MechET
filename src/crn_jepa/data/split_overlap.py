"""Map-invariant overlap signatures for PR12 mechanism split audits."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..ids import stable_hash


def _state_members(row: Mapping[str, Any], state_id: str) -> tuple[str, ...]:
    species = {
        str(item["species_id"]): str(item["canonical_smiles"])
        for item in row.get("species") or ()
    }
    states = {
        str(item["state_id"]): item
        for item in row.get("states") or ()
    }
    state = states.get(str(state_id))
    if state is None:
        raise ValueError(f"missing state: {state_id}")
    values: list[str] = []
    for item in state.get("species") or ():
        count = int(item.get("count", 1))
        if count < 1:
            raise ValueError("species count must be positive")
        values.extend([species[str(item["species_id"])]] * count)
    if not values:
        raise ValueError("state contains no species")
    return tuple(sorted(values))


def _terminal_ids(row: Mapping[str, Any]) -> tuple[str, str]:
    trajectory = row.get("trajectory") or {}
    segments = list(trajectory.get("segments") or ())
    if segments:
        return (
            str(segments[0]["state_ids"][0]),
            str(segments[-1]["state_ids"][-1]),
        )
    events = list(row.get("events") or ())
    if not events or not events[-1].get("target_state_id"):
        raise ValueError("record lacks terminal state")
    return str(events[0]["source_state_id"]), str(events[-1]["target_state_id"])


def endpoint_pair_signature(row: Mapping[str, Any]) -> str:
    first, last = _terminal_ids(row)
    endpoints = sorted(
        (_state_members(row, first), _state_members(row, last)),
        key=repr,
    )
    return stable_hash(
        {"endpoint_multisets": endpoints},
        prefix="endpoint_pair",
        length=32,
    )


def _move_signature(move: Mapping[str, Any], *, local_only: bool) -> tuple:
    source = move.get("source_site_code")
    sink = move.get("sink_site_code")
    if local_only:
        sites = tuple(sorted(
            (
                "NONE" if source is None else str(int(source)),
                "NONE" if sink is None else str(int(sink)),
            )
        ))
        return (
            str(move.get("move_type") or "unknown"),
            abs(int(move.get("electron_delta", 0))),
            abs(int(move.get("charge_delta", 0))),
            abs(int(move.get("radical_delta", 0))),
            sites,
        )
    return (
        str(move.get("move_type") or "unknown"),
        int(move.get("electron_delta", 0)),
        int(move.get("charge_delta", 0)),
        int(move.get("radical_delta", 0)),
        None if source is None else int(source),
        None if sink is None else int(sink),
    )


def event_signature(event: Mapping[str, Any]) -> str:
    moves = sorted(
        (_move_signature(item, local_only=False) for item in event.get("moves") or ()),
        key=repr,
    )
    if not moves:
        raise ValueError("event has no moves")
    return stable_hash(
        {
            "direction": str(event.get("direction") or "domain_native"),
            "domain": str(event.get("domain") or "unknown"),
            "moves": moves,
        },
        prefix="directed_event",
        length=32,
    )


def local_motif_signature(event: Mapping[str, Any]) -> str:
    """Conservative direction-agnostic local-chemistry reuse diagnostic."""
    moves = sorted(
        (_move_signature(item, local_only=True) for item in event.get("moves") or ()),
        key=repr,
    )
    if not moves:
        raise ValueError("event has no moves")
    return stable_hash(
        {"domain": str(event.get("domain") or "unknown"), "moves": moves},
        prefix="local_motif",
        length=32,
    )


def trajectory_signature(row: Mapping[str, Any]) -> str:
    by_id = {
        str(event["event_id"]): event
        for event in row.get("events") or ()
    }
    trajectory = row.get("trajectory") or {}
    event_ids = [
        str(event_id)
        for segment in trajectory.get("segments") or ()
        for event_id in segment.get("event_ids") or ()
    ]
    if not event_ids:
        event_ids = list(by_id)
    if not event_ids:
        raise ValueError("trajectory has no events")
    return stable_hash(
        {
            "endpoint_pair": endpoint_pair_signature(row),
            "events": [event_signature(by_id[event_id]) for event_id in event_ids],
        },
        prefix="trajectory",
        length=32,
    )


def record_signatures(row: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    events = list(row.get("events") or ())
    if not events:
        raise ValueError("record has no events")
    return {
        "endpoint_pair": (endpoint_pair_signature(row),),
        "trajectory": (trajectory_signature(row),),
        "directed_event": tuple(event_signature(event) for event in events),
        "local_motif": tuple(local_motif_signature(event) for event in events),
    }
