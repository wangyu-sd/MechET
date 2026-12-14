"""Streaming source-record serialization for large multi-source corpora."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..data.base import SourceBundle
from ..data.records import MechanismSegment, TrajectoryRecord
from ..schema import ElectronEvent, ReactionState, Species
from ..serialization import (
    event_from_dict,
    event_to_dict,
    species_from_dict,
    species_to_dict,
    state_from_dict,
    state_to_dict,
)


def trajectory_to_dict(item: TrajectoryRecord | None) -> dict[str, Any] | None:
    if item is None:
        return None
    return {
        "reaction_id": item.reaction_id,
        "segments": [
            {
                "state_ids": list(segment.state_ids),
                "event_ids": list(segment.event_ids),
                "occurrence_ids": list(segment.occurrence_ids),
            }
            for segment in item.segments
        ],
        "source_dataset": item.source_dataset,
        "split": item.split,
        "metadata": dict(item.metadata or {}),
    }


def trajectory_from_dict(data: dict[str, Any] | None) -> TrajectoryRecord | None:
    if data is None:
        return None
    return TrajectoryRecord(
        reaction_id=data["reaction_id"],
        segments=tuple(
            MechanismSegment(
                state_ids=tuple(segment["state_ids"]),
                event_ids=tuple(segment["event_ids"]),
                occurrence_ids=tuple(segment.get("occurrence_ids") or ()),
            )
            for segment in data["segments"]
        ),
        source_dataset=data["source_dataset"],
        split=data["split"],
        metadata=data.get("metadata"),
    )


def bundle_to_dict(bundle: SourceBundle) -> dict[str, Any]:
    if bundle.occurrences:
        raise ValueError(
            "streaming multi-source mechanism bundles currently do not serialize "
            "private execution occurrences"
        )
    return {
        "source_id": bundle.source_id,
        "source_version": bundle.source_version,
        "record_id": bundle.record_id,
        "species": [species_to_dict(item) for item in bundle.species],
        "states": [state_to_dict(item) for item in bundle.states],
        "events": [event_to_dict(item) for item in bundle.events],
        "trajectory": trajectory_to_dict(bundle.trajectory),
        "warnings": list(bundle.warnings),
    }


def bundle_from_dict(data: dict[str, Any]) -> SourceBundle:
    return SourceBundle(
        source_id=data["source_id"],
        source_version=data["source_version"],
        record_id=data["record_id"],
        species=tuple(species_from_dict(item) for item in data["species"]),
        states=tuple(state_from_dict(item) for item in data["states"]),
        events=tuple(event_from_dict(item) for item in data["events"]),
        trajectory=trajectory_from_dict(data.get("trajectory")),
        warnings=tuple(data.get("warnings") or ()),
    )


def iter_source_shards(root: str | Path) -> Iterator[Path]:
    root = Path(root)
    yield from sorted(root.glob("records-*.jsonl"))


def iter_source_records(root: str | Path) -> Iterator[dict[str, Any]]:
    for path in iter_source_shards(root):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def iter_source_bundles(root: str | Path) -> Iterator[SourceBundle]:
    for row in iter_source_records(root):
        yield bundle_from_dict(row)
