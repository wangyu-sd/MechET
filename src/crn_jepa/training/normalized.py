"""Load normalized CRN-JEPA split artifacts eagerly or through a lazy index."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..data.records import MechanismSegment, TrajectoryRecord
from ..execution import ExecutionOccurrence
from ..features import FEATURE_SCHEMA_VERSION
from ..schema import ElectronEvent, ReactionState, Species
from ..serialization import (
    event_from_dict,
    read_jsonl,
    species_from_dict,
    state_from_dict,
)


class NormalizedAccess(Protocol):
    species: Mapping[str, Species]
    states: Mapping[str, ReactionState]
    events: Mapping[str, ElectronEvent]
    trajectories: Sequence[TrajectoryRecord]
    occurrences: Mapping[str, ExecutionOccurrence]
    feature_schema_version: str | None


@dataclass(frozen=True)
class NormalizedSplit:
    species: Mapping[str, Species]
    states: Mapping[str, ReactionState]
    events: Mapping[str, ElectronEvent]
    trajectories: Sequence[TrajectoryRecord]
    occurrences: Mapping[str, ExecutionOccurrence]
    feature_schema_version: str | None = None


def _trajectory_from_dict(data: dict) -> TrajectoryRecord:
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


def _occurrence_from_dict(data: dict) -> ExecutionOccurrence:
    return ExecutionOccurrence(
        occurrence_id=data["occurrence_id"],
        canonical_state_id=data["canonical_state_id"],
        backend=data["backend"],
        source_dataset=data["source_dataset"],
        source_record_id=data["source_record_id"],
        private_payload=data.get("private_payload", {}),
        metadata=data.get("metadata", {}),
    )


def _read_feature_version(root: Path) -> str | None:
    manifest_path = root.parent / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    version = manifest.get("feature_schema_version")
    if version is not None and version != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"feature schema mismatch: artifact={version}, "
            f"runtime={FEATURE_SCHEMA_VERSION}"
        )
    return version


def validate_normalized_structure(data: NormalizedAccess) -> None:
    """Validate segment continuity and private occurrence alignment.

    Works with eager dicts or lazy indexed mappings.
    """
    for trajectory in data.trajectories:
        for segment in trajectory.segments:
            for state_id in segment.state_ids:
                if state_id not in data.states:
                    raise ValueError(
                        f"trajectory {trajectory.reaction_id} "
                        f"missing state: {state_id}"
                    )
            for event_id in segment.event_ids:
                if event_id not in data.events:
                    raise ValueError(
                        f"trajectory {trajectory.reaction_id} "
                        f"missing event: {event_id}"
                    )
            for occurrence_id in segment.occurrence_ids:
                if occurrence_id not in data.occurrences:
                    raise ValueError(
                        f"trajectory {trajectory.reaction_id} "
                        f"missing occurrence: {occurrence_id}"
                    )

            for index, event_id in enumerate(segment.event_ids):
                event = data.events[event_id]
                if event.source_state_id != segment.state_ids[index]:
                    raise ValueError(
                        f"{trajectory.reaction_id}: event source discontinuity"
                    )
                if event.target_state_id != segment.state_ids[index + 1]:
                    raise ValueError(
                        f"{trajectory.reaction_id}: event target discontinuity"
                    )

            for index, occurrence_id in enumerate(segment.occurrence_ids):
                occurrence = data.occurrences[occurrence_id]
                if occurrence.canonical_state_id != segment.state_ids[index]:
                    raise ValueError(
                        f"{trajectory.reaction_id}: occurrence/state mismatch"
                    )


def _load_eager(root: Path) -> NormalizedSplit:
    feature_schema_version = _read_feature_version(root)

    species = {
        item.species_id: item
        for item in (
            species_from_dict(row)
            for row in read_jsonl(root / "species.jsonl")
        )
    }
    states = {
        item.state_id: item
        for item in (
            state_from_dict(row)
            for row in read_jsonl(root / "states.jsonl")
        )
    }
    events = {
        item.event_id: item
        for item in (
            event_from_dict(row)
            for row in read_jsonl(root / "events.jsonl")
        )
    }
    trajectories = tuple(
        _trajectory_from_dict(row)
        for row in read_jsonl(root / "trajectories.jsonl")
    )
    occurrence_path = root / "occurrences.jsonl"
    occurrences = (
        {
            item.occurrence_id: item
            for item in (
                _occurrence_from_dict(row)
                for row in read_jsonl(occurrence_path)
            )
        }
        if occurrence_path.exists()
        else {}
    )

    result = NormalizedSplit(
        species=species,
        states=states,
        events=events,
        trajectories=trajectories,
        occurrences=occurrences,
        feature_schema_version=feature_schema_version,
    )
    validate_normalized_structure(result)
    return result


def load_normalized_split(
    path: str | Path,
    *,
    index_path: str | Path | None = None,
    validate_index_hashes: bool = False,
    validate_structure: bool = False,
) -> NormalizedAccess:
    """Open one normalized split.

    index_path=None returns the original eager in-memory representation.

    Supplying index_path returns IndexedNormalizedSplit, whose mappings resolve
    records from JSONL on demand. Full structural validation is optional on
    indexed opens because it scans every trajectory/event; run it once during
    artifact preparation or through validate_normalized.py.
    """
    root = Path(path)
    if index_path is None:
        return _load_eager(root)

    from .indexed_normalized import IndexedNormalizedSplit

    result = IndexedNormalizedSplit(
        root,
        index_path,
        validate_hashes=validate_index_hashes,
    )
    if (
        result.feature_schema_version is not None
        and result.feature_schema_version != FEATURE_SCHEMA_VERSION
    ):
        result.close()
        raise ValueError(
            f"feature schema mismatch: "
            f"artifact={result.feature_schema_version}, "
            f"runtime={FEATURE_SCHEMA_VERSION}"
        )
    if validate_structure:
        validate_normalized_structure(result)
    return result
