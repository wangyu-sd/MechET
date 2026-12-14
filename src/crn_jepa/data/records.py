"""Normalized mechanism, trajectory and counterfactual benchmark records."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class BranchLabel(str, Enum):
    REFERENCE_PRODUCTIVE = "reference_productive"
    ALTERNATE_PRODUCTIVE_VERIFIED = "alternate_productive_verified"
    FORMALLY_EXECUTABLE_UNKNOWN = "formally_executable_unknown"
    BOUNDED_UNPRODUCTIVE = "bounded_unproductive"
    EXECUTOR_REJECTED = "executor_rejected"
    CYCLE_OR_REPEAT = "cycle_or_repeat"


@dataclass(frozen=True)
class MechanismSegment:
    """A contiguous sequence of chemical ElectronEvents.

    occurrence_ids, when present, provide backend-private execution handles for
    the corresponding canonical state_ids. They are never model features.
    """

    state_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    occurrence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.event_ids:
            raise ValueError("mechanism segment must contain at least one event")
        if len(self.state_ids) != len(self.event_ids) + 1:
            raise ValueError(
                "mechanism segment must have exactly one more state than events"
            )
        if self.occurrence_ids and len(self.occurrence_ids) != len(self.state_ids):
            raise ValueError(
                "occurrence_ids must align one-to-one with segment state_ids"
            )


@dataclass(frozen=True)
class TrajectoryRecord:
    reaction_id: str
    segments: tuple[MechanismSegment, ...]
    source_dataset: str
    split: str
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not self.reaction_id:
            raise ValueError("reaction_id must be non-empty")
        if not self.segments:
            raise ValueError("trajectory requires at least one mechanism segment")

    @property
    def event_count(self) -> int:
        return sum(len(segment.event_ids) for segment in self.segments)


@dataclass(frozen=True)
class CounterfactualBranch:
    branch_id: str
    root_state_id: str
    first_event_id: str
    future_state_ids: tuple[str, ...]
    future_event_ids: tuple[str, ...]
    horizon: int
    label: BranchLabel
    goal_state_id: str | None = None
    root_occurrence_id: str | None = None
    future_occurrence_ids: tuple[str, ...] = ()
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        if len(self.future_event_ids) > self.horizon:
            raise ValueError("future path exceeds declared horizon")
        if self.future_occurrence_ids and len(self.future_occurrence_ids) != len(
            self.future_state_ids
        ):
            raise ValueError(
                "future occurrence IDs must align with future state IDs"
            )
