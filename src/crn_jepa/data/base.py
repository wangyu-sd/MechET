"""Source adapter protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..execution import ExecutionOccurrence
from ..schema import ElectronEvent, ReactionState, Species
from .records import TrajectoryRecord


@dataclass(frozen=True)
class SourceBundle:
    source_id: str
    source_version: str
    record_id: str
    species: tuple[Species, ...]
    states: tuple[ReactionState, ...]
    events: tuple[ElectronEvent, ...]
    trajectory: TrajectoryRecord | None = None
    occurrences: tuple[ExecutionOccurrence, ...] = ()
    warnings: tuple[str, ...] = ()


class SourceAdapter(Protocol):
    source_id: str

    def normalize(self, record: object, *, split: str) -> SourceBundle:
        ...

    def audit_bundle(self, bundle: SourceBundle) -> tuple[str, ...]:
        ...
