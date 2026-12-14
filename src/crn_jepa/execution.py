"""Private execution occurrences and handle-aware backend contracts.

Canonical ReactionState is model-visible and map-invariant. ExecutionOccurrence
contains backend-private handles. Candidate proposal is structurally gold-blind:
a backend never receives a reference event.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from .schema import ElectronEvent, ReactionState, Species


@dataclass(frozen=True)
class ExecutionOccurrence:
    occurrence_id: str
    canonical_state_id: str
    backend: str
    source_dataset: str
    source_record_id: str
    private_payload: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.occurrence_id:
            raise ValueError("occurrence_id must be non-empty")
        if not self.canonical_state_id:
            raise ValueError("canonical_state_id must be non-empty")
        if not self.backend:
            raise ValueError("backend must be non-empty")


@dataclass(frozen=True)
class ExecutedStep:
    accepted: bool
    source: ExecutionOccurrence
    proposed_event: ElectronEvent
    resolved_event: ElectronEvent | None
    target_state: ReactionState | None
    target_occurrence: ExecutionOccurrence | None
    code: str = ""
    message: str | None = None


class ExecutionSession(Protocol):
    @property
    def state(self) -> ReactionState:
        ...

    @property
    def occurrence(self) -> ExecutionOccurrence:
        ...

    def get_species(self, species_id: str) -> Species:
        ...

    def propose_events(self, *, limit: int) -> Sequence[ElectronEvent]:
        """Generate complete event alternatives without gold/reference input."""
        ...

    def propose_primitive_events(
        self,
        *,
        limit: int,
    ) -> Sequence[ElectronEvent]:
        """Generate single-move primitives for a learned structured proposer."""
        ...

    def compose_primitive_events(
        self,
        events: Sequence[ElectronEvent],
    ) -> ElectronEvent:
        """Compose backend-compatible primitives into one complete event."""
        ...

    def apply(self, event: ElectronEvent) -> ExecutedStep:
        ...


class ExecutionBackend(Protocol):
    backend_id: str

    def bind(
        self,
        *,
        state: ReactionState,
        occurrence: ExecutionOccurrence,
        species: Mapping[str, Species],
    ) -> ExecutionSession:
        ...
