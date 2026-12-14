"""Generic handle-free executor interfaces.

This module remains useful for domains/toy systems whose canonical ReactionState
contains everything needed for execution. It is NOT the authoritative MechET
Phase-0 API because MechET requires private mapped handles. Phase-0 uses
crn_jepa.execution.ExecutionBackend / ExecutionSession instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Tuple

from .schema import ElectronEvent, ReactionState, Species


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    codes: Tuple[str, ...] = ()
    message: str | None = None


@dataclass(frozen=True)
class TransitionResult:
    validation: ValidationResult
    source_state: ReactionState
    event: ElectronEvent
    target_state: ReactionState | None


class SpeciesResolver(Protocol):
    """Resolve canonical species created or encountered during execution."""

    def get_species(self, species_id: str) -> Species:
        ...


class Executor(SpeciesResolver, Protocol):
    """Domain chemical executor contract."""

    def validate(self, state: ReactionState, event: ElectronEvent) -> ValidationResult:
        ...

    def apply(self, state: ReactionState, event: ElectronEvent) -> TransitionResult:
        ...
