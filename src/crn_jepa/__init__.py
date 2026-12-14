"""Public CRN-JEPA contracts.

The authoritative Phase-0 execution API is handle-aware:
ExecutionOccurrence -> ExecutionSession -> ExecutionBackend.
"""

from .execution import (
    ExecutedStep,
    ExecutionBackend,
    ExecutionOccurrence,
    ExecutionSession,
)
from .model_inputs import EventView, MoveView, event_to_view
from .schema import (
    Context,
    Domain,
    ElectronEvent,
    ElectronMove,
    EventDirection,
    EvidenceKind,
    ReactionState,
    Species,
    SpeciesInstance,
)

__all__ = [
    "Context",
    "Domain",
    "ElectronEvent",
    "ElectronMove",
    "EventDirection",
    "EvidenceKind",
    "ReactionState",
    "Species",
    "SpeciesInstance",
    "ExecutionOccurrence",
    "ExecutedStep",
    "ExecutionSession",
    "ExecutionBackend",
    "MoveView",
    "EventView",
    "event_to_view",
]
