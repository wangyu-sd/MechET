"""Task/query-layer actions that are intentionally outside the chemical CRN.

A product-only retrosynthesis planner may need to introduce a candidate
precursor/reagent or terminate a search. Those are control actions, not
elementary chemical hyperedges.

CRN-JEPA models ElectronEvent dynamics. A task planner may combine those events
with the control actions defined here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .schema import ElectronEvent


class TaskActionKind(str, Enum):
    CHEMICAL_EVENT = "chemical_event"
    INTRODUCE_SPECIES = "introduce_species"
    FINISH = "finish"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class TaskAction:
    action_id: str
    kind: TaskActionKind
    event: ElectronEvent | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.action_id:
            raise ValueError("action_id must be non-empty")
        if self.kind is TaskActionKind.CHEMICAL_EVENT and self.event is None:
            raise ValueError("chemical_event action requires ElectronEvent")
        if self.kind is not TaskActionKind.CHEMICAL_EVENT and self.event is not None:
            raise ValueError("control action must not carry ElectronEvent")


def chemical_action(event: ElectronEvent) -> TaskAction:
    return TaskAction(
        action_id=event.event_id,
        kind=TaskActionKind.CHEMICAL_EVENT,
        event=event,
    )
