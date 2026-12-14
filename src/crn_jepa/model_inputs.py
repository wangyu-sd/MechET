"""Leakage-safe model views derived from executable chemical records.

EventView contains only information available at proposal time and explicitly
allowed by the frozen feature schema. It excludes target state, executor result,
evidence/source provenance, raw private handles and consumed/produced outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .schema import ElectronEvent, ElectronMove, EventDirection


@dataclass(frozen=True)
class MoveView:
    move_type: str
    electron_delta: int = 0
    charge_delta: int = 0
    radical_delta: int = 0
    source_site_code: int | None = None
    sink_site_code: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "move_type": self.move_type,
            "electron_delta": self.electron_delta,
            "charge_delta": self.charge_delta,
            "radical_delta": self.radical_delta,
            "source_site_code": self.source_site_code,
            "sink_site_code": self.sink_site_code,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MoveView":
        return cls(
            move_type=str(data["move_type"]),
            electron_delta=int(data.get("electron_delta") or 0),
            charge_delta=int(data.get("charge_delta") or 0),
            radical_delta=int(data.get("radical_delta") or 0),
            source_site_code=(
                int(data["source_site_code"])
                if data.get("source_site_code") is not None
                else None
            ),
            sink_site_code=(
                int(data["sink_site_code"])
                if data.get("sink_site_code") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class EventView:
    event_id: str
    event_family: str
    direction: EventDirection
    moves: tuple[MoveView, ...]

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must be non-empty")
        if not self.moves:
            raise ValueError("EventView requires at least one move")

    def semantic_key(self) -> tuple:
        """Model-visible event identity excluding opaque audit event_id."""
        return (
            self.event_family,
            self.direction.value,
            tuple(
                (
                    move.move_type,
                    move.electron_delta,
                    move.charge_delta,
                    move.radical_delta,
                    move.source_site_code,
                    move.sink_site_code,
                )
                for move in self.moves
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_family": self.event_family,
            "direction": self.direction.value,
            "moves": [move.to_dict() for move in self.moves],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EventView":
        return cls(
            event_id=str(data["event_id"]),
            event_family=str(data.get("event_family") or "unknown"),
            direction=EventDirection(
                data.get("direction", EventDirection.DOMAIN_NATIVE.value)
            ),
            moves=tuple(
                MoveView.from_dict(item)
                for item in data.get("moves") or ()
            ),
        )


def move_to_view(move: ElectronMove) -> MoveView:
    return MoveView(
        move_type=move.move_type,
        electron_delta=int(move.electron_delta),
        charge_delta=int(move.charge_delta),
        radical_delta=int(move.radical_delta),
        source_site_code=move.source_site_code,
        sink_site_code=move.sink_site_code,
    )


def event_to_view(event: ElectronEvent | EventView) -> EventView:
    if isinstance(event, EventView):
        return event
    return EventView(
        event_id=event.event_id,
        event_family=event.event_family,
        direction=event.direction,
        moves=tuple(move_to_view(move) for move in event.moves),
    )
