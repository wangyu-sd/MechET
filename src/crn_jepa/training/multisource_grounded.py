"""Source-neutral observation contract for PR12 R1-P1."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
from ..schema import EventDirection

@dataclass(frozen=True)
class SourceNeutralGroundedExample:
    example_id: str
    source_family: str
    direction: str
    current_mapped_smiles: str
    raw_moves: tuple[Mapping[str, Any], ...]
    event_depth: int
    remaining_budget: int

    def __post_init__(self):
        EventDirection(self.direction)
        if not self.example_id or not self.source_family:
            raise ValueError("example and source identifiers are required")
        if not self.current_mapped_smiles or not self.raw_moves:
            raise ValueError("current chemistry and event supervision are required")
        if self.event_depth < 0 or self.remaining_budget < 1:
            raise ValueError("invalid runtime budget features")

    def model_view(self):
        return {
            "current_mapped_smiles": self.current_mapped_smiles,
            "direction": self.direction,
            "event_depth": self.event_depth,
            "remaining_budget": self.remaining_budget,
        }
