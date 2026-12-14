"""Endpoint/context evidence records for non-mechanistic reaction sources."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..schema import EvidenceKind


@dataclass(frozen=True)
class EndpointRecord:
    endpoint_id: str
    source_dataset: str
    source_record_id: str
    split: str
    start_state_id: str
    end_state_id: str
    evidence: EvidenceKind
    outcomes: Mapping[str, Any]
    metadata: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint_id": self.endpoint_id,
            "source_dataset": self.source_dataset,
            "source_record_id": self.source_record_id,
            "split": self.split,
            "start_state_id": self.start_state_id,
            "end_state_id": self.end_state_id,
            "evidence": self.evidence.value,
            "outcomes": dict(self.outcomes),
            "metadata": dict(self.metadata),
        }
