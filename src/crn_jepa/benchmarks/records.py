"""Typed benchmark examples."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalExample:
    example_id: str
    positive_id: str
    ranked_candidate_ids: tuple[str, ...]
    horizon: int


@dataclass(frozen=True)
class ReachabilityExample:
    example_id: str
    probability: float
    label: bool
    horizon: int


@dataclass(frozen=True)
class RankingCase:
    case_id: str
    item_ids: tuple[str, ...]
    predicted_scores: tuple[float, ...]
    relevance: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.item_ids)
        if n == 0:
            raise ValueError("ranking case must contain at least one item")
        if len(self.predicted_scores) != n or len(self.relevance) != n:
            raise ValueError("ranking arrays must have the same length")
