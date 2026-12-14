"""Model-facing interfaces for CRN-JEPA.

The repository deliberately avoids choosing a neural architecture before the
data and benchmark contracts are frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from .schema import ElectronEvent, ReactionState

Latent = Any


class WorldEncoder(Protocol):
    def encode_state(self, state: ReactionState) -> Latent:
        ...


class EventEncoder(Protocol):
    def encode_event(self, event: ElectronEvent) -> Latent:
        ...


class FuturePredictor(Protocol):
    def predict_future(
        self,
        state_latent: Latent,
        event_latents: Sequence[Latent],
        *,
        horizon: int,
    ) -> Latent:
        ...


@dataclass(frozen=True)
class BranchScore:
    event_id: str
    reachability: float
    uncertainty: float | None = None
    metadata: dict[str, Any] | None = None


class Planner(Protocol):
    def rank_events(
        self,
        state: ReactionState,
        candidates: Sequence[ElectronEvent],
        *,
        goal: ReactionState | None = None,
    ) -> Sequence[BranchScore]:
        ...
