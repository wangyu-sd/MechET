"""Composable Phase-0 CRN-JEPA world model."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from ..chemistry.graph_features import StateGraphFeatures
from ..model_inputs import EventView
from ..schema import ElectronEvent
from .event_encoder import ElectronEventEncoder, EventSequenceEncoder
from .graph_encoder import GraphStateEncoder
from .jepa import LatentFuturePredictor


class EventPolicyHead(nn.Module):
    """Score candidate elementary events from the current canonical state."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim),
            nn.SiLU(),
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 1),
        )

    def forward(
        self,
        state: torch.Tensor,
        event: torch.Tensor,
    ) -> torch.Tensor:
        return self.net(
            torch.cat((state, event, state * event), dim=-1)
        ).squeeze(-1)


class ReachabilityHead(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim),
            nn.SiLU(),
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 1),
        )

    def forward(
        self,
        current: torch.Tensor,
        predicted_future: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        return self.net(
            torch.cat((current, predicted_future, goal), dim=-1)
        ).squeeze(-1)


class ScalarReachabilityCritic(nn.Module):
    """Direct state/action/goal value control without a JEPA prediction."""

    def __init__(self, latent_dim: int, max_horizon: int) -> None:
        super().__init__()
        self.max_horizon = max_horizon
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 3 + 1, latent_dim),
            nn.SiLU(),
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 1),
        )

    def forward(
        self,
        current: torch.Tensor,
        event: torch.Tensor,
        goal: torch.Tensor,
        horizon: torch.Tensor,
    ) -> torch.Tensor:
        normalized_horizon = (
            horizon.float().unsqueeze(-1) / self.max_horizon
        )
        return self.net(
            torch.cat((current, event, goal, normalized_horizon), dim=-1)
        ).squeeze(-1)


class CRNJEPA(nn.Module):
    """Shared policy + future model used by matched Phase-0 conditions."""

    def __init__(
        self,
        hidden_dim: int = 256,
        max_horizon: int = 8,
        predictor_conditioning: str = "first_action",
    ) -> None:
        super().__init__()
        self.set_predictor_conditioning(predictor_conditioning)
        self.state_encoder = GraphStateEncoder(hidden_dim=hidden_dim)
        self.event_encoder = ElectronEventEncoder(hidden_dim=hidden_dim)
        self.event_sequence_encoder = EventSequenceEncoder(hidden_dim=hidden_dim)
        self.policy_head = EventPolicyHead(hidden_dim)
        self.future_predictor = LatentFuturePredictor(
            latent_dim=hidden_dim,
            event_dim=hidden_dim,
            hidden_dim=hidden_dim * 2,
            max_horizon=max_horizon,
        )
        self.reachability_head = ReachabilityHead(hidden_dim)
        self.scalar_critic = ScalarReachabilityCritic(hidden_dim, max_horizon)

    def set_predictor_conditioning(self, value: str) -> None:
        if value not in {"first_action", "sequence_jepa"}:
            raise ValueError(f"unknown predictor conditioning: {value}")
        self.predictor_conditioning = value

    def _validate_future_inputs(
        self,
        event_sequences: Sequence[Sequence[ElectronEvent | EventView]],
        horizons: torch.Tensor,
    ) -> None:
        if horizons.ndim != 1 or len(event_sequences) != horizons.numel():
            raise ValueError("event sequence batch and horizons must match")
        for events, horizon in zip(event_sequences, horizons.detach().cpu().tolist()):
            if self.predictor_conditioning == "first_action":
                if len(events) != 1:
                    raise ValueError("first_action conditioning requires exactly one event")
            elif len(events) != int(horizon):
                raise ValueError("sequence_jepa requires one event per horizon step")

    def encode_event_sequences(
        self,
        event_sequences: Sequence[Sequence[ElectronEvent | EventView]],
    ) -> torch.Tensor:
        if not event_sequences:
            raise ValueError("event sequence batch must be non-empty")
        lengths = [len(events) for events in event_sequences]
        if any(length < 1 for length in lengths):
            raise ValueError("event sequences must be non-empty")
        flat_events = [
            event
            for events in event_sequences
            for event in events
        ]
        encoded = self.event_encoder(flat_events)
        sequences = torch.split(encoded, lengths, dim=0)
        return self.event_sequence_encoder(sequences)

    def score_state_event_pairs(
        self,
        state_graphs: Sequence[StateGraphFeatures],
        events: Sequence[ElectronEvent | EventView],
    ) -> torch.Tensor:
        if len(state_graphs) != len(events):
            raise ValueError("state/event pair lengths must match")
        state = self.state_encoder(state_graphs)
        event = self.event_encoder(events)
        return self.policy_head(state, event)

    def score_event_group(
        self,
        state_graph: StateGraphFeatures,
        candidates: Sequence[ElectronEvent | EventView],
    ) -> torch.Tensor:
        return self.score_event_groups(
            [state_graph],
            [candidates],
        )[0]

    def score_event_groups(
        self,
        state_graphs: Sequence[StateGraphFeatures],
        candidate_groups: Sequence[Sequence[ElectronEvent | EventView]],
    ) -> tuple[torch.Tensor, ...]:
        """Score variable-length candidate groups with one packed state pass."""
        if len(state_graphs) != len(candidate_groups):
            raise ValueError("state/candidate group lengths must match")
        if not state_graphs:
            raise ValueError("candidate group batch must be non-empty")
        lengths = [len(group) for group in candidate_groups]
        if any(length < 1 for length in lengths):
            raise ValueError("candidate groups must be non-empty")

        state_latents = self.state_encoder(state_graphs)
        flat_events = [
            event
            for group in candidate_groups
            for event in group
        ]
        event_latents = self.event_encoder(flat_events)
        owner = torch.repeat_interleave(
            torch.arange(
                len(lengths),
                device=state_latents.device,
                dtype=torch.long,
            ),
            torch.tensor(
                lengths,
                device=state_latents.device,
                dtype=torch.long,
            ),
        )
        expanded_states = state_latents[owner]
        logits = self.policy_head(expanded_states, event_latents)
        return tuple(torch.split(logits, lengths, dim=0))

    def predict_future(
        self,
        current_graphs: Sequence[StateGraphFeatures],
        event_sequences: Sequence[Sequence[ElectronEvent | EventView]],
        horizons: torch.Tensor,
    ) -> torch.Tensor:
        if len(current_graphs) != len(event_sequences):
            raise ValueError("current/event sequence batch lengths must match")
        self._validate_future_inputs(event_sequences, horizons)
        current = self.state_encoder(current_graphs)
        action_path = self.encode_event_sequences(event_sequences)
        return self.future_predictor(current, action_path, horizons)

    def score_reachability(
        self,
        current_graphs: Sequence[StateGraphFeatures],
        event_sequences: Sequence[Sequence[ElectronEvent | EventView]],
        goal_graphs: Sequence[StateGraphFeatures],
        horizons: torch.Tensor,
    ) -> torch.Tensor:
        if len(current_graphs) != len(goal_graphs):
            raise ValueError("current/goal batch lengths must match")
        if len(current_graphs) != len(event_sequences):
            raise ValueError("current/event sequence batch lengths must match")
        self._validate_future_inputs(event_sequences, horizons)
        current = self.state_encoder(current_graphs)
        goal = self.state_encoder(goal_graphs)
        path = self.encode_event_sequences(event_sequences)
        predicted = self.future_predictor(current, path, horizons)
        return self.reachability_head(current, predicted, goal)

    def score_scalar_reachability(
        self,
        current_graphs: Sequence[StateGraphFeatures],
        events: Sequence[ElectronEvent | EventView],
        goal_graphs: Sequence[StateGraphFeatures],
        horizons: torch.Tensor,
    ) -> torch.Tensor:
        if not (
            len(current_graphs)
            == len(events)
            == len(goal_graphs)
            == horizons.numel()
        ):
            raise ValueError("scalar critic batch lengths must match")
        current = self.state_encoder(current_graphs)
        event = self.event_encoder(events)
        goal = self.state_encoder(goal_graphs)
        return self.scalar_critic(current, event, goal, horizons)
