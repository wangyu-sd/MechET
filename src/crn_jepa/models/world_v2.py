"""Phase-2 world model with decoupled policy/world spaces."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Sequence

import torch
from torch import nn

from ..chemistry.graph_features import StateGraphFeatures
from ..model_inputs import EventView
from ..schema import ElectronEvent
from .event_encoder import ElectronEventEncoder
from .graph_encoder import GraphStateEncoder
from .jepa import LatentFuturePredictor
from .structured_proposer import StructuredEventProposer
from .world_model import EventPolicyHead, ReachabilityHead


class WorldProjection(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class EMAWorldEncoder(nn.Module):
    """EMA target over state encoder + world projection, not policy head."""

    def __init__(
        self,
        model: "CRNWorldV2",
        momentum: float = 0.996,
    ) -> None:
        super().__init__()
        self.state_encoder = deepcopy(model.state_encoder)
        self.world_projector = deepcopy(model.world_projector)
        self.momentum = float(momentum)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: "CRNWorldV2") -> None:
        for target, source in zip(
            self.state_encoder.parameters(),
            model.state_encoder.parameters(),
        ):
            target.data.mul_(self.momentum).add_(
                source.data,
                alpha=1.0 - self.momentum,
            )
        for target, source in zip(
            self.world_projector.parameters(),
            model.world_projector.parameters(),
        ):
            target.data.mul_(self.momentum).add_(
                source.data,
                alpha=1.0 - self.momentum,
            )

    @torch.no_grad()
    def forward(
        self,
        graphs: Sequence[StateGraphFeatures],
    ) -> torch.Tensor:
        return self.world_projector(self.state_encoder(graphs))


class CRNWorldV2(nn.Module):
    """First-action world model plus structured event proposal heads."""

    def __init__(
        self,
        hidden_dim: int = 256,
        max_horizon: int = 8,
        max_event_moves: int = 5,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_horizon = max_horizon
        self.state_encoder = GraphStateEncoder(hidden_dim=hidden_dim)
        self.event_encoder = ElectronEventEncoder(hidden_dim=hidden_dim)
        self.policy_head = EventPolicyHead(hidden_dim)
        self.world_projector = WorldProjection(hidden_dim)
        self.future_predictor = LatentFuturePredictor(
            latent_dim=hidden_dim,
            event_dim=hidden_dim,
            hidden_dim=hidden_dim * 2,
            max_horizon=max_horizon,
        )
        self.reachability_head = ReachabilityHead(hidden_dim)
        self.structured_proposer = StructuredEventProposer(
            hidden_dim=hidden_dim,
            max_moves=max_event_moves,
        )

    def load_phase1_backbone(self, phase1_model: nn.Module) -> None:
        self.state_encoder.load_state_dict(phase1_model.state_encoder.state_dict())
        self.event_encoder.load_state_dict(phase1_model.event_encoder.state_dict())
        self.policy_head.load_state_dict(phase1_model.policy_head.state_dict())

    def encode_policy_states(
        self,
        graphs: Sequence[StateGraphFeatures],
    ) -> torch.Tensor:
        return self.state_encoder(graphs)

    def encode_world_states(
        self,
        graphs: Sequence[StateGraphFeatures],
    ) -> torch.Tensor:
        return self.world_projector(self.state_encoder(graphs))

    def score_event_groups(
        self,
        state_graphs: Sequence[StateGraphFeatures],
        candidate_groups: Sequence[Sequence[ElectronEvent | EventView]],
    ) -> tuple[torch.Tensor, ...]:
        lengths = [len(group) for group in candidate_groups]
        if len(state_graphs) != len(lengths) or any(length < 1 for length in lengths):
            raise ValueError("invalid state/candidate group batch")
        state_latents = self.encode_policy_states(state_graphs)
        flat = [event for group in candidate_groups for event in group]
        event_latents = self.event_encoder(flat)
        owner = torch.repeat_interleave(
            torch.arange(len(lengths), device=state_latents.device),
            torch.tensor(lengths, device=state_latents.device),
        )
        expanded = state_latents[owner]
        logits = self.policy_head(
            expanded,
            event_latents,
        )
        return tuple(torch.split(logits, lengths, dim=0))

    def predict_future_first_action(
        self,
        current_graphs: Sequence[StateGraphFeatures],
        first_events: Sequence[ElectronEvent | EventView],
        horizons: torch.Tensor,
    ) -> torch.Tensor:
        if not (
            len(current_graphs) == len(first_events) == horizons.numel()
        ):
            raise ValueError("first-action future batch lengths must match")
        current = self.encode_world_states(current_graphs)
        event = self.event_encoder(first_events)
        return self.future_predictor(current, event, horizons)

    def score_reachability(
        self,
        current_graphs: Sequence[StateGraphFeatures],
        first_events: Sequence[ElectronEvent | EventView],
        goal_graphs: Sequence[StateGraphFeatures],
        horizons: torch.Tensor,
    ) -> torch.Tensor:
        if not (
            len(current_graphs)
            == len(first_events)
            == len(goal_graphs)
            == horizons.numel()
        ):
            raise ValueError("reachability batch lengths must match")
        current = self.encode_world_states(current_graphs)
        future = self.predict_future_first_action(
            current_graphs,
            first_events,
            horizons,
        )
        goal = self.encode_world_states(goal_graphs)
        return self.reachability_head(current, future, goal)

    def proposer_state_latent(
        self,
        graph: StateGraphFeatures,
    ) -> torch.Tensor:
        return self.encode_policy_states([graph])[0]

    def proposer_primitive_latents(
        self,
        primitives: Sequence[ElectronEvent | EventView],
    ) -> torch.Tensor:
        return self.event_encoder(primitives)


def load_world_v2_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str,
) -> tuple[CRNWorldV2, dict]:
    payload = torch.load(path, map_location=device)
    model = CRNWorldV2(
        hidden_dim=int(payload["hidden_dim"]),
        max_horizon=int(payload.get("max_horizon", 8)),
        max_event_moves=int(payload.get("max_event_moves", 5)),
    ).to(device)
    model.load_state_dict(payload["model"])
    return model, payload
