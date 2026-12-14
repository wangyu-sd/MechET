"""Successor-conditioned 256-wide world model and directed future target."""

from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
from torch import nn

from ..chemistry.graph_features import StateGraphFeatures
from ..v4_subgraph_data import FutureSubgraphFeatures
from .graph_encoder import GraphStateEncoder


WORLD_WIDTH = 256
ACTION_WIDTH = 338
CONDITIONS = frozenset({
    "successor_action", "successor_only", "current_action", "combined",
})


class _DirectedMessageLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, nodes: torch.Tensor, sources: torch.Tensor,
        destinations: torch.Tensor, depths: torch.Tensor,
    ) -> torch.Tensor:
        aggregate = torch.zeros_like(nodes)
        if sources.numel():
            messages = self.message(torch.cat((
                nodes[sources], nodes[destinations],
                depths[sources], depths[destinations],
            ), dim=-1))
            aggregate.index_add_(0, destinations, messages)
        return self.norm(
            nodes + self.update(torch.cat((nodes, aggregate), dim=-1))
        )


class DirectedFutureEncoder(nn.Module):
    """Order-invariant state/edge readout preserving direction and multiplicity."""

    def __init__(self, hidden_dim: int = WORLD_WIDTH) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth_embedding = nn.Embedding(16, hidden_dim)
        self.layers = nn.ModuleList(
            _DirectedMessageLayer(hidden_dim) for _ in range(2)
        )
        self.edge_readout = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim), nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self, state_vectors: torch.Tensor,
        graph: FutureSubgraphFeatures,
    ) -> torch.Tensor:
        count = len(graph.node_graphs)
        if (
            state_vectors.ndim != 2 or state_vectors.shape != (count, self.hidden_dim)
            or len(graph.depths) != count or count == 0
            or not 0 <= graph.successor_index < count
            or not torch.isfinite(state_vectors).all()
            or any(depth < 0 or depth >= 16 for depth in graph.depths)
            or any(len(edge) != 2 or min(edge) < 0 or max(edge) >= count
                   for edge in graph.edge_index)
        ):
            raise ValueError("invalid directed future graph features")
        device = state_vectors.device
        depth = self.depth_embedding(torch.tensor(
            graph.depths, dtype=torch.long, device=device,
        ))
        nodes = state_vectors + depth
        if graph.edge_index:
            endpoints = torch.tensor(graph.edge_index, dtype=torch.long, device=device)
            sources, destinations = endpoints[:, 0], endpoints[:, 1]
        else:
            sources = torch.empty((0,), dtype=torch.long, device=device)
            destinations = torch.empty((0,), dtype=torch.long, device=device)
        for layer in self.layers:
            nodes = layer(nodes, sources, destinations, depth)
        if sources.numel():
            edge_vectors = self.edge_readout(torch.cat((
                nodes[sources], nodes[destinations],
                depth[sources], depth[destinations],
            ), dim=-1))
            edge_sum = edge_vectors.sum(dim=0)
        else:
            edge_sum = nodes.new_zeros((self.hidden_dim,))
        return self.readout(torch.cat((
            nodes[graph.successor_index], nodes.mean(dim=0), edge_sum,
        ), dim=-1))


def _encode_subgraphs(
    state_encoder: GraphStateEncoder,
    target_encoder: DirectedFutureEncoder,
    subgraphs: Sequence[FutureSubgraphFeatures],
) -> torch.Tensor:
    if not subgraphs or any(not graph.node_graphs for graph in subgraphs):
        raise ValueError("target encoder requires nonempty future graphs")
    sizes = [len(graph.node_graphs) for graph in subgraphs]
    states = [state for graph in subgraphs for state in graph.node_graphs]
    vectors = state_encoder(states)
    chunks = torch.split(vectors, sizes, dim=0)
    return torch.stack([
        target_encoder(values, graph)
        for values, graph in zip(chunks, subgraphs)
    ], dim=0)


class V4SubgraphWorld(nn.Module):
    """Predict a future topology token from accepted successor and action."""

    def __init__(self, *, hidden_dim: int = WORLD_WIDTH) -> None:
        super().__init__()
        if hidden_dim != WORLD_WIDTH:
            raise ValueError("V4C2 world width is frozen at 256")
        self.hidden_dim = hidden_dim
        self.state_encoder = GraphStateEncoder(
            hidden_dim=hidden_dim, num_layers=3, dropout=0.0,
        )
        self.action_projector = nn.Sequential(
            nn.Linear(ACTION_WIDTH, hidden_dim), nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.horizon_embedding = nn.Embedding(9, hidden_dim)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2), nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim),
        )
        self.target_encoder = DirectedFutureEncoder(hidden_dim)

    def predict(
        self,
        successor_graphs: Sequence[StateGraphFeatures],
        action_tokens: torch.Tensor,
        horizons: torch.Tensor,
        *,
        current_graphs: Sequence[StateGraphFeatures] | None = None,
        condition: str = "successor_action",
    ) -> torch.Tensor:
        if condition not in CONDITIONS:
            raise ValueError("unknown V4C2 predictor condition")
        count = len(successor_graphs)
        if (
            count == 0 or action_tokens.shape != (count, ACTION_WIDTH)
            or horizons.shape != (count,) or not action_tokens.is_floating_point()
            or not torch.isfinite(action_tokens).all()
            or horizons.dtype not in (torch.int32, torch.int64)
            or (horizons < 1).any() or (horizons > 8).any()
        ):
            raise ValueError("invalid successor/action/horizon batch")
        uses_current = condition in {"current_action", "combined"}
        uses_successor = condition in {"successor_action", "successor_only", "combined"}
        uses_action = condition != "successor_only"
        if uses_current and (current_graphs is None or len(current_graphs) != count):
            raise ValueError("current-state graphs required for condition")
        zero = self.action_projector[0].weight.new_zeros((count, self.hidden_dim))
        successor = self.state_encoder(successor_graphs) if uses_successor else zero
        current = self.state_encoder(current_graphs) if uses_current else zero
        action = self.action_projector(action_tokens) if uses_action else zero
        horizon = self.horizon_embedding(horizons)
        return self.predictor(torch.cat((
            successor, current, action, horizon,
        ), dim=-1))

    def encode_targets(
        self, subgraphs: Sequence[FutureSubgraphFeatures],
    ) -> torch.Tensor:
        return _encode_subgraphs(
            self.state_encoder, self.target_encoder, subgraphs,
        )


class EMAV4SubgraphTarget(nn.Module):
    """Detached EMA target over chemistry and directed-subgraph encoders."""

    def __init__(
        self, model: V4SubgraphWorld, *, momentum: float = 0.996,
    ) -> None:
        super().__init__()
        if not 0.0 <= momentum < 1.0:
            raise ValueError("EMA momentum must be in [0, 1)")
        self.state_encoder = deepcopy(model.state_encoder)
        self.target_encoder = deepcopy(model.target_encoder)
        self.momentum = momentum
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def update(self, model: V4SubgraphWorld) -> None:
        for target_module, source_module in (
            (self.state_encoder, model.state_encoder),
            (self.target_encoder, model.target_encoder),
        ):
            for target, source in zip(
                target_module.parameters(), source_module.parameters(),
            ):
                target.mul_(self.momentum).add_(
                    source, alpha=1.0 - self.momentum,
                )

    @torch.no_grad()
    def encode_targets(
        self, subgraphs: Sequence[FutureSubgraphFeatures],
    ) -> torch.Tensor:
        return _encode_subgraphs(
            self.state_encoder, self.target_encoder, subgraphs,
        )
