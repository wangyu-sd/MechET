"""Direction-aware full-corpus CRN-JEPA with three latent key-state queries."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
from torch import nn

from ..grounded_actions import GroundedContainer, GroundedMove
from .directional_grounded_event_policy import DirectionalGroundedElectronFlowPolicy
from .grounded_event_policy import _KIND_TO_INDEX
from .grounded_graph import GroundedGraph
from .pr18_full_corpus_objectives import teacher_forced_from_tokens
from .pr18_graph_transformer import PackedGroundedGraphTransformer


_DIRECTION_INDEX = {"chemical_forward": 0, "retrosynthetic_inverse": 1}


class _FullCorpusPolicy(DirectionalGroundedElectronFlowPolicy):
    """Preserve the grounded decoder while dropping path-length inputs."""

    def __init__(self, *, hidden_dim: int, graph_layers: int,
                 num_heads: int, dropout: float) -> None:
        super().__init__(hidden_dim=hidden_dim, num_graph_layers=1,
                         dropout=dropout, max_event_moves=6)
        self.graph_encoder = PackedGroundedGraphTransformer(
            hidden_dim=hidden_dim, num_layers=graph_layers,
            num_heads=num_heads, dropout=dropout)

    def encode_containers(self, nodes: torch.Tensor,
                          atom_maps: Sequence[int],
                          containers: Sequence[GroundedContainer]
                          ) -> torch.Tensor:
        if not containers:
            return nodes.new_zeros((0, self.hidden_dim))
        positions = {int(value): index for index, value in enumerate(atom_maps)}
        left_indices, right_indices, has_right, kinds = [], [], [], []
        for container in containers:
            missing = set(container.atom_maps) - positions.keys()
            if missing:
                raise ValueError(f"container maps absent from graph: {sorted(missing)}")
            left = positions[container.atom_maps[0]]
            right = (positions[container.atom_maps[1]]
                     if len(container.atom_maps) == 2 else left)
            left_indices.append(left)
            right_indices.append(right)
            has_right.append(len(container.atom_maps) == 2)
            kinds.append(_KIND_TO_INDEX[container.kind])
        device = nodes.device
        left = nodes[torch.tensor(left_indices, device=device)]
        right = nodes[torch.tensor(right_indices, device=device)]
        right = right * torch.tensor(has_right, device=device).unsqueeze(-1)
        kind = self.container_kind(torch.tensor(kinds, device=device))
        return self.container_encoder(torch.cat((
            left + right, torch.abs(left - right), kind), dim=-1))

    def direction_context(self, pooled: torch.Tensor, direction: str
                          ) -> torch.Tensor:
        if direction not in _DIRECTION_INDEX:
            raise ValueError("full-corpus direction is not authenticated")
        index = torch.tensor(_DIRECTION_INDEX[direction], dtype=torch.long,
                             device=pooled.device)
        return self.direction_fusion(torch.cat(
            (pooled, self.direction_embedding(index)), dim=-1))

    def encode_directional_observation(self, graph: GroundedGraph, *,
                                       event_depth: int,
                                       remaining_budget: int,
                                       direction: str):
        nodes, pooled = self.graph_encoder(graph)
        context = self.direction_context(pooled, direction)
        return nodes, context, torch.tanh(self.prefix_init(context))


class DirectionalCRNPretrainFull(nn.Module):
    """Student sees current state, first event, direction and fixed queries."""

    def __init__(self, *, hidden_dim: int = 768, graph_layers: int = 12,
                 num_heads: int = 12, dropout: float = 0.1) -> None:
        super().__init__()
        self.policy = _FullCorpusPolicy(
            hidden_dim=hidden_dim, graph_layers=graph_layers,
            num_heads=num_heads, dropout=dropout)
        self.target_encoder = copy.deepcopy(self.policy.graph_encoder)
        self.target_encoder.requires_grad_(False)
        self.target_encoder.eval()
        self.transition_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.SiLU(),
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim))
        self.horizon_queries = nn.Embedding(3, hidden_dim)
        self.future_head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.SiLU(),
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim))

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def predict_packed(self, graphs: Sequence[GroundedGraph],
                       first_events: Sequence[Sequence[GroundedMove]],
                       directions: Sequence[str]) -> dict[str, torch.Tensor | tuple]:
        if (not graphs or len(graphs) != len(first_events)
                or len(graphs) != len(directions)):
            raise ValueError("student input batch shape invalid")
        nodes, pooled = self.policy.graph_encoder.forward_packed(tuple(graphs))
        contexts = []
        actions = []
        for index, (graph, moves, direction) in enumerate(
                zip(graphs, first_events, directions, strict=True)):
            if (not 1 <= len(moves) <= 6
                    or any(not isinstance(move, GroundedMove) for move in moves)):
                raise ValueError("student requires one grounded first event")
            context = self.policy.direction_context(pooled[index], direction)
            source = self.policy.encode_containers(
                nodes[index], graph.atom_maps, [move.source for move in moves])
            sink = self.policy.encode_containers(
                nodes[index], graph.atom_maps, [move.sink for move in moves])
            encoded = torch.stack([
                self.policy.encode_move(left, right)
                for left, right in zip(source, sink, strict=True)])
            contexts.append(context)
            actions.append(encoded.mean(dim=0))
        context = torch.stack(contexts)
        action = torch.stack(actions)
        transition = self.transition_head(torch.cat((context, action), dim=-1))
        batch = len(graphs)
        queries = self.horizon_queries.weight.unsqueeze(0).expand(batch, -1, -1)
        future = self.future_head(torch.cat((
            context.unsqueeze(1).expand(-1, 3, -1),
            action.unsqueeze(1).expand(-1, 3, -1), queries), dim=-1))
        return {"atom_tokens": nodes, "state_token": pooled,
                "contexts": context, "action_token": action,
                "transition": transition, "future": future}

    def forward(self, graphs: Sequence[GroundedGraph],
                first_events: Sequence[Sequence[GroundedMove]],
                inventories: Sequence, directions: Sequence[str]) -> dict:
        if len(inventories) != len(graphs):
            raise ValueError("grounded inventory batch size mismatch")
        prediction = self.predict_packed(graphs, first_events, directions)
        action_losses = []
        for graph, inventory, event, nodes, context in zip(
                graphs, inventories, first_events,
                prediction["atom_tokens"], prediction["contexts"],
                strict=True):
            prefix = torch.tanh(self.policy.prefix_init(context))
            action_losses.append(teacher_forced_from_tokens(
                self.policy, graph, inventory, event, nodes, context, prefix))
        prediction["action_losses"] = tuple(action_losses)
        return prediction

    @torch.no_grad()
    def encode_targets_packed(self, graphs: Sequence[GroundedGraph]
                              ) -> torch.Tensor:
        return self.target_encoder.forward_packed(tuple(graphs))[1]

    @torch.no_grad()
    def update_target_encoder(self, *, decay: float) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        for target, online in zip(self.target_encoder.parameters(),
                                  self.policy.graph_encoder.parameters(),
                                  strict=True):
            target.lerp_(online.detach(), 1 - decay)
