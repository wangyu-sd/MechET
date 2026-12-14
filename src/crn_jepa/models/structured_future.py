"""Structured multi-token future representation for PR12 R4.

This module implements the frozen MT0 contract without opening validation or
locked test.  A future is represented by 17 role-aware tokens:

0. successor;
1..15. unordered branch/state slots;
16. directed-topology token.

The target encoder never pools all future states into a single global vector.
Branch comparison uses exact minimum-cost assignment implemented locally with
the Hungarian algorithm, so no SciPy dependency is introduced.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from ..chemistry.graph_features import StateGraphFeatures
from ..v4_subgraph_data import FutureSubgraphFeatures
from ..v5_graph_sensitive_future_descriptor import state_visible_signature
from .graph_encoder import GraphStateEncoder
from .v4_subgraph_world import ACTION_WIDTH, WORLD_WIDTH


MAX_STATE_NODES = 16
BRANCH_SLOTS = 15
STRUCTURED_SLOTS = 17
TOPOLOGY_SLOT = 16


@dataclass(frozen=True)
class StructuredFutureTokens:
    """One padded structured-future target."""

    tokens: torch.Tensor
    branch_active: torch.Tensor

    def validate(self, hidden_dim: int = WORLD_WIDTH) -> None:
        if (
            self.tokens.shape != (STRUCTURED_SLOTS, hidden_dim)
            or self.branch_active.shape != (BRANCH_SLOTS,)
            or self.branch_active.dtype != torch.bool
            or not torch.isfinite(self.tokens).all()
        ):
            raise ValueError("invalid structured future tokens")


def _hash_anchor(token, *, width: int = WORLD_WIDTH) -> torch.Tensor:
    payload = json.dumps(
        token, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    values: list[float] = []
    counter = 0
    while len(values) < width:
        block = sha256(payload + counter.to_bytes(4, "big")).digest()
        for byte in block:
            for bit in range(8):
                values.append(1.0 if (byte >> bit) & 1 else -1.0)
                if len(values) == width:
                    break
            if len(values) == width:
                break
        counter += 1
    vector = torch.tensor(values, dtype=torch.float32)
    return vector / torch.linalg.vector_norm(vector)


_NULL_ANCHOR = _hash_anchor(("pr12", "structured_future", "null", 1))


def fixed_structured_anchors(
    future: FutureSubgraphFeatures,
) -> StructuredFutureTokens:
    """Build ID-free stationary anchors from model-visible chemistry/topology."""
    nodes = future.node_graphs
    count = len(nodes)
    if (
        count == 0 or count > MAX_STATE_NODES
        or len(future.depths) != count
        or not 0 <= future.successor_index < count
        or future.depths[future.successor_index] != 0
        or any(depth < 0 or depth >= 16 for depth in future.depths)
        or any(
            len(edge) != 2 or min(edge) < 0 or max(edge) >= count
            for edge in future.edge_index
        )
    ):
        raise ValueError("future violates frozen PR12 structured-target bounds")

    signatures = tuple(state_visible_signature(graph) for graph in nodes)
    successor = future.successor_index
    successor_anchor = _hash_anchor((
        "state", signatures[successor], int(future.depths[successor]), "successor",
    ))

    branches = [
        _hash_anchor(("state", signatures[index], int(future.depths[index]), "branch"))
        for index in range(count) if index != successor
    ]
    active = torch.zeros(BRANCH_SLOTS, dtype=torch.bool)
    active[:len(branches)] = True
    branch_tokens = branches + [_NULL_ANCHOR] * (BRANCH_SLOTS - len(branches))

    edge_tokens = sorted(
        (
            signatures[source], signatures[destination],
            int(future.depths[source]), int(future.depths[destination]),
            source == successor, destination == successor,
        )
        for source, destination in future.edge_index
    )
    topology = _hash_anchor((
        "topology", edge_tokens, count, len(future.edge_index),
        tuple(sorted(int(depth) for depth in future.depths)),
    ))
    result = StructuredFutureTokens(
        torch.stack([successor_anchor, *branch_tokens, topology], dim=0),
        active,
    )
    result.validate()
    return result


class _DirectedTokenLayer(nn.Module):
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
        self,
        nodes: torch.Tensor,
        sources: torch.Tensor,
        destinations: torch.Tensor,
        depths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aggregate = torch.zeros_like(nodes)
        if sources.numel():
            messages = self.message(torch.cat((
                nodes[sources], nodes[destinations],
                depths[sources], depths[destinations],
            ), dim=-1))
            aggregate.index_add_(0, destinations, messages)
        else:
            messages = nodes.new_zeros((0, nodes.shape[-1]))
        nodes = self.norm(
            nodes + self.update(torch.cat((nodes, aggregate), dim=-1))
        )
        return nodes, messages


class StructuredFutureTargetEncoder(nn.Module):
    """Directed future encoder that preserves individual state tokens."""

    def __init__(self, hidden_dim: int = WORLD_WIDTH) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth_embedding = nn.Embedding(16, hidden_dim)
        self.role_embedding = nn.Embedding(2, hidden_dim)
        self.layers = nn.ModuleList(
            _DirectedTokenLayer(hidden_dim) for _ in range(2)
        )
        self.edge_readout = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.count_encoder = nn.Sequential(
            nn.Linear(4, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.topology_readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.register_buffer("null_anchor", _NULL_ANCHOR.clone(), persistent=True)

    def forward(
        self,
        state_vectors: torch.Tensor,
        graph: FutureSubgraphFeatures,
    ) -> StructuredFutureTokens:
        count = len(graph.node_graphs)
        if (
            count == 0 or count > MAX_STATE_NODES
            or state_vectors.shape != (count, self.hidden_dim)
            or len(graph.depths) != count
            or not 0 <= graph.successor_index < count
            or graph.depths[graph.successor_index] != 0
            or any(depth < 0 or depth >= 16 for depth in graph.depths)
            or any(
                len(edge) != 2 or min(edge) < 0 or max(edge) >= count
                for edge in graph.edge_index
            )
            or not torch.isfinite(state_vectors).all()
        ):
            raise ValueError("invalid structured future graph")

        device = state_vectors.device
        depths = torch.tensor(graph.depths, dtype=torch.long, device=device)
        depth_vectors = self.depth_embedding(depths)
        roles = torch.ones(count, dtype=torch.long, device=device)
        roles[graph.successor_index] = 0
        nodes = state_vectors + depth_vectors + self.role_embedding(roles)

        if graph.edge_index:
            endpoints = torch.tensor(
                graph.edge_index, dtype=torch.long, device=device,
            )
            sources, destinations = endpoints[:, 0], endpoints[:, 1]
        else:
            sources = torch.empty((0,), dtype=torch.long, device=device)
            destinations = torch.empty((0,), dtype=torch.long, device=device)

        for layer in self.layers:
            nodes, _ = layer(nodes, sources, destinations, depth_vectors)

        if sources.numel():
            edge_vectors = self.edge_readout(torch.cat((
                nodes[sources], nodes[destinations],
                depth_vectors[sources], depth_vectors[destinations],
            ), dim=-1))
            edge_sum = edge_vectors.sum(dim=0)
        else:
            edge_sum = nodes.new_zeros((self.hidden_dim,))

        edge_pairs = [tuple(edge) for edge in graph.edge_index]
        parallel_extra = len(edge_pairs) - len(set(edge_pairs))
        counts = torch.tensor(
            [
                count / MAX_STATE_NODES,
                len(edge_pairs) / 64.0,
                max(graph.depths) / 8.0,
                parallel_extra / 64.0,
            ],
            dtype=nodes.dtype,
            device=device,
        )
        topology = self.topology_readout(torch.cat((
            edge_sum, self.count_encoder(counts),
        ), dim=-1))

        successor = nodes[graph.successor_index]
        branches = [
            nodes[index] for index in range(count)
            if index != graph.successor_index
        ]
        branch_active = torch.zeros(
            BRANCH_SLOTS, dtype=torch.bool, device=device,
        )
        branch_active[:len(branches)] = True
        padded = branches + [
            self.null_anchor.to(dtype=nodes.dtype)
            for _ in range(BRANCH_SLOTS - len(branches))
        ]
        result = StructuredFutureTokens(
            torch.stack([successor, *padded, topology], dim=0),
            branch_active,
        )
        result.validate(self.hidden_dim)
        return result


def encode_structured_targets(
    state_encoder: GraphStateEncoder,
    target_encoder: StructuredFutureTargetEncoder,
    subgraphs: Sequence[FutureSubgraphFeatures],
) -> tuple[StructuredFutureTokens, ...]:
    if not subgraphs or any(not graph.node_graphs for graph in subgraphs):
        raise ValueError("structured target encoder requires nonempty futures")
    sizes = [len(graph.node_graphs) for graph in subgraphs]
    states = [state for graph in subgraphs for state in graph.node_graphs]
    encoded = state_encoder(states)
    chunks = torch.split(encoded, sizes, dim=0)
    return tuple(
        target_encoder(values, graph)
        for values, graph in zip(chunks, subgraphs)
    )


def _hungarian_max(scores: torch.Tensor) -> tuple[int, ...]:
    """Return exact row->column maximum-weight assignment for a square matrix."""
    if (
        scores.ndim != 2 or scores.shape[0] != scores.shape[1]
        or scores.shape[0] == 0 or not torch.isfinite(scores).all()
    ):
        raise ValueError("Hungarian matching requires a finite square matrix")
    cost = (-scores.detach().to(dtype=torch.float64, device="cpu")).tolist()
    n = len(cost)
    # Classical O(n^3) Hungarian algorithm for minimization.
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * n
    for column in range(1, n + 1):
        if p[column]:
            assignment[p[column] - 1] = column - 1
    if any(index < 0 for index in assignment):
        raise RuntimeError("Hungarian matching failed")
    return tuple(assignment)


def structured_set_similarity(
    query: StructuredFutureTokens,
    candidate: StructuredFutureTokens,
) -> torch.Tensor:
    """Candidate-weighted frozen MT0 similarity; direction is intentional."""
    query.validate(query.tokens.shape[-1])
    candidate.validate(candidate.tokens.shape[-1])
    if query.tokens.shape != candidate.tokens.shape:
        raise ValueError("structured token widths differ")

    q = F.normalize(query.tokens, dim=-1)
    c = F.normalize(candidate.tokens, dim=-1)
    successor = torch.dot(q[0], c[0])
    topology = torch.dot(q[TOPOLOGY_SLOT], c[TOPOLOGY_SLOT])

    q_branch = q[1:1 + BRANCH_SLOTS]
    c_branch = c[1:1 + BRANCH_SLOTS]
    cosine = c_branch @ q_branch.T
    weights = torch.where(
        candidate.branch_active,
        cosine.new_ones((BRANCH_SLOTS,)),
        cosine.new_full((BRANCH_SLOTS,), 0.1),
    )
    weighted = cosine * weights[:, None]
    assignment = _hungarian_max(weighted)
    rows = torch.arange(BRANCH_SLOTS, device=cosine.device)
    columns = torch.tensor(assignment, dtype=torch.long, device=cosine.device)
    branch = (cosine[rows, columns] * weights).sum() / weights.sum()
    return 0.25 * successor + 0.50 * branch + 0.25 * topology


class StructuredFutureWorld(nn.Module):
    """Predict 17 future tokens from successor chemistry, grounded action, horizon."""

    def __init__(self, *, hidden_dim: int = WORLD_WIDTH) -> None:
        super().__init__()
        if hidden_dim != WORLD_WIDTH:
            raise ValueError("PR12 structured world width is frozen at 256")
        self.hidden_dim = hidden_dim
        self.state_encoder = GraphStateEncoder(
            hidden_dim=hidden_dim, num_layers=3, dropout=0.0,
        )
        self.action_projector = nn.Sequential(
            nn.Linear(ACTION_WIDTH, hidden_dim), nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.horizon_embedding = nn.Embedding(9, hidden_dim)
        self.predictor_trunk = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2), nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim),
        )
        self.successor_head = nn.Linear(hidden_dim, hidden_dim)
        self.branch_slots = nn.Parameter(torch.empty(BRANCH_SLOTS, hidden_dim))
        nn.init.normal_(self.branch_slots, mean=0.0, std=0.02)
        self.branch_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.topology_head = nn.Linear(hidden_dim, hidden_dim)
        self.target_encoder = StructuredFutureTargetEncoder(hidden_dim)

    def predict(
        self,
        successor_graphs: Sequence[StateGraphFeatures],
        action_tokens: torch.Tensor,
        horizons: torch.Tensor,
    ) -> tuple[StructuredFutureTokens, ...]:
        count = len(successor_graphs)
        if (
            count == 0
            or action_tokens.shape != (count, ACTION_WIDTH)
            or horizons.shape != (count,)
            or horizons.dtype not in (torch.int32, torch.int64)
            or (horizons < 1).any() or (horizons > 8).any()
            or not action_tokens.is_floating_point()
            or not torch.isfinite(action_tokens).all()
        ):
            raise ValueError("invalid structured predictor batch")
        successor = self.state_encoder(successor_graphs)
        action = self.action_projector(action_tokens)
        horizon = self.horizon_embedding(horizons)
        hidden = self.predictor_trunk(torch.cat((successor, action, horizon), dim=-1))

        outputs = []
        full_mask = torch.ones(
            BRANCH_SLOTS, dtype=torch.bool, device=hidden.device,
        )
        for row in hidden:
            branch_context = row.expand(BRANCH_SLOTS, -1)
            branches = self.branch_head(torch.cat((
                branch_context, self.branch_slots,
            ), dim=-1))
            tokens = torch.cat((
                self.successor_head(row).unsqueeze(0),
                branches,
                self.topology_head(row).unsqueeze(0),
            ), dim=0)
            outputs.append(StructuredFutureTokens(tokens, full_mask.clone()))
        return tuple(outputs)

    def encode_targets(
        self,
        subgraphs: Sequence[FutureSubgraphFeatures],
    ) -> tuple[StructuredFutureTokens, ...]:
        return encode_structured_targets(
            self.state_encoder, self.target_encoder, subgraphs,
        )


class EMAStructuredFutureTarget(nn.Module):
    """Detached EMA copy of the structured target-side encoders."""

    def __init__(
        self,
        model: StructuredFutureWorld,
        *,
        momentum: float = 0.996,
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
    def update(self, model: StructuredFutureWorld) -> None:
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
        self,
        subgraphs: Sequence[FutureSubgraphFeatures],
    ) -> tuple[StructuredFutureTokens, ...]:
        return encode_structured_targets(
            self.state_encoder, self.target_encoder, subgraphs,
        )
