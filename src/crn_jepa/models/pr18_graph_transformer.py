"""Packed, bond-aware Graph Transformer for grounded CRN-JEPA states."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .grounded_graph import GroundedGraph


def _components(graph: GroundedGraph) -> tuple[tuple[int, ...], int]:
    count = len(graph.atom_features)
    if count < 1 or len(graph.atom_maps) != count:
        raise ValueError("grounded graph has no aligned atoms")
    parent = list(range(count))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, right in graph.edge_index:
        if not 0 <= left < count or not 0 <= right < count:
            raise ValueError("grounded graph edge index invalid")
        parent[root(left)] = root(right)
    identifiers = {}
    labels = []
    for index in range(count):
        representative = root(index)
        if representative not in identifiers:
            identifiers[representative] = len(identifiers)
        labels.append(identifiers[representative])
    return tuple(labels), len(identifiers)


class _BondAwareLayer(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.width = width
        self.dropout = dropout
        self.first_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.second_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * width, width), nn.Dropout(dropout),
        )
        self.relation_bias = nn.Embedding(3, heads)
        self.bond_bias = nn.Embedding(32 * 2 * 2 * 8, heads)

    def forward(self, values: torch.Tensor, *, valid: torch.Tensor,
                relation: torch.Tensor, bond: torch.Tensor,
                bonded: torch.Tensor) -> torch.Tensor:
        batch, tokens, width = values.shape
        normalized = self.first_norm(values)
        qkv = self.qkv(normalized).reshape(
            batch, tokens, 3, self.heads, width // self.heads)
        query, key, value = (item.permute(0, 2, 1, 3)
                             for item in qkv.unbind(dim=2))
        bias = self.relation_bias(relation)
        bias = bias + self.bond_bias(bond) * bonded.unsqueeze(-1)
        bias = bias.permute(0, 3, 1, 2)
        bias = bias.masked_fill(~valid[:, None, None, :], -1e4)
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0)
        attended = attended.permute(0, 2, 1, 3).reshape(batch, tokens, width)
        values = values + F.dropout(
            self.output(attended), p=self.dropout, training=self.training)
        values = values + self.feedforward(self.second_norm(values))
        return values * valid.unsqueeze(-1)


class PackedGroundedGraphTransformer(nn.Module):
    """Return atom tokens and a count-aware state token for one or many graphs."""

    def __init__(self, *, hidden_dim: int = 768, num_layers: int = 12,
                 num_heads: int = 12, dropout: float = 0.1) -> None:
        super().__init__()
        if (type(hidden_dim) is not int or hidden_dim < 16
                or type(num_layers) is not int or num_layers < 1
                or type(num_heads) is not int or num_heads < 1
                or hidden_dim % num_heads or not 0 <= dropout < 1):
            raise ValueError("invalid Graph Transformer capacity")
        self.hidden_dim = hidden_dim
        self.atom_embeddings = nn.ModuleList([
            nn.Embedding(size, hidden_dim)
            for size in (119, 13, 9, 9, 2, 5, 8, 16)
        ])
        self.alignment_projection = nn.Linear(8, hidden_dim, bias=False)
        self.global_token = nn.Parameter(torch.zeros(hidden_dim))
        self.component_token = nn.Parameter(torch.zeros(hidden_dim))
        self.layers = nn.ModuleList(
            _BondAwareLayer(hidden_dim, num_heads, dropout)
            for _ in range(num_layers))
        self.count_projection = nn.Linear(2, hidden_dim)
        self.readout = nn.LayerNorm(hidden_dim)
        nn.init.normal_(self.global_token, std=0.02)
        nn.init.normal_(self.component_token, std=0.02)

    def forward_packed(self, graphs: list[GroundedGraph] | tuple[GroundedGraph, ...]
                       ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        if not graphs or any(not isinstance(graph, GroundedGraph) for graph in graphs):
            raise ValueError("packed encoder requires grounded graphs")
        components = [_components(graph) for graph in graphs]
        lengths = [1 + component_count + len(graph.atom_features)
                   for graph, (_, component_count) in zip(graphs, components)]
        batch, tokens = len(graphs), max(lengths)
        atoms = torch.zeros((batch, tokens, 8), dtype=torch.long)
        alignment = torch.zeros((batch, tokens, 8), dtype=torch.float32)
        valid = torch.zeros((batch, tokens), dtype=torch.bool)
        relation = torch.zeros((batch, tokens, tokens), dtype=torch.long)
        bond = torch.zeros_like(relation)
        bonded = torch.zeros_like(relation, dtype=torch.bool)
        atom_positions = []
        counts = torch.zeros((batch, 2), dtype=torch.float32)
        for batch_index, (graph, (labels, component_count), length) in enumerate(
                zip(graphs, components, lengths, strict=True)):
            atom_start = 1 + component_count
            atom_positions.append((atom_start, length))
            valid[batch_index, :length] = True
            counts[batch_index] = torch.tensor(
                [math.log1p(len(labels)), math.log1p(component_count)])
            atoms[batch_index, atom_start:length] = torch.tensor(
                graph.atom_features, dtype=torch.long)
            alignment[batch_index, atom_start:length] = torch.tensor(
                graph.alignment_features, dtype=torch.float32)
            for left, component in enumerate(labels):
                left_position = atom_start + left
                relation[batch_index, left_position, 1 + component] = 1
                relation[batch_index, 1 + component, left_position] = 1
                for right, other in enumerate(labels):
                    if component == other:
                        relation[batch_index, left_position,
                                 atom_start + right] = 1
            for (left, right), edge_features in zip(
                    graph.edge_index, graph.edge_features, strict=True):
                position = (atom_start + left, atom_start + right)
                relation[batch_index, position[0], position[1]] = 2
                bond[batch_index, position[0], position[1]] = (
                    ((edge_features[0] * 2 + edge_features[1]) * 2
                     + edge_features[2]) * 8 + edge_features[3])
                bonded[batch_index, position[0], position[1]] = True
        device = self.global_token.device
        atoms, alignment = atoms.to(device), alignment.to(device)
        valid, relation = valid.to(device), relation.to(device)
        bond, bonded, counts = bond.to(device), bonded.to(device), counts.to(device)
        values = sum(embedding(atoms[..., column])
                     for column, embedding in enumerate(self.atom_embeddings))
        values = values + self.alignment_projection(alignment)
        values[:, 0] = values[:, 0] + self.global_token
        for batch_index, (_, component_count) in enumerate(components):
            values[batch_index, 1:1 + component_count] += self.component_token
        values = values * valid.unsqueeze(-1)
        for layer in self.layers:
            values = layer(values, valid=valid, relation=relation,
                           bond=bond, bonded=bonded)
        atom_outputs = tuple(values[index, start:end]
                             for index, (start, end) in enumerate(atom_positions))
        state_outputs = []
        for index, (_, component_count) in enumerate(components):
            state_outputs.append(self.readout(
                values[index, 0]
                + values[index, 1:1 + component_count].sum(dim=0)
                + self.count_projection(counts[index])))
        return atom_outputs, torch.stack(state_outputs)

    def forward(self, graph: GroundedGraph) -> tuple[torch.Tensor, torch.Tensor]:
        atoms, states = self.forward_packed((graph,))
        return atoms[0], states[0]
