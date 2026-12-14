"""Packed dependency-light message-passing encoder for CRN-JEPA Phase-0."""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch
from torch import nn

from ..chemistry.graph_features import StateGraphFeatures
from ..features import CONTEXT_HASH_BUCKETS


def _stable_bucket(text: str, size: int) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % size


class MessageLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edges: torch.Tensor,
    ) -> torch.Tensor:
        aggregate = torch.zeros_like(nodes)
        degree = nodes.new_zeros((nodes.shape[0], 1))
        if edge_index.numel():
            source, destination = edge_index
            messages = self.message(torch.cat((nodes[source], edges), dim=-1))
            aggregate.index_add_(0, destination, messages)
            degree.index_add_(
                0,
                destination,
                torch.ones(
                    (destination.shape[0], 1),
                    device=nodes.device,
                    dtype=nodes.dtype,
                ),
            )
        aggregate = aggregate / degree.clamp_min(1.0).sqrt()
        return self.norm(
            nodes + self.update(torch.cat((nodes, aggregate), dim=-1))
        )


class GraphStateEncoder(nn.Module):
    """Encode a batch as one disconnected graph for efficient GPU execution."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        dropout: float = 0.1,
        domain_buckets: int = 16,
        context_buckets: int = CONTEXT_HASH_BUCKETS,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.atom_embeddings = nn.ModuleList(
            [
                nn.Embedding(119, hidden_dim),
                nn.Embedding(13, hidden_dim),
                nn.Embedding(9, hidden_dim),
                nn.Embedding(9, hidden_dim),
                nn.Embedding(2, hidden_dim),
                nn.Embedding(5, hidden_dim),
                nn.Embedding(8, hidden_dim),
                nn.Embedding(16, hidden_dim),
            ]
        )
        self.edge_embeddings = nn.ModuleList(
            [
                nn.Embedding(32, hidden_dim),
                nn.Embedding(2, hidden_dim),
                nn.Embedding(2, hidden_dim),
                nn.Embedding(8, hidden_dim),
            ]
        )
        self.domain_embedding = nn.Embedding(domain_buckets, hidden_dim)
        self.context_embedding = nn.Embedding(context_buckets, hidden_dim)
        self.context_numeric = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            MessageLayer(hidden_dim, dropout)
            for _ in range(num_layers)
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )

    def _context_discrete(
        self,
        graphs: Sequence[StateGraphFeatures],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        rows = []
        for graph in graphs:
            if graph.context_tokens:
                ids = torch.tensor(
                    [
                        _stable_bucket(
                            token,
                            self.context_embedding.num_embeddings,
                        )
                        for token in graph.context_tokens
                    ],
                    dtype=torch.long,
                    device=device,
                )
                rows.append(self.context_embedding(ids).mean(dim=0))
            else:
                rows.append(
                    torch.zeros(
                        self.hidden_dim,
                        device=device,
                        dtype=dtype,
                    )
                )
        return torch.stack(rows, dim=0)

    def forward(
        self,
        graphs: Sequence[StateGraphFeatures],
    ) -> torch.Tensor:
        if not graphs:
            raise ValueError("GraphStateEncoder requires at least one graph")

        device = self.atom_embeddings[0].weight.device
        atom_parts = []
        edge_parts = []
        edge_feature_parts = []
        graph_index_parts = []
        molecule_index_parts = []
        molecule_graph_parts = []

        atom_offset = 0
        molecule_offset = 0
        for graph_index, graph in enumerate(graphs):
            atom_features = torch.tensor(
                graph.atom_features,
                dtype=torch.long,
                device=device,
            )
            if atom_features.shape[0] == 0:
                raise ValueError("state graph cannot be empty")
            atom_parts.append(atom_features)
            graph_index_parts.append(
                torch.full(
                    (atom_features.shape[0],),
                    graph_index,
                    dtype=torch.long,
                    device=device,
                )
            )

            local_molecule_index = torch.tensor(
                graph.molecule_index,
                dtype=torch.long,
                device=device,
            )
            molecule_count = int(local_molecule_index.max().item()) + 1
            molecule_index_parts.append(
                local_molecule_index + molecule_offset
            )
            molecule_graph_parts.append(
                torch.full(
                    (molecule_count,),
                    graph_index,
                    dtype=torch.long,
                    device=device,
                )
            )

            if graph.edge_index:
                edge_index = torch.tensor(
                    graph.edge_index,
                    dtype=torch.long,
                    device=device,
                ).T
                edge_parts.append(edge_index + atom_offset)
                edge_feature_parts.append(
                    torch.tensor(
                        graph.edge_features,
                        dtype=torch.long,
                        device=device,
                    )
                )

            atom_offset += atom_features.shape[0]
            molecule_offset += molecule_count

        atoms = torch.cat(atom_parts, dim=0)
        graph_index = torch.cat(graph_index_parts, dim=0)
        molecule_index = torch.cat(molecule_index_parts, dim=0)
        molecule_graph = torch.cat(molecule_graph_parts, dim=0)

        nodes = sum(
            embedding(atoms[:, column])
            for column, embedding in enumerate(self.atom_embeddings)
        )

        if edge_parts:
            edge_index = torch.cat(edge_parts, dim=1)
            edge_features = torch.cat(edge_feature_parts, dim=0)
            edges = sum(
                embedding(edge_features[:, column])
                for column, embedding in enumerate(self.edge_embeddings)
            )
        else:
            edge_index = torch.empty(
                (2, 0),
                dtype=torch.long,
                device=device,
            )
            edges = torch.empty(
                (0, self.hidden_dim),
                dtype=nodes.dtype,
                device=device,
            )

        for layer in self.layers:
            nodes = layer(nodes, edge_index, edges)

        graph_count = len(graphs)
        graph_sum = nodes.new_zeros((graph_count, self.hidden_dim))
        graph_size = nodes.new_zeros((graph_count, 1))
        graph_sum.index_add_(0, graph_index, nodes)
        graph_size.index_add_(
            0,
            graph_index,
            torch.ones(
                (nodes.shape[0], 1),
                dtype=nodes.dtype,
                device=device,
            ),
        )
        atom_pool = graph_sum / graph_size.clamp_min(1.0)

        molecule_sum = nodes.new_zeros((molecule_offset, self.hidden_dim))
        molecule_size = nodes.new_zeros((molecule_offset, 1))
        molecule_sum.index_add_(0, molecule_index, nodes)
        molecule_size.index_add_(
            0,
            molecule_index,
            torch.ones(
                (nodes.shape[0], 1),
                dtype=nodes.dtype,
                device=device,
            ),
        )
        molecule_vectors = molecule_sum / molecule_size.clamp_min(1.0)
        molecule_graph_sum = nodes.new_zeros(
            (graph_count, self.hidden_dim)
        )
        molecule_graph_count = nodes.new_zeros((graph_count, 1))
        molecule_graph_sum.index_add_(
            0,
            molecule_graph,
            molecule_vectors,
        )
        molecule_graph_count.index_add_(
            0,
            molecule_graph,
            torch.ones(
                (molecule_offset, 1),
                dtype=nodes.dtype,
                device=device,
            ),
        )
        molecule_pool = (
            molecule_graph_sum / molecule_graph_count.clamp_min(1.0)
        )

        domain_ids = torch.tensor(
            [
                _stable_bucket(
                    graph.domain,
                    self.domain_embedding.num_embeddings,
                )
                for graph in graphs
            ],
            dtype=torch.long,
            device=device,
        )
        domain = self.domain_embedding(domain_ids)
        context_discrete = self._context_discrete(
            graphs,
            device=device,
            dtype=nodes.dtype,
        )
        context_numeric = self.context_numeric(
            torch.tensor(
                [graph.context_numeric for graph in graphs],
                dtype=torch.float32,
                device=device,
            )
        )

        return self.readout(
            torch.cat(
                (
                    atom_pool,
                    molecule_pool,
                    domain,
                    context_discrete,
                    context_numeric,
                ),
                dim=-1,
            )
        )
