"""Stationary, ID-free chemistry/topology descriptor for PR10-D4."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math

import torch

from .chemistry.graph_features import StateGraphFeatures
from .v4_subgraph_data import FutureSubgraphFeatures


def _add(vector: torch.Tensor, token: tuple, weight: float = 1.0) -> None:
    encoded = json.dumps(token, separators=(",", ":"), ensure_ascii=False)
    digest = sha256(encoded.encode("utf-8")).digest()
    bin_index = int.from_bytes(digest[:4], "big") % 64
    sign = 1.0 if digest[4] & 1 else -1.0
    vector[bin_index] += sign * weight


def _state_tokens(graph: StateGraphFeatures) -> tuple[tuple, ...]:
    if (not graph.atom_features or len(graph.molecule_index) != len(graph.atom_features)
            or len(graph.edge_index) != len(graph.edge_features)):
        raise ValueError("invalid state graph features")
    tokens: list[tuple] = [("domain", graph.domain)]
    tokens.extend(("atom", row) for row in graph.atom_features)
    for (source, destination), edge in zip(graph.edge_index, graph.edge_features):
        if not (0 <= source < graph.num_atoms and 0 <= destination < graph.num_atoms):
            raise ValueError("invalid state graph edge")
        tokens.append(("bond", graph.atom_features[source],
                       graph.atom_features[destination], edge))
    tokens.extend(("context", token) for token in graph.context_tokens)
    tokens.extend(("context_numeric", index, float(value))
                  for index, value in enumerate(graph.context_numeric))
    return tuple(tokens)


def _molecule_count(graph: StateGraphFeatures) -> int:
    if any(index < 0 for index in graph.molecule_index):
        raise ValueError("invalid molecule index")
    return len(set(graph.molecule_index))


def _count(vector: torch.Tensor, token: tuple, value: int) -> None:
    if value < 0:
        raise ValueError("negative graph count")
    _add(vector, token, math.log1p(value))


def fixed_future_descriptor(future: FutureSubgraphFeatures) -> torch.Tensor:
    """Hash four fixed feature families to one unit 256-vector; never use IDs."""
    nodes = future.node_graphs
    size = len(nodes)
    if (not nodes or len(future.depths) != size
            or not 0 <= future.successor_index < size
            or future.depths[future.successor_index] != 0
            or any(depth < 0 for depth in future.depths)):
        raise ValueError("invalid future graph nodes or depths")
    channels = [torch.zeros(64, dtype=torch.float32) for _ in range(4)]
    successor, chemistry, counts, topology = channels
    for index, graph in enumerate(nodes):
        depth = future.depths[index]
        is_successor = index == future.successor_index
        for token in _state_tokens(graph):
            if is_successor:
                _add(successor, ("successor", token))
            _add(chemistry, ("future", depth, is_successor, token))
        _count(counts, ("state_atoms", depth, is_successor), graph.num_atoms)
        _count(counts, ("state_molecules", depth, is_successor),
               _molecule_count(graph))
        _count(counts, ("state_bonds", depth, is_successor),
               len(graph.edge_index) // 2)
    _count(counts, ("future_nodes",), size)
    _count(counts, ("total_atoms",), sum(g.num_atoms for g in nodes))
    _count(counts, ("total_molecules",), sum(_molecule_count(g) for g in nodes))
    for depth, frequency in Counter(future.depths).items():
        _count(counts, ("depth_states", depth), frequency)

    edge_counts = Counter(future.edge_index)
    for (source, destination), frequency in edge_counts.items():
        if not (0 <= source < size and 0 <= destination < size):
            raise ValueError("invalid future edge endpoint")
        source_graph, destination_graph = nodes[source], nodes[destination]
        token = (
            "directed_edge", future.depths[source], future.depths[destination],
            source_graph.num_atoms, _molecule_count(source_graph),
            destination_graph.num_atoms, _molecule_count(destination_graph),
        )
        _add(topology, token, frequency)
    _count(topology, ("edge_total",), len(future.edge_index))
    _count(topology, ("parallel_extra",),
           sum(frequency - 1 for frequency in edge_counts.values()))
    # A one-state future has no edges; the count tokens still define topology.
    normalized = []
    for vector in channels:
        norm = torch.linalg.vector_norm(vector)
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError("empty or nonfinite descriptor channel")
        normalized.append(vector / norm)
    result = torch.cat(normalized)
    result = result / torch.linalg.vector_norm(result)
    return result.detach()
