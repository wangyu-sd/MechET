"""Graph-sensitive stationary future descriptor for PR11-D4b.

The descriptor uses only model-visible StateGraphFeatures and directed future
topology. IDs are never embedded. SHA-256 is used as a deterministic dense
feature map, not as a target-key lookup.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from typing import Iterable

import torch

from .chemistry.graph_features import StateGraphFeatures
from .v4_subgraph_data import FutureSubgraphFeatures


CHANNEL_WIDTH = 128
WL_STEPS = 3


def _json(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


def _digest(value) -> str:
    return sha256(_json(value)).hexdigest()


def _rademacher(token, *, width: int = CHANNEL_WIDTH) -> torch.Tensor:
    """Deterministically map one structured token to a dense +/-1 feature."""
    if width <= 0:
        raise ValueError("feature width must be positive")
    payload = _json(token)
    values = []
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
    return torch.tensor(values, dtype=torch.float32) / math.sqrt(width)


def _validate_state(graph: StateGraphFeatures) -> None:
    if (
        not graph.atom_features
        or len(graph.molecule_index) != len(graph.atom_features)
        or len(graph.edge_index) != len(graph.edge_features)
        or any(index < 0 for index in graph.molecule_index)
    ):
        raise ValueError("invalid state graph features")
    for source, destination in graph.edge_index:
        if not (0 <= source < graph.num_atoms and 0 <= destination < graph.num_atoms):
            raise ValueError("invalid state graph edge")


def state_visible_signature(graph: StateGraphFeatures) -> str:
    """Order-invariant signature of exactly the state features visible to the GNN."""
    _validate_state(graph)
    neighbours: dict[int, list[tuple[tuple[int, ...], int]]] = defaultdict(list)
    for (source, destination), edge in zip(graph.edge_index, graph.edge_features):
        neighbours[source].append((tuple(edge), destination))

    labels = [_digest(("atom", tuple(row))) for row in graph.atom_features]
    for _ in range(WL_STEPS):
        labels = [
            _digest((
                "wl",
                labels[index],
                sorted((edge, labels[other]) for edge, other in neighbours[index]),
            ))
            for index in range(graph.num_atoms)
        ]

    by_molecule: dict[int, list[str]] = defaultdict(list)
    for atom_index, molecule_index in enumerate(graph.molecule_index):
        by_molecule[int(molecule_index)].append(labels[atom_index])
    molecule_signatures = sorted(
        _digest(("molecule", sorted(atom_labels)))
        for atom_labels in by_molecule.values()
    )

    context = (
        graph.domain,
        tuple(sorted(graph.context_tokens)),
        tuple(float(value) for value in graph.context_numeric),
    )
    return _digest((
        "state_visible_v1",
        molecule_signatures,
        context,
        graph.num_atoms,
        len(by_molecule),
        len(graph.edge_index) // 2,
    ))


def _accumulate(vector: torch.Tensor, token, weight: float = 1.0) -> None:
    if not math.isfinite(weight):
        raise ValueError("nonfinite feature weight")
    vector.add_(_rademacher(token, width=vector.numel()), alpha=float(weight))


def graph_sensitive_future_descriptor(
    future: FutureSubgraphFeatures,
) -> torch.Tensor:
    nodes = future.node_graphs
    size = len(nodes)
    if (
        not nodes
        or len(future.depths) != size
        or not 0 <= future.successor_index < size
        or future.depths[future.successor_index] != 0
        or any(depth < 0 for depth in future.depths)
    ):
        raise ValueError("invalid future graph")

    signatures = tuple(state_visible_signature(graph) for graph in nodes)
    chemistry = torch.zeros(CHANNEL_WIDTH, dtype=torch.float32)
    topology = torch.zeros(CHANNEL_WIDTH, dtype=torch.float32)

    for index, graph in enumerate(nodes):
        depth = int(future.depths[index])
        successor = index == future.successor_index
        signature = signatures[index]
        _accumulate(
            chemistry,
            ("node", depth, successor, signature),
            2.0 if successor else 1.0,
        )
        _accumulate(
            chemistry,
            ("node_counts", depth, successor, graph.num_atoms,
             len(set(graph.molecule_index)), len(graph.edge_index) // 2),
            1.0,
        )

    edge_counts = Counter(tuple(edge) for edge in future.edge_index)
    for (source, destination), frequency in edge_counts.items():
        if not (0 <= source < size and 0 <= destination < size):
            raise ValueError("future edge endpoint outside node set")
        token = (
            "directed_edge",
            signatures[source],
            signatures[destination],
            int(future.depths[source]),
            int(future.depths[destination]),
            source == future.successor_index,
            destination == future.successor_index,
        )
        _accumulate(topology, token, float(frequency))

    _accumulate(topology, ("future_node_count", size), math.log1p(size))
    _accumulate(
        topology, ("future_edge_count", len(future.edge_index)),
        math.log1p(len(future.edge_index)),
    )
    parallel_extra = sum(count - 1 for count in edge_counts.values())
    _accumulate(
        topology, ("parallel_edge_extra", parallel_extra),
        math.log1p(parallel_extra),
    )
    for depth, count in sorted(Counter(future.depths).items()):
        _accumulate(
            topology, ("depth_count", int(depth), int(count)), math.log1p(count),
        )

    channels = []
    for vector in (chemistry, topology):
        norm = torch.linalg.vector_norm(vector)
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError("empty or nonfinite D4b descriptor channel")
        channels.append(vector / norm)
    result = torch.cat(channels)
    norm = torch.linalg.vector_norm(result)
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("invalid D4b descriptor")
    return (result / norm).detach()
