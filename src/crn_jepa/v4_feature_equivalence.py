"""Exact raw-feature checks for V4C2 train-only target identifiability.

These checks deliberately ignore canonical state IDs. They establish whether
two target graphs can be distinguished by the tensors supplied to the model;
they do not claim that a learned encoder separates every distinguishable pair.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import reduce
from math import gcd
from typing import Sequence

from .chemistry.graph_features import StateGraphFeatures
from .v4_subgraph_data import FutureSubgraphFeatures


def state_feature_signature(graph: StateGraphFeatures) -> tuple:
    """Return every raw state field the encoder sees, excluding its join ID."""
    return (
        graph.atom_features, graph.edge_index, graph.edge_features,
        graph.molecule_index, graph.domain, graph.context_tokens,
        graph.context_numeric,
    )


def future_features_equivalent(
    left: FutureSubgraphFeatures, right: FutureSubgraphFeatures,
) -> bool:
    """Test exact attributed directed-multigraph isomorphism, without IDs."""
    size = len(left.node_graphs)
    if (
        size != len(right.node_graphs)
        or len(left.edge_index) != len(right.edge_index)
        or len(left.depths) != size or len(right.depths) != size
    ):
        return False
    if size == 0:
        return False
    left_edges = Counter(left.edge_index)
    right_edges = Counter(right.edge_index)

    def labels(graph: FutureSubgraphFeatures, edges: Counter) -> tuple:
        incoming = Counter()
        outgoing = Counter()
        for (source, destination), count in edges.items():
            outgoing[source] += count
            incoming[destination] += count
        return tuple((
            state_feature_signature(node), graph.depths[index],
            index == graph.successor_index,
            incoming[index], outgoing[index],
        ) for index, node in enumerate(graph.node_graphs))

    left_labels = labels(left, left_edges)
    right_labels = labels(right, right_edges)
    if Counter(left_labels) != Counter(right_labels):
        return False
    choices = {
        index: tuple(j for j, label in enumerate(right_labels)
                     if label == left_labels[index])
        for index in range(size)
    }
    order = sorted(range(size), key=lambda index: (len(choices[index]), index))
    mapping: dict[int, int] = {}
    used: set[int] = set()

    def extend(position: int) -> bool:
        if position == size:
            return True
        source = order[position]
        for destination in choices[source]:
            if destination in used:
                continue
            if left_edges[(source, source)] != right_edges[(destination, destination)]:
                continue
            if any(
                left_edges[(source, old)] != right_edges[(destination, mapped)]
                or left_edges[(old, source)] != right_edges[(mapped, destination)]
                for old, mapped in mapping.items()
            ):
                continue
            mapping[source] = destination
            used.add(destination)
            if extend(position + 1):
                return True
            used.remove(destination)
            del mapping[source]
        return False

    return extend(0)


def future_class_ids(
    roots: Sequence[str], graphs: Sequence[FutureSubgraphFeatures],
) -> tuple[int, ...]:
    """Group root-local targets by exact raw model-visible graph equality."""
    if not roots or len(roots) != len(graphs):
        raise ValueError("root/target lengths mismatch")
    representatives: list[int] = []
    classes: list[int] = []
    by_root: dict[str, list[int]] = defaultdict(list)
    for index, (root, graph) in enumerate(zip(roots, graphs)):
        found = next((
            cls for cls in by_root[root]
            if future_features_equivalent(graph, graphs[representatives[cls]])
        ), None)
        if found is None:
            found = len(representatives)
            representatives.append(index)
            by_root[root].append(found)
        classes.append(found)
    return tuple(classes)


def uniform_component_ratio_signature(graph: StateGraphFeatures) -> tuple:
    """Identify states whose entire component multiset is uniformly repeated.

Mean atom and molecule pooling cannot distinguish such repetitions. This is
more specific than adding one copy of one species to a mixed state.
    """
    by_molecule: dict[int, list[int]] = defaultdict(list)
    for index, molecule in enumerate(graph.molecule_index):
        by_molecule[molecule].append(index)
    if not by_molecule or len(graph.atom_features) != len(graph.molecule_index):
        raise ValueError("invalid molecule partition")
    edges_by_source = list(zip(graph.edge_index, graph.edge_features))
    components = Counter()
    for members in by_molecule.values():
        positions = {atom: local for local, atom in enumerate(members)}
        local_edges = tuple(sorted((
            (positions[source], positions[destination], features)
            for (source, destination), features in edges_by_source
            if source in positions and destination in positions
        )))
        signature = (tuple(graph.atom_features[index] for index in members),
                     local_edges)
        components[signature] += 1
    divisor = reduce(gcd, components.values())
    return (
        graph.domain, graph.context_tokens, graph.context_numeric,
        tuple(sorted((signature, count // divisor)
                     for signature, count in components.items())),
    )


def state_collision_summary(graphs: Sequence[StateGraphFeatures]) -> dict[str, int]:
    """Count exact raw collisions and provable mean-pooling repetitions."""
    if not graphs or len({graph.state_id for graph in graphs}) != len(graphs):
        raise ValueError("state audit requires distinct canonical state IDs")
    raw_groups: dict[tuple, list[StateGraphFeatures]] = defaultdict(list)
    ratio_groups: dict[tuple, list[StateGraphFeatures]] = defaultdict(list)
    for graph in graphs:
        raw_groups[state_feature_signature(graph)].append(graph)
        ratio_groups[uniform_component_ratio_signature(graph)].append(graph)
    raw_collisions = [group for group in raw_groups.values() if len(group) > 1]
    ratio_pairs = [
        (left, right)
        for group in ratio_groups.values()
        for index, left in enumerate(group)
        for right in group[index + 1:]
        if len(set(left.molecule_index)) != len(set(right.molecule_index))
    ]
    repeated_groups = sum(
        any(len(set(left.molecule_index)) != len(set(right.molecule_index))
            for index, left in enumerate(group)
            for right in group[index + 1:])
        for group in ratio_groups.values()
    )
    return {
        "states": len(graphs),
        "raw_feature_collision_groups": len(raw_collisions),
        "raw_feature_collision_pairs": sum(
            len(group) * (len(group) - 1) // 2 for group in raw_collisions
        ),
        "uniform_repetition_groups": repeated_groups,
        "uniform_repetition_pairs": len(ratio_pairs),
    }


def observable_oracle_top1(
    roots: Sequence[str], input_classes: Sequence[int],
    target_classes: Sequence[int],
) -> float:
    """Maximum merged-target Top-1 given exact observable input aliases."""
    if not roots or len(roots) != len(input_classes) or len(roots) != len(target_classes):
        raise ValueError("oracle row lengths mismatch")
    groups: dict[tuple[str, int], Counter] = defaultdict(Counter)
    for root, input_class, target_class in zip(
        roots, input_classes, target_classes,
    ):
        groups[(root, input_class)][target_class] += 1
    return sum(max(counts.values()) for counts in groups.values()) / len(roots)
