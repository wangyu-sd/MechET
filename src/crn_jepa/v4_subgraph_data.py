"""Train-only directed continuation graphs for successor-conditioned V4 JEPA.

State and query IDs join frozen records. Only ID-free chemistry graph features,
integer graph positions, and detached grounded action tensors reach the model.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

from .chemistry.graph_features import StateGraphFeatures
from .v4_target_identifiability import continuation_targets


@dataclass(frozen=True)
class FutureSubgraphFeatures:
    node_graphs: tuple[StateGraphFeatures, ...]
    successor_index: int
    edge_index: tuple[tuple[int, int], ...]
    depths: tuple[int, ...]


@dataclass(frozen=True)
class BoundedFutureGraph:
    state_ids: tuple[str, ...]
    successor_index: int
    edge_index: tuple[tuple[int, int], ...]
    depths: tuple[int, ...]

    def materialize(
        self, graphs_by_state_id: Mapping[str, StateGraphFeatures],
    ) -> FutureSubgraphFeatures:
        try:
            nodes = tuple(graphs_by_state_id[state_id] for state_id in self.state_ids)
        except KeyError as exc:
            raise ValueError("future graph state chemistry missing") from exc
        if any(node.state_id != state_id
               for node, state_id in zip(nodes, self.state_ids)):
            raise ValueError("future graph chemistry identity mismatch")
        return FutureSubgraphFeatures(
            nodes, self.successor_index, self.edge_index, self.depths,
        )


@dataclass(frozen=True)
class V4C2Row:
    query_id: str
    root_key: str
    root_state_id: str
    successor_state_id: str
    horizon: int
    target_key: str
    future_set_key: str
    graph: BoundedFutureGraph
    root_mapped_smiles: str
    raw_moves: tuple[Mapping, ...]


def build_future_graph(
    successor_state_id: str,
    reachable_state_ids: Sequence[str],
    transition_signature: Sequence[Sequence[str]],
) -> BoundedFutureGraph:
    """Canonicalize a successor-rooted directed multigraph without event IDs."""
    states = tuple(reachable_state_ids)
    if not states or len(states) != len(set(states)) or any(not item for item in states):
        raise ValueError("duplicate or empty reachable states")
    if successor_state_id not in states:
        raise ValueError("successor absent from reachable states")
    ordered = tuple(sorted(states))
    index = {state_id: position for position, state_id in enumerate(ordered)}
    edges = []
    for edge in transition_signature:
        if len(edge) != 3:
            raise ValueError("continuation edge must contain source, event, target")
        source, _, destination = edge
        if source not in index or destination not in index:
            raise ValueError("continuation edge endpoint missing")
        edges.append((index[source], index[destination]))
    edges.sort()
    successor_index = index[successor_state_id]
    distances: list[int | None] = [None] * len(ordered)
    distances[successor_index] = 0
    pending = deque((successor_index,))
    adjacency: list[list[int]] = [[] for _ in ordered]
    for source, destination in edges:
        adjacency[source].append(destination)
    while pending:
        source = pending.popleft()
        for destination in adjacency[source]:
            if distances[destination] is None:
                distances[destination] = int(distances[source]) + 1
                pending.append(destination)
    if any(depth is None for depth in distances):
        raise ValueError("unreachable state in continuation graph")
    return BoundedFutureGraph(
        ordered, successor_index, tuple(edges), tuple(int(d) for d in distances),
    )


def unique_catalog_rows(rows: Sequence[V4C2Row]) -> tuple[V4C2Row, ...]:
    """Pick one target graph per root/key and reject contradictory duplicates."""
    selected: dict[tuple[str, str], V4C2Row] = {}
    for row in rows:
        key = (row.root_key, row.target_key)
        previous = selected.get(key)
        if previous is None:
            selected[key] = row
        elif (previous.graph != row.graph
              or previous.future_set_key != row.future_set_key):
            raise ValueError("inconsistent graph for duplicate root target key")
    return tuple(selected[key] for key in sorted(selected))


def assemble_v4c2_rows(
    records: Sequence[Mapping], sidecar: Sequence[Mapping],
    case_rows: Sequence[Mapping], selected_roots: Sequence[str],
) -> tuple[V4C2Row, ...]:
    """Join the frozen accepted train branches before any model tensor exists."""
    if not records or not selected_roots or len(set(selected_roots)) != len(selected_roots):
        raise ValueError("invalid frozen train cohort")
    targets = continuation_targets(records, case_rows)
    by_query = {row["query_id"]: row for row in records}
    side_by_query = {item["query_id"]: item for item in sidecar}
    if (len(by_query) != len(records) or len(side_by_query) != len(sidecar)
            or set(by_query) != set(side_by_query)):
        raise ValueError("grounded sidecar query membership mismatch")
    branches = {}
    for case in case_rows:
        for branch in case["branches"]:
            key = (case["case_id"], branch["first_event_id"])
            if key in branches:
                raise ValueError("duplicate frozen branch")
            branches[key] = branch
    all_roots = {row["audit"]["root_key"] for row in records}
    if not set(selected_roots) <= all_roots:
        raise ValueError("selected root absent from frozen records")

    rows = []
    root_occurrences: dict[str, str] = {}
    for record in records:
        audit = record["audit"]
        root = audit["root_key"]
        if root not in selected_roots:
            continue
        query_id = record["query_id"]
        side = side_by_query[query_id]
        successor = audit["first_successor_state_id"]
        if (
            side["root_key"] != root
            or side["root_state_id"] != record["predictor_input"]["root_state_id"]
            or side["first_event_id"] != audit["first_event_id"]
            or side["first_successor_state_id"] != successor
            or not side["root_mapped_smiles"] or not side["raw_moves"]
        ):
            raise ValueError("grounded sidecar identity mismatch")
        mapped = side["root_mapped_smiles"]
        if root in root_occurrences and root_occurrences[root] != mapped:
            raise ValueError("inconsistent root mapped occurrence")
        root_occurrences[root] = mapped
        branch = branches[(audit["case_id"], audit["first_event_id"])]
        graph = build_future_graph(
            successor, branch["reachable_state_ids"],
            branch["continuation_transition_signature"],
        )
        rows.append(V4C2Row(
            query_id=query_id, root_key=root,
            root_state_id=record["predictor_input"]["root_state_id"],
            successor_state_id=successor,
            horizon=int(record["predictor_input"]["horizon"]),
            target_key=targets[query_id]["topology_key"],
            future_set_key=targets[query_id]["set_key"],
            graph=graph, root_mapped_smiles=mapped,
            raw_moves=tuple(side["raw_moves"]),
        ))
    if {row.root_key for row in rows} != set(selected_roots):
        raise ValueError("selected root lost all branches")
    unique_catalog_rows(rows)
    return tuple(rows)
