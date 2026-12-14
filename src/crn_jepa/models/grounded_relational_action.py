"""Map-invariant inter-move topology for grounded electron-flow actions.

Atom maps are equality handles. Only counts of shared atoms enter the
numeric feature vector; raw map values never do.
"""

from __future__ import annotations

from itertools import combinations
from typing import Mapping, Sequence

import torch
from torch import nn

from ..grounded_actions import GroundedMove
from .grounded_graph import GroundedGraph
from .grounded_world_action import GroundedWorldActionEncoder


RELATION_BINS = 81


def _overlap(left: GroundedMove, right: GroundedMove) -> tuple[int, int, int, int]:
    return (
        len(set(left.source.atom_maps) & set(right.source.atom_maps)),
        len(set(left.source.atom_maps) & set(right.sink.atom_maps)),
        len(set(left.sink.atom_maps) & set(right.source.atom_maps)),
        len(set(left.sink.atom_maps) & set(right.sink.atom_maps)),
    )


def cross_move_overlap_histogram(
    moves: Sequence[GroundedMove],
) -> tuple[int, ...]:
    """Count role-aware atom sharing over unordered pairs of moves."""
    if not moves:
        raise ValueError("grounded action requires at least one move")
    bins = [0] * RELATION_BINS
    for left, right in combinations(moves, 2):
        relation = min(_overlap(left, right), _overlap(right, left))
        if any(value < 0 or value > 2 for value in relation):
            raise ValueError("grounded container overlap exceeds two atoms")
        index = 0
        for value in relation:
            index = index * 3 + value
        bins[index] += 1
    return tuple(bins)


class RelationalGroundedActionEncoder(nn.Module):
    """Concatenate learned paired-move token with explicit event topology."""

    def __init__(self, base: GroundedWorldActionEncoder) -> None:
        super().__init__()
        self.base = base
        self.hidden_dim = base.policy.hidden_dim + RELATION_BINS + 1

    def forward(
        self,
        graph: GroundedGraph,
        raw_events: Sequence[Sequence[Mapping]],
    ) -> torch.Tensor:
        learned = self.base(graph, raw_events)
        topology = []
        for raw_event in raw_events:
            moves = tuple(GroundedMove.from_raw(raw) for raw in raw_event)
            features = (*cross_move_overlap_histogram(moves), len(moves))
            topology.append(torch.tensor(
                features, dtype=learned.dtype, device=learned.device,
            ))
        return torch.cat((learned, torch.stack(topology, dim=0)), dim=-1)
