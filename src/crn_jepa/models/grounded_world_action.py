"""Pair-preserving action tokens from the Phase3 grounded policy backbone.

Private atom maps locate graph nodes. Their integer values never enter a
feature tensor or embedding table.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
from torch import nn

from ..grounded_actions import GroundedContainer, GroundedMove
from .grounded_event_policy import GroundedElectronFlowPolicy
from .grounded_graph import GroundedGraph


class GroundedWorldActionEncoder(nn.Module):
    """Encode grounded FLOW events using current-state graph nodes only."""

    def __init__(self, policy: GroundedElectronFlowPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self,
        graph: GroundedGraph,
        raw_events: Sequence[Sequence[Mapping]],
    ) -> torch.Tensor:
        if not raw_events:
            raise ValueError("grounded action encoder needs events")
        events = [tuple(GroundedMove.from_raw(raw) for raw in event)
                  for event in raw_events]
        if any(not event for event in events):
            raise ValueError("grounded action event requires at least one move")

        nodes, _ = self.policy.graph_encoder(graph)
        containers: list[GroundedContainer] = []
        positions: dict[GroundedContainer, int] = {}
        for event in events:
            for move in event:
                for container in (move.source, move.sink):
                    if container not in positions:
                        positions[container] = len(containers)
                        containers.append(container)
        embeddings = self.policy.encode_containers(
            nodes, graph.atom_maps, containers,
        )
        tokens = []
        for event in events:
            move_vectors = [
                self.policy.encode_move(
                    embeddings[positions[move.source]],
                    embeddings[positions[move.sink]],
                )
                for move in event
            ]
            # Sort each channel before reduction so floating-point addition
            # follows the same order for every permutation of the moves.
            ordered = torch.sort(torch.stack(move_vectors, dim=0), dim=0).values
            tokens.append(ordered.sum(dim=0))
        return torch.stack(tokens, dim=0)
