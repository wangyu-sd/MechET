"""Direction-conditioned grounded policy for PR12 R1-P1."""
from __future__ import annotations
import torch
from torch import nn
from ..schema import EventDirection
from .grounded_event_policy import GroundedElectronFlowPolicy

_DIRECTION_TO_INDEX = {
    EventDirection.CHEMICAL_FORWARD.value: 0,
    EventDirection.RETROSYNTHETIC_INVERSE.value: 1,
    EventDirection.DOMAIN_NATIVE.value: 2,
}

class DirectionalGroundedElectronFlowPolicy(GroundedElectronFlowPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.direction_embedding = nn.Embedding(len(_DIRECTION_TO_INDEX), self.hidden_dim)
        self.direction_fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(self.hidden_dim),
        )

    def encode_directional_observation(self, graph, *, event_depth, remaining_budget, direction):
        nodes, context, _ = super().encode_observation(
            graph, event_depth=event_depth, remaining_budget=remaining_budget
        )
        value = direction.value if isinstance(direction, EventDirection) else str(direction)
        if value not in _DIRECTION_TO_INDEX:
            raise ValueError(f"unsupported event direction: {value}")
        index = torch.tensor(_DIRECTION_TO_INDEX[value], dtype=torch.long, device=context.device)
        context = self.direction_fusion(
            torch.cat((context, self.direction_embedding(index)), dim=-1)
        )
        prefix = torch.tanh(self.prefix_init(context))
        return nodes, context, prefix
