"""Shared grounded action encoder with masked transition and future heads."""

from __future__ import annotations

import copy

from rdkit import Chem
import torch
from torch import nn
import torch.nn.functional as F

from ..grounded_actions import GroundedMove
from ..training.pr15_masked_future import MaskedFutureExample
from .directional_grounded_event_policy import DirectionalGroundedElectronFlowPolicy
from .grounded_graph import build_grounded_graph


def canonical_state_key(mapped_smiles: str) -> str:
    """Canonical chemical identity for duplicate-positive state matching."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(mapped_smiles, params)
    if molecule is None:
        raise ValueError("invalid target chemical state")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    remove_h = Chem.RemoveHsParameters()
    remove_h.showWarnings = False
    return Chem.MolToSmiles(Chem.RemoveHs(molecule, remove_h), canonical=True,
                            isomericSmiles=True)


def duplicate_aware_contrastive_loss(
    predictions: torch.Tensor, targets: torch.Tensor, keys: list[str],
    temperature: float,
) -> torch.Tensor | None:
    """Treat equal chemical targets as joint positives in a local batch."""
    if (predictions.ndim != 2 or targets.shape != predictions.shape
            or len(keys) != predictions.shape[0] or not 0 < temperature <= 1
            or any(not isinstance(key, str) or not key for key in keys)):
        raise ValueError("invalid contrastive batch or temperature")
    if len(set(keys)) < 2:
        return None
    logits = (F.normalize(predictions, dim=-1)
              @ F.normalize(targets.detach(), dim=-1).T) / temperature
    positive = torch.tensor(
        [[left == right for right in keys] for left in keys],
        dtype=torch.bool, device=logits.device,
    )
    positive_logits = logits.masked_fill(~positive, -torch.inf)
    return (torch.logsumexp(logits, dim=1)
            - torch.logsumexp(positive_logits, dim=1)).mean()


class DirectionalCRNPretrainSmall(nn.Module):
    """One online graph/action policy and a frozen EMA state target encoder."""

    def __init__(self, *, hidden_dim: int = 64, graph_layers: int = 2,
                 dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dim < 8 or graph_layers < 1:
            raise ValueError("invalid small CRN model capacity")
        self.hidden_dim = hidden_dim
        self.policy = DirectionalGroundedElectronFlowPolicy(
            hidden_dim=hidden_dim, num_graph_layers=graph_layers,
            dropout=dropout, max_event_moves=6,
        )
        self.target_encoder = copy.deepcopy(self.policy.graph_encoder)
        self.target_encoder.requires_grad_(False)
        self.target_encoder.eval()
        self.transition_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.SiLU(),
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
        )
        self.future_horizon = nn.Embedding(3, hidden_dim)
        self.future_head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.SiLU(),
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def _context_action(self, row: MaskedFutureExample) -> tuple[torch.Tensor, torch.Tensor]:
        view = row.transition.model_view
        graph = build_grounded_graph(view["current_mapped_smiles"], None)
        nodes, context, _ = self.policy.encode_directional_observation(
            graph, event_depth=view["event_depth"],
            remaining_budget=view["remaining_budget"],
            direction=view["direction"],
        )
        moves = tuple(GroundedMove.from_raw(raw) for raw in row.transition.gold_moves)
        if not moves:
            raise ValueError("world model requires a grounded gold action")
        sources = self.policy.encode_containers(
            nodes, graph.atom_maps, [move.source for move in moves])
        sinks = self.policy.encode_containers(
            nodes, graph.atom_maps, [move.sink for move in moves])
        action = torch.stack([
            self.policy.encode_move(source, sink)
            for source, sink in zip(sources, sinks, strict=True)
        ]).mean(dim=0)
        return context, action

    def predicted_states(self, row: MaskedFutureExample,
                         ) -> tuple[torch.Tensor, torch.Tensor]:
        context, action = self._context_action(row)
        transition = self.transition_head(torch.cat((context, action)))
        horizon = self.future_horizon.weight[2]
        future = self.future_head(torch.cat((context, action, horizon)))
        return transition, future

    def transition_prediction(self, row: MaskedFutureExample) -> torch.Tensor:
        return self.predicted_states(row)[0]

    def future_prediction(self, row: MaskedFutureExample) -> torch.Tensor:
        return self.predicted_states(row)[1]

    @torch.no_grad()
    def target_embedding(self, mapped_smiles: str) -> torch.Tensor:
        graph = build_grounded_graph(mapped_smiles, None)
        return self.target_encoder(graph)[1]

    @torch.no_grad()
    def update_target_encoder(self, *, decay: float) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        for target, online in zip(self.target_encoder.parameters(),
                                  self.policy.graph_encoder.parameters(), strict=True):
            target.lerp_(online.detach(), 1 - decay)
