"""Action-conditioned fixed-fingerprint transition pilot for PR15 A2."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from ..grounded_actions import GroundedMove
from ..training.pr15_masked_transition import MaskedTransitionExample
from .directional_grounded_event_policy import DirectionalGroundedElectronFlowPolicy
from .grounded_graph import build_grounded_graph


@lru_cache(maxsize=8)
def _generator(bits: int):
    if bits < 64 or bits & (bits - 1):
        raise ValueError("fingerprint bits must be a power of two >=64")
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)


def successor_fingerprint(mapped_smiles: str, *, bits: int = 512) -> torch.Tensor:
    """Return a fixed map-independent target; no learned teacher can collapse."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(mapped_smiles, params)
    if mol is None:
        raise ValueError("invalid successor molecular state")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    mol = Chem.RemoveHs(mol)
    array = np.zeros((bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(_generator(bits).GetFingerprint(mol), array)
    return torch.from_numpy(array.astype(np.float32))


class DirectionalReactionWorldPilot(nn.Module):
    """One shared current-state encoder for action and successor-bit losses."""

    def __init__(self, *, hidden_dim: int = 64, graph_layers: int = 2,
                 dropout: float = 0.1, fingerprint_bits: int = 512) -> None:
        super().__init__()
        _generator(fingerprint_bits)
        self.fingerprint_bits = fingerprint_bits
        self.policy = DirectionalGroundedElectronFlowPolicy(
            hidden_dim=hidden_dim, num_graph_layers=graph_layers,
            dropout=dropout, max_event_moves=6,
        )
        self.transition_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(),
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, fingerprint_bits),
        )

    def transition_logits(self, row: MaskedTransitionExample,
                          *, condition_on_action: bool = True) -> torch.Tensor:
        view = row.model_view
        graph = build_grounded_graph(view["current_mapped_smiles"], None)
        nodes, context, _ = self.policy.encode_directional_observation(
            graph, event_depth=view["event_depth"],
            remaining_budget=view["remaining_budget"],
            direction=view["direction"],
        )
        moves = tuple(GroundedMove.from_raw(raw) for raw in row.gold_moves)
        source = self.policy.encode_containers(
            nodes, graph.atom_maps, [move.source for move in moves])
        sink = self.policy.encode_containers(
            nodes, graph.atom_maps, [move.sink for move in moves])
        action = torch.stack([
            self.policy.encode_move(left, right)
            for left, right in zip(source, sink, strict=True)
        ]).mean(dim=0)
        if not condition_on_action:
            action = action * 0.0
        return self.transition_head(torch.cat((context, action), dim=-1))


def observed_transition_loss(
    model: DirectionalReactionWorldPilot,
    row: MaskedTransitionExample, *, condition_on_action: bool = True,
) -> torch.Tensor | None:
    """Supervise only rows whose recorded successor matches executor replay."""
    if row.observed_successor_mapped_smiles is None:
        return None
    logits = model.transition_logits(row, condition_on_action=condition_on_action)
    target = successor_fingerprint(
        row.observed_successor_mapped_smiles,
        bits=model.fingerprint_bits,
    ).to(device=logits.device, dtype=logits.dtype)
    positives = float(target.sum())
    if positives < 1:
        raise ValueError("successor fingerprint has no positive bits")
    weight = min(20.0, (target.numel() - positives) / positives)
    return F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=logits.new_tensor(weight))
