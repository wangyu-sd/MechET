"""Anchor-conditioned mapped graph encoder for direct electron-flow policies.

Private atom maps are used only to align current nodes to the original product
anchor and to gather the selected source/sink node embeddings. Their integer
values are never embedded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from rdkit import Chem


@dataclass(frozen=True)
class GroundedGraph:
    atom_features: tuple[tuple[int, ...], ...]
    edge_index: tuple[tuple[int, int], ...]
    edge_features: tuple[tuple[int, ...], ...]
    alignment_features: tuple[tuple[float, ...], ...]
    atom_maps: tuple[int, ...]


def _charge_bucket(value: int) -> int:
    return max(-6, min(6, int(value))) + 6


def _parse(mapped_smiles: str) -> Chem.Mol:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(str(mapped_smiles or ""), params)
    if mol is None:
        raise ValueError("invalid mapped molecular state")
    maps = [int(atom.GetAtomMapNum()) for atom in mol.GetAtoms()]
    if any(value <= 0 for value in maps) or len(maps) != len(set(maps)):
        raise ValueError("grounded graph requires unique positive private maps")
    return mol


def _bond_dict(mol: Chem.Mol, atom: Chem.Atom) -> dict[int, float]:
    output = {}
    for neighbour in atom.GetNeighbors():
        bond = mol.GetBondBetweenAtoms(atom.GetIdx(), neighbour.GetIdx())
        output[int(neighbour.GetAtomMapNum())] = float(
            bond.GetBondTypeAsDouble()
        )
    return output


def build_grounded_graph(
    current_mapped_smiles: str,
    anchor_mapped_smiles: str | None,
) -> GroundedGraph:
    current = _parse(current_mapped_smiles)
    anchor_by_map = {}
    if anchor_mapped_smiles:
        anchor = _parse(anchor_mapped_smiles)
        anchor_by_map = {
            int(atom.GetAtomMapNum()): atom for atom in anchor.GetAtoms()
        }

    atom_rows = []
    alignment_rows = []
    maps = []
    for atom in current.GetAtoms():
        atom_map = int(atom.GetAtomMapNum())
        maps.append(atom_map)
        atom_rows.append(
            (
                min(118, int(atom.GetAtomicNum())),
                _charge_bucket(atom.GetFormalCharge()),
                min(8, int(atom.GetDegree())),
                min(8, int(atom.GetTotalNumHs())),
                int(atom.GetIsAromatic()),
                min(4, int(atom.GetNumRadicalElectrons())),
                min(7, int(atom.GetChiralTag())),
                min(15, int(atom.GetHybridization())),
            )
        )
        ref = anchor_by_map.get(atom_map)
        if ref is None:
            alignment_rows.append((0.0,) * 8)
            continue
        current_bonds = _bond_dict(current, atom)
        anchor_bonds = _bond_dict(anchor, ref)
        keys = set(current_bonds) | set(anchor_bonds)
        bond_delta = sum(
            abs(current_bonds.get(key, 0.0) - anchor_bonds.get(key, 0.0))
            for key in keys
        )
        alignment_rows.append(
            (
                1.0,
                float(atom.GetFormalCharge() - ref.GetFormalCharge()) / 6.0,
                float(atom.GetDegree() - ref.GetDegree()) / 8.0,
                float(atom.GetTotalNumHs() - ref.GetTotalNumHs()) / 8.0,
                float(int(atom.GetIsAromatic()) - int(ref.GetIsAromatic())),
                float(
                    atom.GetNumRadicalElectrons()
                    - ref.GetNumRadicalElectrons()
                )
                / 4.0,
                min(float(bond_delta) / 8.0, 1.0),
                float(atom.GetAtomicNum() == ref.GetAtomicNum()),
            )
        )

    edges = []
    edge_rows = []
    for bond in current.GetBonds():
        row = (
            min(31, max(0, int(bond.GetBondType()))),
            int(bond.GetIsConjugated()),
            int(bond.IsInRing()),
            min(7, int(bond.GetStereo())),
        )
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend(((left, right), (right, left)))
        edge_rows.extend((row, row))

    return GroundedGraph(
        atom_features=tuple(atom_rows),
        edge_index=tuple(edges),
        edge_features=tuple(edge_rows),
        alignment_features=tuple(alignment_rows),
        atom_maps=tuple(maps),
    )


class GroundedMessageLayer(nn.Module):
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
                    dtype=nodes.dtype,
                    device=nodes.device,
                ),
            )
        aggregate = aggregate / degree.clamp_min(1.0).sqrt()
        return self.norm(
            nodes + self.update(torch.cat((nodes, aggregate), dim=-1))
        )


class GroundedGraphEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        dropout: float = 0.1,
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
        self.alignment_projection = nn.Linear(8, hidden_dim, bias=False)
        self.layers = nn.ModuleList(
            GroundedMessageLayer(hidden_dim, dropout)
            for _ in range(num_layers)
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        graph: GroundedGraph,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.atom_embeddings[0].weight.device
        atoms = torch.tensor(
            graph.atom_features,
            dtype=torch.long,
            device=device,
        )
        alignment = torch.tensor(
            graph.alignment_features,
            dtype=torch.float32,
            device=device,
        )
        nodes = sum(
            embedding(atoms[:, column])
            for column, embedding in enumerate(self.atom_embeddings)
        )
        nodes = nodes + self.alignment_projection(alignment)

        if graph.edge_index:
            edge_index = torch.tensor(
                graph.edge_index,
                dtype=torch.long,
                device=device,
            ).T
            edge_features = torch.tensor(
                graph.edge_features,
                dtype=torch.long,
                device=device,
            )
            edges = sum(
                embedding(edge_features[:, column])
                for column, embedding in enumerate(self.edge_embeddings)
            )
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
            edges = nodes.new_zeros((0, self.hidden_dim))

        for layer in self.layers:
            nodes = layer(nodes, edge_index, edges)
        return nodes, self.readout(nodes.mean(dim=0))
