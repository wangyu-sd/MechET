"""Frozen input/output graph features for PR15 B0 reaction classification."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
import torch

from .reaction_tasks import parse_reaction_smiles
from ..models.grounded_graph import GroundedGraph, GroundedGraphEncoder, build_grounded_graph


def _mapped_graph(molecules: tuple[str, ...]) -> GroundedGraph:
    if not molecules:
        raise ValueError("reaction graph side is empty")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(".".join(molecules), params)
    if molecule is None:
        raise ValueError("invalid reaction graph side")
    for index, atom in enumerate(molecule.GetAtoms(), start=1):
        atom.SetAtomMapNum(index)
    return build_grounded_graph(Chem.MolToSmiles(molecule, canonical=False), None)


def reaction_graphs(reaction_smiles: str) -> tuple[GroundedGraph, GroundedGraph]:
    """Parse only reaction chemistry, then assign private temporary graph maps."""
    reactants, reagents, products = parse_reaction_smiles(reaction_smiles)
    return (_mapped_graph(tuple(sorted(reactants + reagents))),
            _mapped_graph(products))


@torch.no_grad()
def frozen_graph_pair_feature(encoder: GroundedGraphEncoder,
                              source: GroundedGraph,
                              target: GroundedGraph) -> np.ndarray:
    """Concatenate input, output and output-minus-input pooled graph states."""
    if encoder.training:
        raise ValueError("frozen reaction encoder must be in evaluation mode")
    input_state = encoder(source)[1]
    output_state = encoder(target)[1]
    feature = torch.cat((input_state, output_state, output_state - input_state))
    if not bool(torch.isfinite(feature).all()):
        raise ValueError("nonfinite frozen reaction representation")
    return feature.detach().cpu().numpy().astype(np.float32, copy=False)


def frozen_reaction_feature(encoder: GroundedGraphEncoder,
                            reaction_smiles: str) -> np.ndarray:
    """Build a reaction pair and encode it without updating the encoder."""
    return frozen_graph_pair_feature(encoder, *reaction_graphs(reaction_smiles))
