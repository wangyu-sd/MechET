"""2D graph featurization for normalized CRN states.

This module returns plain Python records. PyTorch conversion lives in the model
layer so dataset preprocessing remains auditable and framework-independent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from rdkit import Chem

from ..schema import ReactionState, Species


@dataclass(frozen=True)
class StateGraphFeatures:
    state_id: str
    atom_features: tuple[tuple[int, ...], ...]
    edge_index: tuple[tuple[int, int], ...]
    edge_features: tuple[tuple[int, ...], ...]
    molecule_index: tuple[int, ...]
    domain: str
    context_tokens: tuple[str, ...]
    context_numeric: tuple[float, ...]

    @property
    def num_atoms(self) -> int:
        return len(self.atom_features)


def _charge_bucket(value: int) -> int:
    return max(-6, min(6, int(value))) + 6


def _atom_row(atom: Chem.Atom) -> tuple[int, ...]:
    return (
        min(118, int(atom.GetAtomicNum())),
        _charge_bucket(atom.GetFormalCharge()),
        min(8, int(atom.GetDegree())),
        min(8, int(atom.GetTotalNumHs())),
        int(atom.GetIsAromatic()),
        min(4, int(atom.GetNumRadicalElectrons())),
        min(7, int(atom.GetChiralTag())),
        min(15, int(atom.GetHybridization())),
    )


def _edge_row(bond: Chem.Bond) -> tuple[int, ...]:
    return (
        min(31, max(0, int(bond.GetBondType()))),
        int(bond.GetIsConjugated()),
        int(bond.IsInRing()),
        min(7, int(bond.GetStereo())),
    )


def _context_tokens(state: ReactionState) -> tuple[str, ...]:
    context = state.context
    tokens: list[str] = []
    if context.phase:
        tokens.append(f"phase:{context.phase}")
    tokens.extend(f"solvent:{item}" for item in context.solvent)
    tokens.extend(f"catalyst:{item}" for item in context.catalyst)
    tokens.extend(f"additive:{item}" for item in context.additives)
    if context.ionization_mode:
        tokens.append(f"ionization:{context.ionization_mode}")
    if context.precursor_adduct:
        tokens.append(f"adduct:{context.precursor_adduct}")
    if context.instrument_family:
        tokens.append(f"instrument:{context.instrument_family}")
    return tuple(sorted(tokens))


def _context_numeric(state: ReactionState) -> tuple[float, ...]:
    context = state.context
    temperature = (
        float(context.temperature_k) / 1000.0
        if context.temperature_k is not None
        else 0.0
    )
    pressure = (
        math.log1p(max(0.0, float(context.pressure_pa))) / 20.0
        if context.pressure_pa is not None
        else 0.0
    )
    collision = (
        float(context.collision_energy) / 100.0
        if context.collision_energy is not None
        else 0.0
    )
    return (
        temperature,
        float(context.temperature_k is not None),
        pressure,
        float(context.pressure_pa is not None),
        collision,
        float(context.collision_energy is not None),
    )


def featurize_state(
    state: ReactionState,
    species_lookup: Mapping[str, Species],
) -> StateGraphFeatures:
    atoms: list[tuple[int, ...]] = []
    edges: list[tuple[int, int]] = []
    edge_rows: list[tuple[int, ...]] = []
    molecule_index: list[int] = []
    molecule_counter = 0

    for instance in state.species:
        species = species_lookup[instance.species_id]
        for _ in range(instance.count):
            mol = Chem.MolFromSmiles(species.canonical_smiles)
            if mol is None:
                raise ValueError(
                    f"cannot featurize invalid canonical species "
                    f"{species.species_id}: {species.canonical_smiles}"
                )
            offset = len(atoms)
            for atom in mol.GetAtoms():
                atoms.append(_atom_row(atom))
                molecule_index.append(molecule_counter)
            for bond in mol.GetBonds():
                row = _edge_row(bond)
                left = offset + bond.GetBeginAtomIdx()
                right = offset + bond.GetEndAtomIdx()
                edges.extend(((left, right), (right, left)))
                edge_rows.extend((row, row))
            molecule_counter += 1

    if not atoms:
        raise ValueError("cannot featurize an empty ReactionState")

    return StateGraphFeatures(
        state_id=state.state_id,
        atom_features=tuple(atoms),
        edge_index=tuple(edges),
        edge_features=tuple(edge_rows),
        molecule_index=tuple(molecule_index),
        domain=state.context.domain.value,
        context_tokens=_context_tokens(state),
        context_numeric=_context_numeric(state),
    )
