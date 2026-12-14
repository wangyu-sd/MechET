"""Graph-delta consistency checks for externally curated elementary steps."""

from __future__ import annotations

import re
from typing import Any, Mapping

from rdkit import Chem

from ..chemistry.rdkit_backend import parse_smiles


_ARROW_ENDPOINT_RE = re.compile(r"\d+")


def _mapped_atom_table(smiles: str) -> dict[int, tuple[int, int, int]]:
    mol = parse_smiles(smiles)
    output = {}
    for atom in mol.GetAtoms():
        atom_map = int(atom.GetAtomMapNum())
        if atom_map <= 0:
            continue
        if atom_map in output:
            raise ValueError(f"duplicate atom map: {atom_map}")
        output[atom_map] = (
            int(atom.GetAtomicNum()),
            int(atom.GetFormalCharge()),
            int(atom.GetNumRadicalElectrons()),
        )
    return output


def _mapped_bonds(smiles: str) -> dict[tuple[int, int], float]:
    mol = parse_smiles(smiles)
    output = {}
    for bond in mol.GetBonds():
        left = int(bond.GetBeginAtom().GetAtomMapNum())
        right = int(bond.GetEndAtom().GetAtomMapNum())
        if left <= 0 or right <= 0:
            continue
        pair = tuple(sorted((left, right)))
        output[pair] = float(bond.GetBondTypeAsDouble())
    return output


def audit_elementary_transition(
    *,
    smirks: str,
    arrow_codes: str,
) -> dict[str, Any]:
    reactants, products = smirks.split(">>", 1)
    source_atoms = _mapped_atom_table(reactants)
    target_atoms = _mapped_atom_table(products)
    source_bonds = _mapped_bonds(reactants)
    target_bonds = _mapped_bonds(products)

    shared_maps = set(source_atoms) & set(target_atoms)
    element_mismatches = sorted(
        atom_map
        for atom_map in shared_maps
        if source_atoms[atom_map][0] != target_atoms[atom_map][0]
    )

    changed_atoms = {
        atom_map
        for atom_map in shared_maps
        if source_atoms[atom_map][1:] != target_atoms[atom_map][1:]
    }
    changed_bonds = {
        pair
        for pair in set(source_bonds) | set(target_bonds)
        if source_bonds.get(pair, 0.0) != target_bonds.get(pair, 0.0)
    }
    delta_maps = set(changed_atoms)
    for pair in changed_bonds:
        delta_maps.update(pair)

    arrow_maps = {
        int(value)
        for value in _ARROW_ENDPOINT_RE.findall(str(arrow_codes or ""))
    }
    missing_arrow_maps = sorted(arrow_maps - set(source_atoms))
    uncovered_delta_maps = sorted(delta_maps - arrow_maps)

    return {
        "mapped_source_atoms": len(source_atoms),
        "mapped_target_atoms": len(target_atoms),
        "shared_mapped_atoms": len(shared_maps),
        "source_only_maps": sorted(set(source_atoms) - set(target_atoms)),
        "target_only_maps": sorted(set(target_atoms) - set(source_atoms)),
        "element_mismatches": element_mismatches,
        "changed_atom_maps": sorted(changed_atoms),
        "changed_bonds": [
            {
                "atoms": list(pair),
                "source_order": source_bonds.get(pair, 0.0),
                "target_order": target_bonds.get(pair, 0.0),
            }
            for pair in sorted(changed_bonds)
        ],
        "arrow_maps": sorted(arrow_maps),
        "missing_arrow_maps": missing_arrow_maps,
        "uncovered_delta_maps": uncovered_delta_maps,
        "partial_mapping": (
            any(atom.GetAtomMapNum() <= 0 for atom in parse_smiles(reactants).GetAtoms())
            or any(atom.GetAtomMapNum() <= 0 for atom in parse_smiles(products).GetAtoms())
        ),
        "passes_consistency": not (
            element_mismatches
            or missing_arrow_maps
            or uncovered_delta_maps
        ),
    }
