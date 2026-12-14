"""Map-invariant local chemical site descriptors."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any, Mapping

from rdkit import Chem

from ..features import SITE_DESCRIPTOR_RADIUS, SITE_HASH_BYTES
from .rdkit_backend import parse_smiles


def _bond_order(bond: Chem.Bond) -> float:
    return float(bond.GetBondTypeAsDouble())


def _atom_signature(
    mol: Chem.Mol,
    atom: Chem.Atom,
    *,
    radius: int,
) -> tuple[Any, ...]:
    frontier = {atom.GetIdx()}
    visited = set()
    shells: list[tuple[Any, ...]] = []

    for depth in range(radius + 1):
        rows = []
        next_frontier = set()
        for index in sorted(frontier):
            current = mol.GetAtomWithIdx(index)
            neighbours = []
            for neighbour in current.GetNeighbors():
                bond = mol.GetBondBetweenAtoms(index, neighbour.GetIdx())
                neighbours.append(
                    (
                        int(neighbour.GetAtomicNum()),
                        int(neighbour.GetFormalCharge()),
                        int(neighbour.GetIsAromatic()),
                        round(_bond_order(bond), 3),
                    )
                )
                if neighbour.GetIdx() not in visited:
                    next_frontier.add(neighbour.GetIdx())
            rows.append(
                (
                    int(current.GetAtomicNum()),
                    int(current.GetFormalCharge()),
                    int(current.GetTotalNumHs()),
                    int(current.GetIsAromatic()),
                    int(current.GetNumRadicalElectrons()),
                    tuple(sorted(neighbours)),
                )
            )
        shells.append(tuple(sorted(rows)))
        visited.update(frontier)
        frontier = next_frontier - visited
        if not frontier:
            break
    return tuple(shells)


def _hash_to_int(payload: Any) -> int:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return int.from_bytes(
        hashlib.sha256(text.encode("utf-8")).digest()[:SITE_HASH_BYTES],
        "big",
    )


@lru_cache(maxsize=128)
def _mapped_context(mapped_smiles: str):
    mol = parse_smiles(mapped_smiles)
    by_map = {
        int(atom.GetAtomMapNum()): atom
        for atom in mol.GetAtoms()
        if int(atom.GetAtomMapNum()) > 0
    }
    return mol, by_map


@lru_cache(maxsize=65536)
def _cached_container_site_code(
    mapped_smiles: str,
    kind: str,
    maps: tuple[int, ...],
    radius: int,
) -> int:
    mol, by_map = _mapped_context(mapped_smiles)
    missing = [value for value in maps if value not in by_map]
    if missing:
        raise ValueError(f"site container references absent maps: {missing}")

    atoms = [by_map[value] for value in maps]
    atom_signatures = sorted(
        (_atom_signature(mol, atom, radius=radius) for atom in atoms),
        key=repr,
    )
    selected = set(maps)
    internal_bonds = []
    for bond in mol.GetBonds():
        left = int(bond.GetBeginAtom().GetAtomMapNum())
        right = int(bond.GetEndAtom().GetAtomMapNum())
        if left in selected and right in selected:
            left_sig = _atom_signature(mol, by_map[left], radius=radius)
            right_sig = _atom_signature(mol, by_map[right], radius=radius)
            internal_bonds.append(
                (
                    tuple(sorted((left_sig, right_sig), key=repr)),
                    round(_bond_order(bond), 3),
                )
            )

    return _hash_to_int(
        {
            "kind": kind,
            "atoms": atom_signatures,
            "internal_bonds": sorted(internal_bonds, key=repr),
        }
    )


def container_site_code(
    mapped_smiles: str,
    container: Mapping[str, Any] | None,
    *,
    radius: int = SITE_DESCRIPTOR_RADIUS,
) -> int | None:
    """Return a map-renumbering-invariant code for a source/sink container."""
    if not container:
        return None
    kind = str(container.get("kind") or "NONE")
    maps = tuple(int(value) for value in container.get("atoms") or ())
    if not maps:
        return _hash_to_int({"kind": kind})
    return _cached_container_site_code(mapped_smiles, kind, maps, radius)
