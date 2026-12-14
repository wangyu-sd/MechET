"""RDKit normalization helpers.

RDKit is intentionally optional. The core CRN ontology does not depend on it,
but the first source adapters use RDKit for molecular parsing and canonical
identity.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable

from rdkit import Chem

from ..ids import stable_hash, stable_multiset_hash
from ..schema import Context, ReactionState, Species, SpeciesInstance


def parse_smiles(smiles: str, *, remove_hs: bool = False) -> Chem.Mol:
    params = Chem.SmilesParserParams()
    params.removeHs = remove_hs
    mol = Chem.MolFromSmiles(str(smiles or ""), params)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    return mol


def clear_atom_maps(mol: Chem.Mol) -> Chem.Mol:
    copied = Chem.Mol(mol)
    for atom in copied.GetAtoms():
        atom.SetAtomMapNum(0)
    return copied


def canonical_unmapped_smiles(smiles: str) -> str:
    mol = clear_atom_maps(parse_smiles(smiles))
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def atom_maps(smiles: str) -> tuple[int, ...]:
    mol = parse_smiles(smiles)
    maps = tuple(int(atom.GetAtomMapNum()) for atom in mol.GetAtoms())
    if any(value <= 0 for value in maps) or len(set(maps)) != len(maps):
        raise ValueError("mapped state requires unique positive atom-map handles")
    return maps


def split_mapped_components(smiles: str) -> tuple[Chem.Mol, ...]:
    mol = parse_smiles(smiles)
    return tuple(
        Chem.GetMolFrags(
            mol,
            asMols=True,
            sanitizeFrags=True,
        )
    )


def species_from_component(component: Chem.Mol) -> Species:
    unmapped = clear_atom_maps(component)
    Chem.SanitizeMol(unmapped)
    canonical = Chem.MolToSmiles(unmapped, canonical=True, isomericSmiles=True)
    charge = sum(int(atom.GetFormalCharge()) for atom in unmapped.GetAtoms())
    radical_electrons = sum(
        int(atom.GetNumRadicalElectrons()) for atom in unmapped.GetAtoms()
    )
    multiplicity = radical_electrons + 1 if radical_electrons else None
    species_id = stable_hash(
        {
            "canonical_smiles": canonical,
            "formal_charge": charge,
            "multiplicity": multiplicity,
        },
        prefix="species",
    )
    return Species(
        species_id=species_id,
        canonical_smiles=canonical,
        formal_charge=charge,
        multiplicity=multiplicity,
    )


def mapped_state_to_records(
    mapped_smiles: str,
    *,
    context: Context,
) -> tuple[tuple[Species, ...], ReactionState]:
    components = split_mapped_components(mapped_smiles)
    items = [species_from_component(component) for component in components]
    items.sort(key=lambda item: (item.species_id, item.canonical_smiles))
    state_id = stable_multiset_hash(
        [item.species_id for item in items],
        context=context.semantic_identity(),
        prefix="state",
    )
    instances = tuple(
        SpeciesInstance(
            instance_id=f"{state_id}:{index:03d}",
            species_id=item.species_id,
        )
        for index, item in enumerate(items)
    )
    unique_species = {item.species_id: item for item in items}
    return tuple(unique_species.values()), ReactionState(
        state_id=state_id,
        species=instances,
        context=context,
    )


def diff_state_instances(
    source: ReactionState,
    target: ReactionState,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return source instances consumed and target instances produced."""
    source_by_species: dict[str, deque[str]] = defaultdict(deque)
    target_by_species: dict[str, deque[str]] = defaultdict(deque)
    for item in source.species:
        for _ in range(item.count):
            source_by_species[item.species_id].append(item.instance_id)
    for item in target.species:
        for _ in range(item.count):
            target_by_species[item.species_id].append(item.instance_id)

    for species_id in set(source_by_species) & set(target_by_species):
        common = min(
            len(source_by_species[species_id]),
            len(target_by_species[species_id]),
        )
        for _ in range(common):
            source_by_species[species_id].popleft()
            target_by_species[species_id].popleft()

    consumed = tuple(
        instance
        for species_id in sorted(source_by_species)
        for instance in source_by_species[species_id]
    )
    produced = tuple(
        instance
        for species_id in sorted(target_by_species)
        for instance in target_by_species[species_id]
    )
    return consumed, produced


def project_mapped_state(smiles: str, allowed_maps: Iterable[int]) -> str:
    """Remove not-yet-introduced atoms from a mapped inverse-control state."""
    allowed = {int(value) for value in allowed_maps}
    mol = parse_smiles(smiles)
    removable = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if int(atom.GetAtomMapNum()) not in allowed
    ]
    rw = Chem.RWMol(mol)
    for index in sorted(removable, reverse=True):
        rw.RemoveAtom(index)
    projected = rw.GetMol()
    Chem.SanitizeMol(projected)
    return Chem.MolToSmiles(projected, canonical=True, isomericSmiles=True)
