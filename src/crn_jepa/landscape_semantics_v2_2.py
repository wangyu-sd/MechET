"""Versioned PR18 semantic repair; frozen v1/v2.1 modules stay unchanged."""

from __future__ import annotations

from typing import Mapping, Sequence

from rdkit import Chem

from .grounded_actions import GroundedMove, canonicalize_lp_atom_move
from .ids import stable_hash
from .landscape_semantics import (
    LandscapeContext,
    LandscapeEventSignature,
    LandscapeMappedOccurrence,
    LandscapeStateIdentity,
    ResonanceEnumerationCensored,
    SymmetryEnumerationCensored,
    _bond_orders,
    _event_molecule_without_spectator_h,
    _mapped_molecule,
    _spectator_hydrogen_maps,
)


class LandscapeCanonicalizationCensored(ValueError):
    """No exact semantic identity can be certified for an RDKit form."""


def _canonical_species_v2_2(smiles: str) -> tuple[str, ...]:
    if not isinstance(smiles, str) or not smiles:
        raise ValueError("landscape state needs nonempty SMILES")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(smiles, params)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError("landscape state has invalid SMILES")
    for atom in molecule.GetAtoms():
        if atom.GetIsotope() or atom.GetNumRadicalElectrons():
            raise ValueError("isotope or radical outside landscape v2.2 scope")
        atom.SetAtomMapNum(0)
    Chem.SanitizeMol(molecule)
    remove_h = Chem.RemoveHsParameters()
    remove_h.showWarnings = False
    molecule = Chem.RemoveHs(molecule, remove_h, sanitize=True)
    species: list[str] = []
    for fragment in Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True):
        supplier = Chem.ResonanceMolSupplier(
            fragment, Chem.ALLOW_CHARGE_SEPARATION, maxStructs=1001)
        if len(supplier) > 1000:
            raise ResonanceEnumerationCensored(
                "landscape resonance structures exceed frozen ceiling")
        forms = tuple(supplier)
        if not forms or any(form is None or not isinstance(form, Chem.Mol)
                            for form in forms):
            raise LandscapeCanonicalizationCensored("RESONANCE_FORM_INVALID")
        try:
            species.append(min(
                Chem.MolToSmiles(form, canonical=True, isomericSmiles=True)
                for form in forms))
        except (RuntimeError, TypeError, ValueError) as error:
            raise LandscapeCanonicalizationCensored(
                "RESONANCE_FORM_INVALID") from error
    return tuple(sorted(species))


def canonical_occurrence_v2_2(
    occurrence_id: str,
    mapped_smiles: str,
    context: LandscapeContext,
    *,
    provenance: Mapping | None = None,
) -> LandscapeMappedOccurrence:
    """Return v1-compatible valid keys, or censor an unresolved RDKit form."""
    if not isinstance(occurrence_id, str) or not occurrence_id:
        raise ValueError("landscape occurrence needs an ID")
    if not isinstance(context, LandscapeContext):
        raise ValueError("landscape state requires explicit context")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(mapped_smiles, params)
    if molecule is None:
        raise ValueError("landscape occurrence has invalid SMILES")
    maps = tuple(atom.GetAtomMapNum() for atom in molecule.GetAtoms())
    if any(number <= 0 for number in maps) or len(set(maps)) != len(maps):
        raise ValueError("landscape occurrence requires unique positive atom maps")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise ValueError("landscape provenance must be a mapping")
    species = _canonical_species_v2_2(mapped_smiles)
    state = LandscapeStateIdentity(
        species, context,
        stable_hash({"species": species, "context": context.key},
                    prefix="landscape-state-v1", length=64))
    return LandscapeMappedOccurrence(
        occurrence_id, mapped_smiles, state, maps,
        {} if provenance is None else dict(provenance))


def _option_order_key(option: tuple) -> tuple:
    moves, atoms, bonds = option

    def order(value: str | None) -> tuple[int, str]:
        return (0, "") if value is None else (1, value)

    return (moves, atoms, tuple(
        (pair, order(before), order(after))
        for pair, before, after in bonds))


def event_signature_v2_2(
    source: LandscapeMappedOccurrence,
    target: LandscapeMappedOccurrence,
    raw_moves: Sequence[Mapping],
    *,
    direction: str = "chemical_forward",
    max_automorphisms: int = 100000,
) -> LandscapeEventSignature:
    """Minimize the v1 payload under a total v2.2 automorphism order."""
    if (direction != "chemical_forward"
            or type(max_automorphisms) is not int
            or max_automorphisms < 1
            or not isinstance(raw_moves, (tuple, list))
            or not 1 <= len(raw_moves) <= 2):
        raise ValueError("invalid landscape v2.2 direction, symmetry limit or FLOW cardinality")
    if source.state.context.key != target.state.context.key:
        raise ValueError("landscape context changed within an event")
    if set(source.atom_maps) != set(target.atom_maps):
        raise ValueError("landscape event changed mapped atom inventory")
    first = _mapped_molecule(source.mapped_smiles)
    last = _mapped_molecule(target.mapped_smiles)
    source_by_map = {atom.GetAtomMapNum(): atom for atom in first.GetAtoms()}
    target_by_map = {atom.GetAtomMapNum(): atom for atom in last.GetAtoms()}
    if any(source_by_map[number].GetAtomicNum() != target_by_map[number].GetAtomicNum()
           for number in source_by_map):
        raise ValueError("landscape event changed mapped atom element")
    if any(not isinstance(raw, Mapping)
           or raw.get("mode") not in (None, "FLOW")
           or type(raw.get("electrons", 2)) is not int
           or raw.get("electrons", 2) != 2
           for raw in raw_moves):
        raise ValueError("landscape v2.2 permits only two-electron FLOW moves")
    moves = tuple(canonicalize_lp_atom_move(GroundedMove.from_raw(raw))
                  for raw in raw_moves)
    if any(container.kind == "RADICAL_PAIR"
           for move in moves for container in (move.source, move.sink)):
        raise ValueError("radical FLOW container outside landscape v2.2")
    role_maps = {
        number for move in moves for container in (move.source, move.sink)
        for number in container.atom_maps
    }
    spectator_h = _spectator_hydrogen_maps(
        source_by_map, target_by_map, role_maps)
    first = _event_molecule_without_spectator_h(first, spectator_h)
    last = _event_molecule_without_spectator_h(last, spectator_h)
    source_by_map = {atom.GetAtomMapNum(): atom for atom in first.GetAtoms()}
    target_by_map = {atom.GetAtomMapNum(): atom for atom in last.GetAtoms()}
    map_to_index = {atom.GetAtomMapNum(): atom.GetIdx() for atom in first.GetAtoms()}
    for move in moves:
        for container in (move.source, move.sink):
            if any(number not in map_to_index for number in container.atom_maps):
                raise ValueError("landscape FLOW move references an absent atom")

    source_bonds = _bond_orders(first, map_to_index)
    target_bonds = _bond_orders(last, map_to_index)
    bond_changes = tuple(sorted(
        (pair, source_bonds.get(pair), target_bonds.get(pair))
        for pair in set(source_bonds) | set(target_bonds)
        if source_bonds.get(pair) != target_bonds.get(pair)
    ))
    atom_changes = tuple(sorted(
        (map_to_index[number], before.GetFormalCharge(), after.GetFormalCharge(),
         before.GetTotalNumHs(includeNeighbors=True),
         after.GetTotalNumHs(includeNeighbors=True))
        for number, before in source_by_map.items()
        for after in (target_by_map[number],)
        if (before.GetFormalCharge() != after.GetFormalCharge()
            or before.GetTotalNumHs(includeNeighbors=True)
            != after.GetTotalNumHs(includeNeighbors=True))
    ))

    for atom in first.GetAtoms():
        atom.SetAtomMapNum(0)
    ranks = tuple(Chem.CanonicalRankAtoms(
        first, breakTies=True, includeChirality=True,
        includeIsotopes=False))
    matches = first.GetSubstructMatches(
        first, uniquify=False, useChirality=True,
        maxMatches=max_automorphisms + 1)
    if len(matches) > max_automorphisms:
        raise SymmetryEnumerationCensored(
            "landscape source automorphism group exceeds frozen ceiling")
    if not matches:
        raise ValueError("landscape source has no identity automorphism")

    normalized_options = []
    for permutation in matches:
        def label(index: int) -> int:
            return ranks[permutation[index]]

        move_key = []
        for move in moves:
            roles = []
            for container in (move.source, move.sink):
                atoms = tuple(label(map_to_index[number])
                              for number in container.atom_maps)
                if container.kind in {"BOND", "RADICAL_PAIR"}:
                    atoms = tuple(sorted(atoms))
                roles.append((container.kind, atoms))
            move_key.append((roles[0], roles[1], move.electrons))
        transformed_atoms = tuple(sorted(
            (label(index), before_charge, after_charge, before_h, after_h)
            for index, before_charge, after_charge, before_h, after_h
            in atom_changes))
        transformed_bonds = tuple(sorted(
            (tuple(sorted((label(pair[0]), label(pair[1])))), before, after)
            for pair, before, after in bond_changes))
        normalized_options.append((tuple(sorted(move_key)),
                                   transformed_atoms, transformed_bonds))
    normalized = min(normalized_options, key=_option_order_key)
    payload = (direction, source.state.key, target.state.key,
               len(moves), normalized)
    return LandscapeEventSignature(
        stable_hash(payload, prefix="landscape-event-v2.2", length=64),
        source.state.key, target.state.key, len(moves), normalized)
