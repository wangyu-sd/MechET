"""PR18 v1 chemical identity, separate from private mapped occurrences.

The rules in this module are frozen before Exact-Landscape Phase 0. Changes to
chemical equivalence require a new semantic version and new result lineage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping, Sequence

from rdkit import Chem

from .grounded_actions import GroundedMove, canonicalize_lp_atom_move
from .ids import stable_hash


CANONICALIZATION_V1 = {
    "sanitize": True,
    "remove_hs_after_map_clear": True,
    "isomeric_smiles": True,
    "aromaticity": "rdkit_default",
    "resonance_flags": "ALLOW_CHARGE_SEPARATION",
    "resonance_max_structures": 1000,
    "event_nonreacting_explicit_h": "remove_after_role_binding",
    "symmetry": "complete_source_automorphisms_or_censored",
}


class ResonanceEnumerationCensored(ValueError):
    """A state cannot be assigned an exact v1 identity within the frozen ceiling."""


def _known_species(record: Mapping, field_name: str) -> tuple[str, ...] | None:
    value = record.get(field_name)
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError(f"landscape context {field_name} must be a species list")
    return tuple(sorted(value))


@dataclass(frozen=True)
class LandscapeContext:
    """Fixed chemical evidence: None means unknown, () means known absent."""

    domain: str
    phase: str | None = None
    solvent: tuple[str, ...] | None = None
    catalyst: tuple[str, ...] | None = None
    additives: tuple[str, ...] | None = None
    temperature_k: float | None = None
    pressure_pa: float | None = None

    def __post_init__(self) -> None:
        for name in ("temperature_k", "pressure_pa"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (int, float))
                                      or not math.isfinite(value)):
                raise ValueError(f"landscape {name} must be finite or unknown")

    @classmethod
    def from_evidence(cls, record: Mapping) -> "LandscapeContext":
        if not isinstance(record, Mapping):
            raise ValueError("landscape context evidence must be a mapping")
        domain = record.get("domain", "unknown")
        phase = record.get("phase")
        if not isinstance(domain, str) or not domain:
            raise ValueError("landscape domain must be a nonempty string")
        if phase is not None and not isinstance(phase, str):
            raise ValueError("landscape phase must be a string or unknown")
        for name in ("temperature_k", "pressure_pa"):
            value = record.get(name)
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (int, float))):
                raise ValueError(f"landscape {name} must be numeric or unknown")
        return cls(
            domain=domain, phase=phase,
            solvent=_known_species(record, "solvent"),
            catalyst=_known_species(record, "catalyst"),
            additives=_known_species(record, "additives"),
            temperature_k=record.get("temperature_k"),
            pressure_pa=record.get("pressure_pa"),
        )

    @property
    def key(self) -> str:
        return stable_hash({
            "domain": self.domain, "phase": self.phase,
            "solvent": self.solvent, "catalyst": self.catalyst,
            "additives": self.additives,
            "temperature_k": self.temperature_k,
            "pressure_pa": self.pressure_pa,
        }, prefix="landscape-context-v1", length=64)


def _canonical_species(smiles: str) -> tuple[str, ...]:
    if not isinstance(smiles, str) or not smiles:
        raise ValueError("landscape state needs nonempty SMILES")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(smiles, params)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError("landscape state has invalid SMILES")
    for atom in molecule.GetAtoms():
        if atom.GetIsotope() or atom.GetNumRadicalElectrons():
            raise ValueError("isotope or radical outside landscape v1 scope")
        atom.SetAtomMapNum(0)
    Chem.SanitizeMol(molecule)
    remove_h = Chem.RemoveHsParameters()
    remove_h.showWarnings = False
    molecule = Chem.RemoveHs(molecule, remove_h, sanitize=True)
    species = []
    for fragment in Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True):
        supplier = Chem.ResonanceMolSupplier(
            fragment, Chem.ALLOW_CHARGE_SEPARATION, maxStructs=1001)
        if len(supplier) > 1000:
            raise ResonanceEnumerationCensored(
                "landscape resonance structures exceed frozen ceiling")
        species.append(min(
            Chem.MolToSmiles(form, canonical=True, isomericSmiles=True)
            for form in supplier))
    return tuple(sorted(species))


@dataclass(frozen=True)
class LandscapeStateIdentity:
    species: tuple[str, ...]
    context: LandscapeContext
    key: str

    @classmethod
    def from_smiles(cls, smiles: str,
                    context: LandscapeContext) -> "LandscapeStateIdentity":
        if not isinstance(context, LandscapeContext):
            raise ValueError("landscape state requires explicit context")
        species = _canonical_species(smiles)
        return cls(species, context, stable_hash(
            {"species": species, "context": context.key},
            prefix="landscape-state-v1", length=64))


@dataclass(frozen=True)
class LandscapeMappedOccurrence:
    occurrence_id: str
    mapped_smiles: str
    state: LandscapeStateIdentity
    atom_maps: tuple[int, ...]
    provenance: Mapping = field(default_factory=dict)

    @classmethod
    def from_smiles(cls, occurrence_id: str, mapped_smiles: str,
                    context: LandscapeContext, *,
                    provenance: Mapping | None = None) -> "LandscapeMappedOccurrence":
        if not isinstance(occurrence_id, str) or not occurrence_id:
            raise ValueError("landscape occurrence needs an ID")
        params = Chem.SmilesParserParams()
        params.removeHs = False
        molecule = Chem.MolFromSmiles(mapped_smiles, params)
        if molecule is None:
            raise ValueError("landscape occurrence has invalid SMILES")
        maps = tuple(atom.GetAtomMapNum() for atom in molecule.GetAtoms())
        if any(number <= 0 for number in maps) or len(set(maps)) != len(maps):
            raise ValueError("landscape occurrence requires unique positive atom maps")
        state = LandscapeStateIdentity.from_smiles(mapped_smiles, context)
        if provenance is not None and not isinstance(provenance, Mapping):
            raise ValueError("landscape provenance must be a mapping")
        return cls(occurrence_id, mapped_smiles, state, maps,
                   {} if provenance is None else dict(provenance))


class SymmetryEnumerationCensored(ValueError):
    """The frozen exact symmetry ceiling was hit; no event ID was assigned."""


def _mapped_molecule(smiles: str) -> Chem.Mol:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(smiles, params)
    if molecule is None:
        raise ValueError("invalid mapped landscape occurrence")
    return molecule


def _event_molecule_without_spectator_h(
    molecule: Chem.Mol, hydrogen_maps: set[int],
) -> Chem.Mol:
    if not hydrogen_maps:
        return molecule
    normalized = Chem.Mol(molecule)
    for atom in normalized.GetAtoms():
        if atom.GetAtomMapNum() in hydrogen_maps:
            atom.SetAtomMapNum(0)
    params = Chem.RemoveHsParameters()
    params.removeMapped = False
    params.showWarnings = False
    result = Chem.RemoveHs(normalized, params, sanitize=True)
    if result.GetNumAtoms() != molecule.GetNumAtoms() - len(hydrogen_maps):
        raise ValueError("nonreacting explicit H could not be normalized")
    return result


def _spectator_hydrogen_maps(
    source_atoms: Mapping[int, Chem.Atom],
    target_atoms: Mapping[int, Chem.Atom],
    role_maps: set[int],
) -> set[int]:
    removable = set()
    for number, atom in source_atoms.items():
        if atom.GetAtomicNum() != 1 or number in role_maps:
            continue
        other = target_atoms[number]
        if atom.GetFormalCharge() or other.GetFormalCharge():
            continue
        if atom.GetDegree() != 1 or other.GetDegree() != 1:
            continue
        before = atom.GetNeighbors()[0]
        after = other.GetNeighbors()[0]
        if (before.GetAtomicNum() == 1
                or before.GetAtomMapNum() != after.GetAtomMapNum()
                or atom.GetBonds()[0].GetBondType()
                != other.GetBonds()[0].GetBondType()):
            continue
        removable.add(number)
    return removable


def _bond_orders(molecule: Chem.Mol, maps: Mapping[int, int]) -> dict[tuple[int, int], str]:
    return {
        tuple(sorted((maps[bond.GetBeginAtom().GetAtomMapNum()],
                      maps[bond.GetEndAtom().GetAtomMapNum()]))):
            str(bond.GetBondType())
        for bond in molecule.GetBonds()
    }


@dataclass(frozen=True)
class LandscapeEventSignature:
    """Chemical event identity modulo one global source-state automorphism."""

    key: str
    source_state_key: str
    target_state_key: str
    move_count: int
    normalized: tuple

    @classmethod
    def from_transition(
        cls,
        source: LandscapeMappedOccurrence,
        target: LandscapeMappedOccurrence,
        raw_moves: Sequence[Mapping],
        *,
        direction: str = "chemical_forward",
        max_automorphisms: int = 100000,
    ) -> "LandscapeEventSignature":
        if (direction != "chemical_forward"
                or type(max_automorphisms) is not int
                or max_automorphisms < 1
                or not isinstance(raw_moves, (tuple, list))
                or not 1 <= len(raw_moves) <= 2):
            raise ValueError("invalid landscape v1 direction, symmetry limit or FLOW cardinality")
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
            raise ValueError("landscape v1 permits only two-electron FLOW moves")
        moves = tuple(canonicalize_lp_atom_move(GroundedMove.from_raw(raw))
                      for raw in raw_moves)
        if any(container.kind == "RADICAL_PAIR"
               for move in moves for container in (move.source, move.sink)):
            raise ValueError("radical FLOW container outside landscape v1")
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

        # Map labels are private. Canonical ranks give one source labeling;
        # minimizing under *full* automorphisms removes its arbitrary ties.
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
        normalized = min(normalized_options)
        payload = (direction, source.state.key, target.state.key,
                   len(moves), normalized)
        return cls(stable_hash(payload, prefix="landscape-event-v1", length=64),
                   source.state.key, target.state.key, len(moves), normalized)
