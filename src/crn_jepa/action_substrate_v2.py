"""Deterministic mapped action substrate for the candidate PR18 v2 grammar.

The v1 chemical state identity is retained. This module changes only the
private representation on which the polar FLOW inventory is generated.
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .landscape_semantics import LandscapeMappedOccurrence


_ALLOWED_ELEMENTS = frozenset({1, 6, 7, 8, 9, 15, 16, 17, 35, 53})
_EXPLICIT_H_PARENTS = frozenset({7, 8, 9, 15, 16, 17, 35, 53})
_RESONANCE_CEILING = 1000


class ActionSubstrateOutOfDomain(ValueError):
    """The occurrence is outside the candidate v2 polar chemistry domain."""


class ActionSubstrateCensored(ValueError):
    """A complete canonical action substrate cannot be certified."""


def _parse_mapped(smiles: str) -> Chem.Mol:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(smiles, params)
    if molecule is None:
        raise ActionSubstrateCensored("INVALID_MAPPED_STATE")
    maps = [atom.GetAtomMapNum() for atom in molecule.GetAtoms()]
    if any(number <= 0 for number in maps) or len(set(maps)) != len(maps):
        raise ActionSubstrateCensored("ATOM_MAP_INVALID")
    for atom in molecule.GetAtoms():
        if (atom.GetAtomicNum() not in _ALLOWED_ELEMENTS
                or atom.GetIsotope() or atom.GetNumRadicalElectrons()):
            raise ActionSubstrateOutOfDomain("ELEMENT_ISOTOPE_OR_RADICAL")
        if atom.GetAtomicNum() == 1:
            if atom.GetDegree() != 1:
                raise ActionSubstrateOutOfDomain("UNSUPPORTED_H_STATE")
            if (atom.GetFormalCharge() != 0
                    or atom.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE):
                raise ActionSubstrateOutOfDomain("UNSUPPORTED_H_BOND_OR_CHARGE")
            parent = atom.GetNeighbors()[0].GetAtomicNum()
            if parent == 6:
                raise ActionSubstrateOutOfDomain("C_H_OUT_OF_DOMAIN")
            if parent not in _EXPLICIT_H_PARENTS:
                raise ActionSubstrateOutOfDomain("UNSUPPORTED_H_PARENT")
    return molecule


def _mapless(molecule: Chem.Mol) -> Chem.Mol:
    copy = Chem.Mol(molecule)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    return copy


def _resonance_key(form: Chem.Mol) -> str:
    return Chem.MolToSmiles(
        _mapless(form), canonical=True, isomericSmiles=True)


def _assign_added_h_maps(molecule: Chem.Mol, existing_maps: set[int]) -> None:
    canonical = _mapless(molecule)
    ranks = tuple(Chem.CanonicalRankAtoms(
        canonical, breakTies=False, includeChirality=True))
    added = [atom for atom in molecule.GetAtoms()
             if atom.GetAtomicNum() == 1 and atom.GetAtomMapNum() == 0]
    added.sort(key=lambda atom: (
        ranks[atom.GetNeighbors()[0].GetIdx()],
        atom.GetNeighbors()[0].GetAtomicNum(),
        atom.GetNeighbors()[0].GetIdx(), atom.GetIdx()))
    next_map = max(existing_maps, default=0) + 1
    for atom in added:
        atom.SetAtomMapNum(next_map)
        next_map += 1


def _select_resonance_form(molecule: Chem.Mol) -> Chem.Mol:
    supplier = Chem.ResonanceMolSupplier(
        molecule, Chem.ALLOW_CHARGE_SEPARATION,
        maxStructs=_RESONANCE_CEILING + 1)
    if len(supplier) > _RESONANCE_CEILING:
        raise ActionSubstrateCensored("RESONANCE_LIMIT")
    forms = tuple(supplier)
    if not forms:
        raise ActionSubstrateCensored("RESONANCE_EMPTY")
    minimum = min(_resonance_key(form) for form in forms)
    tied = [form for form in forms if _resonance_key(form) == minimum]
    # Canonical isomeric map-free SMILES is the graph invariant here. Check
    # it again rather than trusting a private map label to resolve a tie.
    actual = {Chem.MolToSmiles(
        _mapless(form), canonical=True, isomericSmiles=True)
        for form in tied}
    if len(actual) != 1:
        raise ActionSubstrateCensored("RESONANCE_TIE")
    return min(tied, key=lambda form: Chem.MolToSmiles(
        form, canonical=True, isomericSmiles=True))


def normalize_action_occurrence(
    source: LandscapeMappedOccurrence,
) -> LandscapeMappedOccurrence:
    """Normalize one v1 semantic occurrence for the v2 FLOW inventory."""
    if not isinstance(source, LandscapeMappedOccurrence):
        raise TypeError("source must be a mapped landscape occurrence")
    molecule = _parse_mapped(source.mapped_smiles)
    original_formula = rdMolDescriptors.CalcMolFormula(molecule)
    original_charge = Chem.GetFormalCharge(molecule)
    existing_maps = {atom.GetAtomMapNum() for atom in molecule.GetAtoms()}
    hetero_indices = [atom.GetIdx() for atom in molecule.GetAtoms()
                      if atom.GetAtomicNum() in _EXPLICIT_H_PARENTS]
    substrate = (Chem.AddHs(molecule, onlyOnAtoms=hetero_indices)
                 if hetero_indices else Chem.Mol(molecule))
    _assign_added_h_maps(substrate, existing_maps)
    selected = _select_resonance_form(substrate)
    normalized_smiles = Chem.MolToSmiles(
        selected, canonical=True, isomericSmiles=True)
    normalized = _parse_mapped(normalized_smiles)
    normalized_maps = {atom.GetAtomMapNum() for atom in normalized.GetAtoms()}
    if (not existing_maps <= normalized_maps
            or rdMolDescriptors.CalcMolFormula(normalized) != original_formula
            or Chem.GetFormalCharge(normalized) != original_charge):
        raise ActionSubstrateCensored("FORMULA_MAP_OR_CHARGE_DRIFT")
    try:
        occurrence = LandscapeMappedOccurrence.from_smiles(
            source.occurrence_id, normalized_smiles, source.state.context,
            provenance=source.provenance)
    except (TypeError, RuntimeError, ValueError) as error:
        raise ActionSubstrateCensored("RESONANCE_FORM_INVALID") from error
    if occurrence.state.key != source.state.key:
        raise ActionSubstrateCensored("SEMANTIC_STATE_DRIFT")
    return occurrence
