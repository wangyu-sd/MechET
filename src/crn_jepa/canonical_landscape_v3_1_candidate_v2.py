"""Prospective v2 resonance projector with supplier sanitation checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .action_substrate_v2 import (
    ActionSubstrateCensored, ActionSubstrateOutOfDomain, _parse_mapped,
)
from .ids import stable_hash
from .landscape_semantics import LandscapeContext


_H_PARENTS = frozenset({7, 8, 9, 15, 16, 17, 35, 53})
_CONTEXT_FIELDS = ("domain", "phase", "solvent", "catalyst", "additives",
                   "temperature_k", "pressure_pa")
_MAX_RESONANCE = 1000
_MAX_PROJECTIONS = 16


class CandidateStateCensored(ValueError):
    """A complete candidate projection cannot be certified."""


class CandidateStateOutOfDomain(ValueError):
    """The substrate is outside the closed-shell polar candidate domain."""


def _canonical_context(context: LandscapeContext) -> LandscapeContext:
    if not isinstance(context, LandscapeContext):
        raise ValueError("candidate state requires explicit context")
    return LandscapeContext.from_evidence({
        name: getattr(context, name) for name in _CONTEXT_FIELDS})


def _key(species: tuple[str, ...], context: LandscapeContext) -> str:
    return stable_hash({"species": species, "context": context.key},
                       prefix="landscape-state-v3.1-candidate", length=64)


def _parse_normalized(smiles: str) -> Chem.Mol:
    if not isinstance(smiles, str) or not smiles:
        raise CandidateStateCensored("STATE_PARSE_INVALID")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    try:
        molecule = Chem.MolFromSmiles(smiles, params)
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise CandidateStateCensored("STATE_PARSE_INVALID")
        for atom in molecule.GetAtoms():
            if atom.GetIsotope() or atom.GetNumRadicalElectrons():
                raise CandidateStateOutOfDomain("ELEMENT_ISOTOPE_OR_RADICAL")
            atom.SetAtomMapNum(0)
        Chem.SanitizeMol(molecule)
        remove_h = Chem.RemoveHsParameters()
        remove_h.showWarnings = False
        return Chem.RemoveHs(molecule, remove_h, sanitize=True)
    except (CandidateStateCensored, CandidateStateOutOfDomain):
        raise
    except (RuntimeError, TypeError, ValueError) as error:
        raise CandidateStateCensored("STATE_PARSE_INVALID") from error


def _checked_form(form: Chem.Mol, formula: str, charge: int) -> str:
    if form is None or not isinstance(form, Chem.Mol):
        raise CandidateStateCensored("RESONANCE_FORM_INVALID")
    try:
        checked = Chem.Mol(form)
        checked.UpdatePropertyCache(strict=False)
        supplied_atoms = [
            (atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsotope(),
             atom.GetNumRadicalElectrons(), atom.GetTotalNumHs(),
             atom.GetChiralTag()) for atom in checked.GetAtoms()]
        supplied_bonds = [
            (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(),
             bond.GetBondType(), bond.GetIsAromatic(), bond.GetStereo())
            for bond in checked.GetBonds()]
        Chem.SanitizeMol(checked)
        raw = Chem.MolToSmiles(checked, canonical=True, isomericSmiles=True)
        sanitized_atoms = [
            (atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsotope(),
             atom.GetNumRadicalElectrons(), atom.GetTotalNumHs(),
             atom.GetChiralTag()) for atom in checked.GetAtoms()]
        sanitized_bonds = [
            (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(),
             bond.GetBondType(), bond.GetIsAromatic(), bond.GetStereo())
            for bond in checked.GetBonds()]
        if supplied_atoms != sanitized_atoms or len(supplied_bonds) != len(sanitized_bonds):
            raise CandidateStateCensored("RESONANCE_FORM_INVALID")
        for old, new in zip(supplied_bonds, sanitized_bonds):
            if (old[:2] != new[:2] or old[4] != new[4]
                    or (not (old[3] or new[3]) and old[2] != new[2])):
                raise CandidateStateCensored("RESONANCE_FORM_INVALID")
        params = Chem.SmilesParserParams()
        params.removeHs = False
        reparsed = Chem.MolFromSmiles(raw, params)
        if (reparsed is None or reparsed.GetNumAtoms() == 0
                or rdMolDescriptors.CalcMolFormula(reparsed) != formula
                or Chem.GetFormalCharge(reparsed) != charge
                or any(atom.GetIsotope() or atom.GetNumRadicalElectrons()
                       for atom in reparsed.GetAtoms())):
            raise CandidateStateCensored("RESONANCE_FORM_INVALID")
        return Chem.MolToSmiles(reparsed, canonical=True, isomericSmiles=True)
    except CandidateStateCensored:
        raise
    except (RuntimeError, TypeError, ValueError) as error:
        raise CandidateStateCensored("RESONANCE_FORM_INVALID") from error


def _project_smiles_once(smiles: str) -> tuple[str, ...]:
    molecule = _parse_normalized(smiles)
    species = []
    try:
        fragments = Chem.GetMolFrags(molecule, asMols=True,
                                     sanitizeFrags=True)
        for fragment in fragments:
            formula = rdMolDescriptors.CalcMolFormula(fragment)
            charge = Chem.GetFormalCharge(fragment)
            supplier = Chem.ResonanceMolSupplier(
                fragment, Chem.ALLOW_CHARGE_SEPARATION,
                maxStructs=_MAX_RESONANCE + 1)
            if len(supplier) == 0:
                raise CandidateStateCensored("RESONANCE_EMPTY")
            if len(supplier) > _MAX_RESONANCE:
                raise CandidateStateCensored("RESONANCE_LIMIT")
            checked_forms = [_checked_form(form, formula, charge)
                             for form in supplier]
            if len(checked_forms) != len(supplier):
                raise CandidateStateCensored("RESONANCE_INCOMPLETE")
            species.append(checked_forms[0])
    except CandidateStateCensored:
        raise
    except (RuntimeError, TypeError, ValueError) as error:
        raise CandidateStateCensored("RESONANCE_ENUMERATION_ERROR") from error
    if not species:
        raise CandidateStateCensored("STATE_PARSE_INVALID")
    return tuple(sorted(species))


def _project_species_once(species: tuple[str, ...]) -> tuple[str, ...]:
    return _project_smiles_once(".".join(species))


def _terminal_cycle_min(start: tuple[str, ...]) -> tuple[str, ...]:
    seen: dict[tuple[str, ...], int] = {}
    path: list[tuple[str, ...]] = []
    current = start
    for iteration in range(_MAX_PROJECTIONS):
        if current in seen:
            return min(path[seen[current]:])
        seen[current] = iteration
        path.append(current)
        current = _project_species_once(current)
    if current in seen:
        return min(path[seen[current]:])
    raise CandidateStateCensored("PROJECTION_ITERATION_LIMIT")


def _species(smiles: str) -> tuple[str, ...]:
    result = _terminal_cycle_min(_project_smiles_once(smiles))
    if _terminal_cycle_min(result) != result:
        raise CandidateStateCensored("PROJECTION_NONIDEMPOTENT")
    return result


@dataclass(frozen=True)
class CandidateChemicalState:
    """Candidate chemical state with no occurrence, product, or future fields."""

    species: tuple[str, ...]
    context: LandscapeContext
    key: str

    def __post_init__(self) -> None:
        if (not isinstance(self.species, tuple) or not self.species
                or any(not isinstance(item, str) or not item
                       for item in self.species)
                or self.context != _canonical_context(self.context)
                or self.species != _species(".".join(self.species))
                or self.key != _key(self.species, self.context)):
            raise ValueError("forged or noncanonical candidate state")

    @classmethod
    def from_smiles(cls, smiles: str,
                    context: LandscapeContext) -> "CandidateChemicalState":
        context = _canonical_context(context)
        species = _species(smiles)
        return cls(species, context, _key(species, context))

    def to_payload(self) -> dict:
        context = {name: getattr(self.context, name) for name in _CONTEXT_FIELDS}
        for name in ("solvent", "catalyst", "additives"):
            if context[name] is not None:
                context[name] = list(context[name])
        return {"schema_version": "3.1-candidate", "species": list(self.species),
                "context": context, "key": self.key}

    @classmethod
    def from_payload(cls, payload: Mapping) -> "CandidateChemicalState":
        if (not isinstance(payload, Mapping)
                or set(payload) != {"schema_version", "species", "context", "key"}
                or payload["schema_version"] != "3.1-candidate"
                or not isinstance(payload["species"], list)
                or not isinstance(payload["context"], Mapping)
                or set(payload["context"]) != set(_CONTEXT_FIELDS)
                or not isinstance(payload["key"], str)):
            raise ValueError("invalid candidate state payload")
        species = payload["species"]
        if not species or any(not isinstance(item, str) or not item
                              for item in species):
            raise ValueError("invalid candidate state species")
        context = LandscapeContext.from_evidence(payload["context"])
        value = cls.from_smiles(".".join(species), context)
        if value.species != tuple(species) or value.key != payload["key"]:
            raise ValueError("candidate state payload identity mismatch")
        return value

    def action_substrate(self) -> str:
        """Create one deterministic local map assignment from candidate state."""
        params = Chem.SmilesParserParams()
        params.removeHs = False
        try:
            molecule = Chem.MolFromSmiles(".".join(self.species), params)
            if molecule is None:
                raise CandidateStateCensored("STATE_RECONSTRUCTION_DRIFT")
            formula = rdMolDescriptors.CalcMolFormula(molecule)
            charge = Chem.GetFormalCharge(molecule)
            hetero = [atom.GetIdx() for atom in molecule.GetAtoms()
                      if atom.GetAtomicNum() in _H_PARENTS]
            materialized = (Chem.AddHs(molecule, onlyOnAtoms=hetero)
                            if hetero else Chem.Mol(molecule))
            for index, atom in enumerate(materialized.GetAtoms(), start=1):
                atom.SetAtomMapNum(index)
            result = Chem.MolToSmiles(materialized, canonical=True,
                                      isomericSmiles=True)
            checked = _parse_mapped(result)
            if (rdMolDescriptors.CalcMolFormula(checked) != formula
                    or Chem.GetFormalCharge(checked) != charge
                    or CandidateChemicalState.from_smiles(
                        result, self.context).key != self.key):
                raise CandidateStateCensored("STATE_RECONSTRUCTION_DRIFT")
            return result
        except ActionSubstrateOutOfDomain as error:
            raise CandidateStateOutOfDomain(str(error)) from error
        except ActionSubstrateCensored as error:
            raise CandidateStateCensored(str(error)) from error
        except CandidateStateCensored:
            raise
        except (RuntimeError, TypeError, ValueError) as error:
            raise CandidateStateCensored("ACTION_SUBSTRATE_ERROR") from error
