"""Map-free PR18 v3 state projected before any candidate-event generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .action_substrate_v2 import (
    ActionSubstrateCensored, ActionSubstrateOutOfDomain, _parse_mapped,
)
from .ids import stable_hash
from .landscape_semantics import (
    LandscapeContext, LandscapeMappedOccurrence, LandscapeStateIdentity,
    ResonanceEnumerationCensored,
)


_H_PARENTS = frozenset({7, 8, 9, 15, 16, 17, 35, 53})
_CONTEXT_FIELDS = ("domain", "phase", "solvent", "catalyst", "additives",
                   "temperature_k", "pressure_pa")


class CanonicalStateCensored(ValueError):
    """Canonical v3 reconstruction could not be certified complete."""


class CanonicalStateOutOfDomain(ValueError):
    """The chemistry is outside the frozen v3 closed-shell polar domain."""


def _identity(smiles: str, context: LandscapeContext) -> LandscapeStateIdentity:
    try:
        return LandscapeStateIdentity.from_smiles(smiles, context)
    except ResonanceEnumerationCensored as error:
        raise CanonicalStateCensored("RESONANCE_LIMIT") from error
    except ValueError as error:
        if "isotope or radical" in str(error):
            raise CanonicalStateOutOfDomain(
                "ELEMENT_ISOTOPE_OR_RADICAL") from error
        raise CanonicalStateCensored("STATE_PARSE_INVALID") from error


def _key(species: tuple[str, ...], context: LandscapeContext) -> str:
    return stable_hash({"species": species, "context": context.key},
                       prefix="landscape-state-v3", length=64)


def _canonical_context(context: LandscapeContext) -> LandscapeContext:
    if not isinstance(context, LandscapeContext):
        raise ValueError("v3 state requires explicit context")
    return LandscapeContext.from_evidence({
        name: getattr(context, name) for name in _CONTEXT_FIELDS})


@dataclass(frozen=True)
class CanonicalChemicalState:
    """The declared chemistry and context, with no occurrence data."""

    species: tuple[str, ...]
    context: LandscapeContext
    key: str

    def __post_init__(self) -> None:
        if (not isinstance(self.context, LandscapeContext)
                or not isinstance(self.species, tuple)
                or not self.species
                or any(not isinstance(item, str) or not item
                       for item in self.species)):
            raise ValueError("invalid canonical v3 state")
        if self.context != _canonical_context(self.context):
            raise ValueError("noncanonical v3 context")
        reconstructed = _identity(".".join(self.species), self.context)
        if reconstructed.species != self.species or self.key != _key(
                self.species, self.context):
            raise ValueError("forged or noncanonical v3 state")

    @classmethod
    def from_smiles(cls, smiles: str,
                    context: LandscapeContext) -> "CanonicalChemicalState":
        context = _canonical_context(context)
        identity = _identity(smiles, context)
        return cls(identity.species, context, _key(identity.species, context))

    @classmethod
    def from_occurrence(
        cls, source: LandscapeMappedOccurrence,
    ) -> "CanonicalChemicalState":
        if not isinstance(source, LandscapeMappedOccurrence):
            raise TypeError("v3 projection requires a mapped occurrence")
        actual = _identity(source.mapped_smiles, source.state.context)
        if actual != source.state:
            raise ValueError("occurrence state does not match its chemistry")
        return cls.from_smiles(source.mapped_smiles, source.state.context)

    def to_payload(self) -> dict:
        context = {name: getattr(self.context, name) for name in _CONTEXT_FIELDS}
        for name in ("solvent", "catalyst", "additives"):
            if context[name] is not None:
                context[name] = list(context[name])
        return {"schema_version": 3, "species": list(self.species),
                "context": context, "key": self.key}

    @classmethod
    def from_payload(cls, payload: Mapping) -> "CanonicalChemicalState":
        if (not isinstance(payload, Mapping)
                or set(payload) != {"schema_version", "species", "context", "key"}
                or type(payload["schema_version"]) is not int
                or payload["schema_version"] != 3
                or not isinstance(payload["species"], list)
                or not isinstance(payload["context"], Mapping)
                or set(payload["context"]) != set(_CONTEXT_FIELDS)
                or not isinstance(payload["key"], str)):
            raise ValueError("invalid v3 state payload")
        species = payload["species"]
        if not species or any(not isinstance(item, str) or not item
                              for item in species):
            raise ValueError("invalid v3 state species")
        context = LandscapeContext.from_evidence(payload["context"])
        value = cls.from_smiles(".".join(species), context)
        if value.species != tuple(species) or value.key != payload["key"]:
            raise ValueError("v3 state payload identity mismatch")
        return value

    def action_substrate(self) -> str:
        """Construct one deterministic internal map assignment from this state."""
        smiles = ".".join(self.species)
        params = Chem.SmilesParserParams()
        params.removeHs = False
        try:
            molecule = Chem.MolFromSmiles(smiles, params)
            if molecule is None:
                raise ValueError("canonical species did not parse")
            formula = rdMolDescriptors.CalcMolFormula(molecule)
            charge = Chem.GetFormalCharge(molecule)
            hetero = [atom.GetIdx() for atom in molecule.GetAtoms()
                      if atom.GetAtomicNum() in _H_PARENTS]
            materialized = (Chem.AddHs(molecule, onlyOnAtoms=hetero)
                            if hetero else Chem.Mol(molecule))
            for index, atom in enumerate(materialized.GetAtoms(), start=1):
                atom.SetAtomMapNum(index)
            result = Chem.MolToSmiles(
                materialized, canonical=True, isomericSmiles=True)
            checked = _parse_mapped(result)
            if (rdMolDescriptors.CalcMolFormula(checked) != formula
                    or Chem.GetFormalCharge(checked) != charge
                    or CanonicalChemicalState.from_smiles(
                        result, self.context).key != self.key):
                raise CanonicalStateCensored("STATE_RECONSTRUCTION_DRIFT")
            return result
        except ActionSubstrateOutOfDomain as error:
            raise CanonicalStateOutOfDomain(str(error)) from error
        except ActionSubstrateCensored as error:
            raise CanonicalStateCensored(str(error)) from error
        except CanonicalStateCensored:
            raise
        except (RuntimeError, TypeError, ValueError) as error:
            raise CanonicalStateCensored("ACTION_SUBSTRATE_ERROR") from error
