"""Versioned v2.11.2 sanitized-form state and event identity candidate."""

from __future__ import annotations

from dataclasses import dataclass
import re

from rdkit import Chem

from .ids import stable_hash
from .landscape_semantics import LandscapeContext, LandscapeEventSignature


_STATE_PREFIX = "landscape-state-v2.11.2-candidate"
_EVENT_PREFIX = "landscape-event-v2.11.2-candidate"
_STATE_KEY = re.compile(r"landscape-state-v2\.11\.2-candidate:[0-9a-f]{64}\Z")
_RESONANCE_CEILING = 1000


@dataclass(frozen=True)
class CandidateIdentityV211:
    status: str
    key: str | None
    reason: str | None
    species: tuple[str, ...] | None


def _no_key(status: str, reason: str) -> CandidateIdentityV211:
    return CandidateIdentityV211(status, None, reason, None)


def candidate_state_identity(
    smiles: str, context: LandscapeContext,
) -> CandidateIdentityV211:
    """Canonicalize once and validate every resonance form before keying."""
    if not isinstance(context, LandscapeContext):
        raise TypeError("candidate state requires LandscapeContext")
    if not isinstance(smiles, str) or not smiles:
        return _no_key("CENSORED", "INVALID_SMILES")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    try:
        molecule = Chem.MolFromSmiles(smiles, params)
    except Exception:
        return _no_key("CENSORED", "INVALID_SMILES")
    if molecule is None or molecule.GetNumAtoms() == 0:
        return _no_key("CENSORED", "INVALID_SMILES")
    if any(atom.GetIsotope() or atom.GetNumRadicalElectrons()
           for atom in molecule.GetAtoms()):
        return _no_key("CENSORED", "OUTSIDE_DOMAIN")
    try:
        for atom in molecule.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.SanitizeMol(molecule)
        remove_h = Chem.RemoveHsParameters()
        remove_h.showWarnings = False
        molecule = Chem.RemoveHs(molecule, remove_h, sanitize=True)
        fragments = Chem.GetMolFrags(
            molecule, asMols=True, sanitizeFrags=True)
    except Exception:
        return _no_key("UNKNOWN", "NORMALIZATION_ERROR")
    if not fragments:
        return _no_key("UNKNOWN", "NORMALIZATION_EMPTY")
    species = []
    for fragment in fragments:
        try:
            canonical = Chem.MolToSmiles(
                fragment, canonical=True, isomericSmiles=True)
            reparsed = Chem.MolFromSmiles(canonical)
            if reparsed is None:
                return _no_key("UNKNOWN", "CANONICAL_REPARSE_INVALID")
            if Chem.MolToSmiles(
                    reparsed, canonical=True, isomericSmiles=True) != canonical:
                return _no_key("UNKNOWN", "CANONICAL_REPARSE_MISMATCH")
        except Exception:
            return _no_key("UNKNOWN", "CANONICAL_REPARSE_INVALID")
        try:
            supplier = Chem.ResonanceMolSupplier(
                reparsed, Chem.ALLOW_CHARGE_SEPARATION,
                maxStructs=_RESONANCE_CEILING + 1)
            count = len(supplier)
        except Exception:
            return _no_key("UNKNOWN", "RESONANCE_SUPPLIER_ERROR")
        if count == 0:
            return _no_key("UNKNOWN", "RESONANCE_EMPTY")
        if count > _RESONANCE_CEILING:
            return _no_key("UNKNOWN", "RESONANCE_LIMIT")
        forms = []
        try:
            for form in supplier:
                if not isinstance(form, Chem.Mol):
                    return _no_key("UNKNOWN", "RESONANCE_FORM_INVALID")
                probe = Chem.Mol(form)
                Chem.SanitizeMol(probe)
                value = Chem.MolToSmiles(
                    probe, canonical=True, isomericSmiles=True)
                if not isinstance(value, str) or not value:
                    return _no_key("UNKNOWN", "RESONANCE_FORM_INVALID")
                reparsed_form = Chem.MolFromSmiles(value)
                if (reparsed_form is None or Chem.MolToSmiles(
                        reparsed_form, canonical=True,
                        isomericSmiles=True) != value):
                    return _no_key("UNKNOWN", "RESONANCE_FORM_INVALID")
                forms.append(value)
        except Exception:
            return _no_key("UNKNOWN", "RESONANCE_FORM_INVALID")
        if not forms or len(forms) != count:
            return _no_key("UNKNOWN", "RESONANCE_FORM_INVALID")
        species.append(min(forms))
    normalized = tuple(sorted(species))
    key = stable_hash(
        {"species": normalized, "context": context.key},
        prefix=_STATE_PREFIX, length=64)
    return CandidateIdentityV211("KEY_AVAILABLE", key, None, normalized)


def candidate_event_key(
    v1_signature: LandscapeEventSignature,
    source_key: str, target_key: str,
) -> str:
    """Rehash frozen v1 geometric normalization with candidate state keys."""
    if not isinstance(v1_signature, LandscapeEventSignature):
        raise TypeError("candidate event requires v1 signature geometry")
    if (not isinstance(source_key, str) or _STATE_KEY.fullmatch(source_key) is None
            or not isinstance(target_key, str)
            or _STATE_KEY.fullmatch(target_key) is None):
        raise ValueError("candidate state keys required")
    if v1_signature.move_count not in (1, 2):
        raise ValueError("candidate event requires k <= 2")
    payload = ("chemical_forward", source_key, target_key,
               v1_signature.move_count, v1_signature.normalized)
    return stable_hash(payload, prefix=_EVENT_PREFIX, length=64)
