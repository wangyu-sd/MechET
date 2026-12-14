"""Unpromoted PR18 v2.5 operational identity candidate.

This module computes a candidate key; it does not alter frozen v1 identity
or certify the M3 occurrence-invariance gate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolHash, rdinchi

from .ids import stable_hash
from .landscape_semantics import LandscapeContext


_RESONANCE_CEILING = 1000
_STEREO_LAYERS = frozenset("btms")
_WARNING_ONLY = frozenset({"SUPPLIER_INVALID_ENTRY"})
FragmentToken = tuple[str, tuple[str, ...]]


@dataclass(frozen=True)
class CandidateIdentityProbeV25:
    species: tuple[FragmentToken, ...] | None
    state_key: str | None
    status: str
    reasons: tuple[str, ...]
    fragment_count: int
    valid_form_count: int
    invalid_form_count: int
    reentry_mismatch_count: int
    inchi_return_codes: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _FragmentResult:
    token: FragmentToken | None
    status: str
    reasons: tuple[str, ...]
    valid_form_count: int
    invalid_form_count: int
    reentry_mismatch_count: int
    inchi_return_codes: tuple[tuple[int, int], ...]


def _censored(reason: str) -> CandidateIdentityProbeV25:
    return CandidateIdentityProbeV25(None, None, "CENSORED", (reason,), 0, 0, 0, 0, ())


def _direct_token(fragment: Chem.Mol) -> tuple[FragmentToken | None, str | None, int | None]:
    try:
        if fragment.GetStereoGroups():
            return None, "STEREO_UNSUPPORTED", None
        required: set[str] = set()
        for info in Chem.FindPotentialStereo(fragment):
            if str(info.specified) != "Specified":
                continue
            if str(info.type) == "Bond_Double":
                required.add("b")
            elif str(info.type) == "Atom_Tetrahedral":
                required.add("t")
            else:
                return None, "STEREO_UNSUPPORTED", None
        mesomer = rdMolHash.MolHash(
            Chem.Mol(fragment), rdMolHash.HashFunction.Mesomer)
        value, code, *_ = rdinchi.MolToInchi(Chem.Mol(fragment))
    except Exception:
        return None, "TOKENIZATION_ERROR", None
    if not isinstance(mesomer, str) or not mesomer:
        return None, "TOKENIZATION_ERROR", None
    if type(code) is not int or code not in (0, 1) or not isinstance(value, str) or not value:
        return None, "INCHI_UNUSABLE", None
    layers = tuple(part for part in value.split("/")[1:]
                   if part and part[0] in _STEREO_LAYERS)
    present = {part[0] for part in layers}
    reason = "STEREO_LAYER_MISSING" if not required <= present else None
    return (mesomer, layers), reason, code


def _probe_fragment(fragment: Chem.Mol, *, reenter_forms: bool) -> _FragmentResult:
    direct, direct_reason, direct_code = _direct_token(fragment)
    if direct is None:
        return _FragmentResult(None, "CENSORED", (direct_reason or "TOKENIZATION_ERROR",),
                               0, 0, 0, ())
    reasons: set[str] = set()
    if direct_reason:
        reasons.add(direct_reason)
    codes: Counter[int] = Counter({direct_code: 1})
    try:
        supplier = Chem.ResonanceMolSupplier(
            fragment, Chem.ALLOW_CHARGE_SEPARATION,
            maxStructs=_RESONANCE_CEILING + 1)
        count = len(supplier)
        if count > _RESONANCE_CEILING:
            return _FragmentResult(direct, "UNCERTAIN", ("RESONANCE_LIMIT",),
                                   0, 0, 0, tuple(sorted(codes.items())))
        forms = tuple(supplier)
    except Exception:
        return _FragmentResult(direct, "UNCERTAIN", ("RESONANCE_SUPPLIER_ERROR",),
                               0, 0, 0, tuple(sorted(codes.items())))
    if not forms:
        return _FragmentResult(direct, "UNCERTAIN", ("RESONANCE_EMPTY",),
                               0, 0, 0, tuple(sorted(codes.items())))

    valid = 0
    invalid = 0
    mismatches = 0
    fatal = False
    for form in forms:
        if not isinstance(form, Chem.Mol):
            invalid += 1
            reasons.add("SUPPLIER_INVALID_ENTRY")
            continue
        valid += 1
        # Every valid supplier form is checked even when recursive
        # supplier traversal is disabled.
        token, reason, code = _direct_token(form)
        if code is not None:
            codes[code] += 1
        if token is None:
            reasons.add(reason or "TOKENIZATION_ERROR")
            fatal = True
            continue
        if reason:
            reasons.add(reason)
        if token != direct:
            mismatches += 1
            reasons.add("INVARIANCE_FAILURE")
    if not valid:
        reasons.add("RESONANCE_NO_VALID_FORM")
    if fatal:
        status = "CENSORED"
        direct = None
    elif reasons - _WARNING_ONLY:
        status = "UNCERTAIN"
    else:
        status = "KEY_AVAILABLE"
    return _FragmentResult(direct, status, tuple(sorted(reasons)), valid,
                           invalid, mismatches, tuple(sorted(codes.items())))


def probe_candidate_identity_v2_5(
    mapped_smiles: str, context: LandscapeContext, *, reenter_forms: bool = True,
) -> CandidateIdentityProbeV25:
    """Return a versioned key, operational status and typed evidence counts."""
    if not isinstance(context, LandscapeContext):
        raise TypeError("candidate identity requires LandscapeContext")
    if not isinstance(mapped_smiles, str) or not mapped_smiles:
        return _censored("INVALID_SMILES")
    try:
        with rdBase.BlockLogs():
            params = Chem.SmilesParserParams()
            params.removeHs = False
            molecule = Chem.MolFromSmiles(mapped_smiles, params)
            if molecule is None or not molecule.GetNumAtoms():
                return _censored("INVALID_SMILES")
            for atom in molecule.GetAtoms():
                if atom.GetIsotope() or atom.GetNumRadicalElectrons():
                    return _censored("ISOTOPE_OR_RADICAL")
                atom.SetAtomMapNum(0)
            Chem.SanitizeMol(molecule)
            remove_h = Chem.RemoveHsParameters()
            remove_h.showWarnings = False
            molecule = Chem.RemoveHs(molecule, remove_h, sanitize=True)
            fragments = Chem.GetMolFrags(
                molecule, asMols=True, sanitizeFrags=True)
            results = tuple(_probe_fragment(fragment, reenter_forms=reenter_forms)
                            for fragment in fragments)
    except Exception:
        return _censored("INVALID_SMILES")
    if not results:
        return _censored("INVALID_SMILES")

    reasons = tuple(sorted({reason for result in results for reason in result.reasons}))
    valid_count = sum(result.valid_form_count for result in results)
    invalid_count = sum(result.invalid_form_count for result in results)
    mismatch_count = sum(result.reentry_mismatch_count for result in results)
    codes: Counter[int] = Counter()
    for result in results:
        codes.update(dict(result.inchi_return_codes))
    if any(result.token is None for result in results):
        return CandidateIdentityProbeV25(
            None, None, "CENSORED", reasons, len(results), valid_count,
            invalid_count, mismatch_count, tuple(sorted(codes.items())))
    species = tuple(sorted(result.token for result in results if result.token is not None))
    key = stable_hash({"species": species, "context": context.key},
                      prefix="landscape-state-v2.5-candidate", length=64)
    status = "UNCERTAIN" if any(result.status == "UNCERTAIN" for result in results) else "KEY_AVAILABLE"
    return CandidateIdentityProbeV25(species, key, status, reasons, len(results),
                                     valid_count, invalid_count, mismatch_count,
                                     tuple(sorted(codes.items())))
