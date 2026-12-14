"""Unpromoted PR18 v2.4 candidate identity; no enumerator uses this key."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from rdkit import Chem
from rdkit.Chem import rdinchi

from .ids import stable_hash
from .landscape_semantics import LandscapeContext


_RESONANCE_CEILING = 1000


@dataclass(frozen=True)
class FragmentProbe:
    token: str | None
    status: str
    reasons: tuple[str, ...]
    valid_form_count: int
    invalid_form_count: int
    inchi_return_codes: tuple[tuple[int, int], ...]
    reentry_mismatch_count: int


@dataclass(frozen=True)
class CandidateIdentityProbe:
    species: tuple[str, ...] | None
    state_key: str | None
    status: str
    reasons: tuple[str, ...]
    fragment_count: int
    valid_form_count: int
    invalid_form_count: int
    inchi_return_codes: tuple[tuple[int, int], ...]
    reentry_mismatch_count: int


def _forms_and_tokens(fragment: Chem.Mol) -> tuple[
    tuple[Chem.Mol, ...], str | None, tuple[str, ...], int,
    tuple[tuple[int, int], ...],
]:
    """Materialize one supplier without claiming that valid entries are complete."""
    try:
        supplier = Chem.ResonanceMolSupplier(
            fragment, Chem.ALLOW_CHARGE_SEPARATION,
            maxStructs=_RESONANCE_CEILING + 1)
        count = len(supplier)
        if count > _RESONANCE_CEILING:
            return (), None, ("RESONANCE_LIMIT",), 0, ()
        forms = tuple(supplier)
    except Exception:
        return (), None, ("RESONANCE_SUPPLIER_ERROR",), 0, ()
    if not forms:
        return (), None, ("RESONANCE_EMPTY",), 0, ()

    valid: list[Chem.Mol] = []
    invalid = 0
    for form in forms:
        if isinstance(form, Chem.Mol):
            valid.append(form)
        else:
            invalid += 1
    reasons: set[str] = set()
    if invalid:
        reasons.add("RESONANCE_FORM_INVALID")
    tokens: list[str] = []
    codes: Counter[int] = Counter()
    for form in valid:
        try:
            value, code, *_ = rdinchi.MolToInchi(form, options="/FixedH")
        except Exception:
            reasons.add("INCHI_UNUSABLE")
            continue
        if type(code) is not int:
            reasons.add("INCHI_UNUSABLE")
            continue
        codes[code] += 1
        if not isinstance(value, str) or not value or code not in (0, 1):
            reasons.add("INCHI_UNUSABLE")
        else:
            tokens.append(value)
    if not tokens:
        reasons.add("INCHI_UNUSABLE")
    return (tuple(valid), min(tokens) if tokens else None,
            tuple(sorted(reasons)), invalid, tuple(sorted(codes.items())))


def probe_fragment(fragment: Chem.Mol, *, reenter_forms: bool) -> FragmentProbe:
    """Compute one candidate token and check every valid first-level form."""
    forms, token, initial_reasons, invalid, codes = _forms_and_tokens(fragment)
    reasons = set(initial_reasons)
    mismatches = 0
    if reenter_forms and token is not None:
        for form in forms:
            _, again, new_reasons, _, _ = _forms_and_tokens(form)
            reasons.update(new_reasons)
            if again != token:
                mismatches += 1
        if mismatches:
            reasons.add("REENTRY_MISMATCH")
    status = ("CENSORED" if token is None else
              "UNCERTAIN" if reasons else "CERTIFIED_LOCAL")
    return FragmentProbe(
        token, status, tuple(sorted(reasons)), len(forms), invalid,
        codes, mismatches)


def _censored(reason: str) -> CandidateIdentityProbe:
    return CandidateIdentityProbe(
        None, None, "CENSORED", (reason,), 0, 0, 0, (), 0)


def probe_candidate_identity(
    mapped_smiles: str, context: LandscapeContext, *,
    reenter_forms: bool = True,
) -> CandidateIdentityProbe:
    """Return a versioned candidate key with local-certification status."""
    if not isinstance(context, LandscapeContext):
        raise TypeError("candidate identity requires LandscapeContext")
    if not isinstance(mapped_smiles, str) or not mapped_smiles:
        return _censored("INVALID_SMILES")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(mapped_smiles, params)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return _censored("INVALID_SMILES")
    for atom in molecule.GetAtoms():
        if atom.GetIsotope() or atom.GetNumRadicalElectrons():
            return _censored("ISOTOPE_OR_RADICAL")
        atom.SetAtomMapNum(0)
    try:
        Chem.SanitizeMol(molecule)
        remove_h = Chem.RemoveHsParameters()
        remove_h.showWarnings = False
        molecule = Chem.RemoveHs(molecule, remove_h, sanitize=True)
        fragments = Chem.GetMolFrags(
            molecule, asMols=True, sanitizeFrags=True)
    except Exception:
        return _censored("INVALID_SMILES")

    results = tuple(probe_fragment(fragment, reenter_forms=reenter_forms)
                    for fragment in fragments)
    reasons = tuple(sorted({reason for result in results
                            for reason in result.reasons}))
    counts: Counter[int] = Counter()
    for result in results:
        counts.update(dict(result.inchi_return_codes))
    valid_count = sum(result.valid_form_count for result in results)
    invalid_count = sum(result.invalid_form_count for result in results)
    mismatch_count = sum(result.reentry_mismatch_count for result in results)
    if any(result.token is None for result in results):
        return CandidateIdentityProbe(
            None, None, "CENSORED", reasons, len(results), valid_count,
            invalid_count, tuple(sorted(counts.items())), mismatch_count)
    species = tuple(sorted(result.token for result in results
                           if result.token is not None))
    key = stable_hash(
        {"species": species, "context": context.key},
        prefix="landscape-state-v2.4-candidate", length=64)
    return CandidateIdentityProbe(
        species, key, "UNCERTAIN" if reasons else "CERTIFIED_LOCAL",
        reasons, len(results), valid_count, invalid_count,
        tuple(sorted(counts.items())), mismatch_count)
