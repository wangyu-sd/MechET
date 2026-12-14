"""Unpromoted PR18 v2.6 identity with verified per-center stereo coverage."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolHash, rdinchi

from .ids import stable_hash
from .landscape_semantics import LandscapeContext


_RESONANCE_CEILING = 1000
_STEREO_LAYERS = frozenset("btms")
_WARNING_ONLY = frozenset({"SUPPLIER_INVALID_ENTRY"})
_BOND_TERM = re.compile(r"(\d+)-(\d+)([+-])")
_ATOM_TERM = re.compile(r"(\d+)([+-])")
FragmentToken = tuple[str, tuple[str, ...]]


@dataclass(frozen=True)
class CandidateIdentityProbeV26:
    species: tuple[FragmentToken, ...] | None
    state_key: str | None
    status: str
    reasons: tuple[str, ...]
    fragment_count: int
    valid_form_count: int
    invalid_form_count: int
    reentry_mismatch_count: int
    inchi_return_codes: tuple[tuple[int, int], ...]
    specified_stereo_count: int
    verified_stereo_count: int


@dataclass(frozen=True)
class _FragmentResult:
    token: FragmentToken | None
    status: str
    reasons: tuple[str, ...]
    valid_form_count: int
    invalid_form_count: int
    reentry_mismatch_count: int
    inchi_return_codes: tuple[tuple[int, int], ...]
    specified_stereo_count: int
    verified_stereo_count: int


def _censored(reason: str) -> CandidateIdentityProbeV26:
    return CandidateIdentityProbeV26(
        None, None, "CENSORED", (reason,), 0, 0, 0, 0, (), 0, 0)


def _layers(inchi: str) -> tuple[str, ...]:
    return tuple(part for part in inchi.split("/")[1:]
                 if part and part[0] in _STEREO_LAYERS)


def _input_to_canonical(aux: str, atom_count: int) -> dict[int, int] | None:
    fields = re.findall(r"(?:^|/)N:([^/]+)", aux)
    if len(fields) != 1 or not re.fullmatch(r"\d+(?:,\d+)*", fields[0]):
        return None
    originals = [int(value) for value in fields[0].split(",")]
    if len(originals) != atom_count or set(originals) != set(range(1, atom_count + 1)):
        return None
    return {original - 1: canonical for canonical, original
            in enumerate(originals, start=1)}


def _signed_entries(layers: tuple[str, ...], name: str) -> set | None:
    selected = [layer[1:] for layer in layers if layer.startswith(name)]
    if len(selected) != 1:
        return None
    pattern = _BOND_TERM if name == "b" else _ATOM_TERM
    entries = selected[0].split(",")
    if not entries or any(pattern.fullmatch(value) is None for value in entries):
        return None
    if name == "b":
        return {frozenset((int(match.group(1)), int(match.group(2))))
                for value in entries if (match := pattern.fullmatch(value))}
    return {int(match.group(1)) for value in entries
            if (match := pattern.fullmatch(value))}


def _changed_layers(fragment: Chem.Mol, info, *, unset: bool) -> tuple[str, ...] | None:
    changed = Chem.Mol(fragment)
    if str(info.type) == "Bond_Double":
        bond = changed.GetBondWithIdx(info.centeredOn)
        if unset:
            bond.SetStereo(Chem.BondStereo.STEREONONE)
        elif bond.GetStereo() == Chem.BondStereo.STEREOE:
            bond.SetStereo(Chem.BondStereo.STEREOZ)
        elif bond.GetStereo() == Chem.BondStereo.STEREOZ:
            bond.SetStereo(Chem.BondStereo.STEREOE)
        else:
            return None
    else:
        atom = changed.GetAtomWithIdx(info.centeredOn)
        if unset:
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        elif atom.GetChiralTag() in (
                Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            atom.InvertChirality()
        else:
            return None
    value, code, *_ = rdinchi.MolToInchi(changed)
    if type(code) is not int or code not in (0, 1) or not isinstance(value, str) or not value:
        return None
    return _layers(value)


def _direct_token(
    fragment: Chem.Mol,
) -> tuple[FragmentToken | None, str | None, int | None, int, int]:
    """Return a token only when every specified stereo center is encoded."""
    specified = 0
    verified = 0
    try:
        if fragment.GetStereoGroups():
            return None, "STEREO_UNSUPPORTED", None, 0, 0
        centers = tuple(info for info in Chem.FindPotentialStereo(fragment)
                        if str(info.specified) == "Specified")
        specified = len(centers)
        if any(str(info.type) not in {"Bond_Double", "Atom_Tetrahedral"}
               for info in centers):
            return None, "STEREO_UNSUPPORTED", None, specified, 0
        mesomer = rdMolHash.MolHash(Chem.Mol(fragment), rdMolHash.HashFunction.Mesomer)
        value, code, _, _, aux = rdinchi.MolToInchi(Chem.Mol(fragment))
    except Exception:
        return None, "TOKENIZATION_ERROR", None, specified, 0
    if not isinstance(mesomer, str) or not mesomer:
        return None, "TOKENIZATION_ERROR", None, specified, 0
    if type(code) is not int or code not in (0, 1) or not isinstance(value, str) or not value:
        return None, "INCHI_UNUSABLE", None, specified, 0
    layers = _layers(value)
    if centers:
        mapping = _input_to_canonical(aux, fragment.GetNumAtoms())
        if mapping is None:
            return None, "STEREO_AUX_UNUSABLE", code, specified, 0
        encoded_bonds = _signed_entries(layers, "b")
        encoded_atoms = _signed_entries(layers, "t")
        for info in centers:
            if str(info.type) == "Bond_Double":
                bond = fragment.GetBondWithIdx(info.centeredOn)
                ends = frozenset((mapping[bond.GetBeginAtomIdx()],
                                  mapping[bond.GetEndAtomIdx()]))
                encoded = encoded_bonds is not None and ends in encoded_bonds
            else:
                encoded = (encoded_atoms is not None
                           and mapping[info.centeredOn] in encoded_atoms)
            if not encoded:
                continue
            unset = _changed_layers(fragment, info, unset=True)
            inverted = _changed_layers(fragment, info, unset=False)
            if unset is None or inverted is None or unset == layers or inverted == layers:
                return None, "STEREO_PERTURBATION_INSENSITIVE", code, specified, verified
            verified += 1
        if verified != specified:
            return None, "STEREO_CENTER_UNENCODED", code, specified, verified
    return (mesomer, layers), None, code, specified, verified


def _probe_fragment(fragment: Chem.Mol) -> _FragmentResult:
    direct, reason, code, specified, verified = _direct_token(fragment)
    if direct is None:
        codes = ((code, 1),) if code is not None else ()
        return _FragmentResult(None, "CENSORED", (reason or "TOKENIZATION_ERROR",),
                               0, 0, 0, codes, specified, verified)
    reasons: set[str] = set()
    codes: Counter[int] = Counter({code: 1})
    try:
        supplier = Chem.ResonanceMolSupplier(
            fragment, Chem.ALLOW_CHARGE_SEPARATION,
            maxStructs=_RESONANCE_CEILING + 1)
        if len(supplier) > _RESONANCE_CEILING:
            return _FragmentResult(direct, "UNCERTAIN", ("RESONANCE_LIMIT",),
                                   0, 0, 0, tuple(sorted(codes.items())),
                                   specified, verified)
        forms = tuple(supplier)
    except Exception:
        return _FragmentResult(direct, "UNCERTAIN", ("RESONANCE_SUPPLIER_ERROR",),
                               0, 0, 0, tuple(sorted(codes.items())),
                               specified, verified)
    if not forms:
        return _FragmentResult(direct, "UNCERTAIN", ("RESONANCE_EMPTY",),
                               0, 0, 0, tuple(sorted(codes.items())),
                               specified, verified)
    valid = invalid = mismatches = 0
    fatal = False
    for form in forms:
        if not isinstance(form, Chem.Mol):
            invalid += 1
            reasons.add("SUPPLIER_INVALID_ENTRY")
            continue
        valid += 1
        token, form_reason, form_code, _, _ = _direct_token(form)
        if form_code is not None:
            codes[form_code] += 1
        if token is None:
            reasons.add(form_reason or "TOKENIZATION_ERROR")
            fatal = True
            continue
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
                           invalid, mismatches, tuple(sorted(codes.items())),
                           specified, verified)


def probe_candidate_identity_v2_6(
    mapped_smiles: str, context: LandscapeContext,
) -> CandidateIdentityProbeV26:
    """Return the v2.6 candidate key, admissibility status and audit counts."""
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
            fragments = Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True)
            results = tuple(_probe_fragment(fragment) for fragment in fragments)
    except Exception:
        return _censored("INVALID_SMILES")
    if not results:
        return _censored("INVALID_SMILES")
    reasons = tuple(sorted({reason for result in results for reason in result.reasons}))
    codes: Counter[int] = Counter()
    for result in results:
        codes.update(dict(result.inchi_return_codes))
    common = {
        "reasons": reasons,
        "fragment_count": len(results),
        "valid_form_count": sum(result.valid_form_count for result in results),
        "invalid_form_count": sum(result.invalid_form_count for result in results),
        "reentry_mismatch_count": sum(result.reentry_mismatch_count for result in results),
        "inchi_return_codes": tuple(sorted(codes.items())),
        "specified_stereo_count": sum(result.specified_stereo_count for result in results),
        "verified_stereo_count": sum(result.verified_stereo_count for result in results),
    }
    if any(result.token is None for result in results):
        return CandidateIdentityProbeV26(None, None, "CENSORED", **common)
    species = tuple(sorted(result.token for result in results if result.token is not None))
    key = stable_hash({"species": species, "context": context.key},
                      prefix="landscape-state-v2.6-candidate", length=64)
    status = ("UNCERTAIN" if any(result.status == "UNCERTAIN" for result in results)
              else "KEY_AVAILABLE")
    return CandidateIdentityProbeV26(species, key, status, **common)
