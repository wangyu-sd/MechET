"""Unpromoted, fail-closed mapped action-substrate confluence candidate.

Only in-memory callers may inspect ``mapped_terminal``. Audit records must
persist the typed summaries without any mapped structure.
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .action_substrate_v2 import (
    ActionSubstrateCensored,
    ActionSubstrateOutOfDomain,
    _EXPLICIT_H_PARENTS,
    _assign_added_h_maps,
    _parse_mapped,
)
from .landscape_identity_probe_v2_6 import probe_candidate_identity_v2_6
from .landscape_semantics import LandscapeContext


_CONTEXT = LandscapeContext(domain="solution_organic")
_UNCONSTRAINED_FLAGS = (Chem.ALLOW_CHARGE_SEPARATION
                        | Chem.UNCONSTRAINED_ANIONS
                        | Chem.UNCONSTRAINED_CATIONS)


def _result(status: str, reason: str | None, *, key: str | None = None,
            terminal: str | None = None, rounds: int = 0,
            counts: tuple[int, ...] = ()) -> dict:
    return {
        "status": status,
        "reason": reason,
        "candidate_key": key,
        "mapped_terminal": terminal,
        "rounds": rounds,
        "form_counts": list(counts),
    }


def _resonance_forms(mol: Chem.Mol, flags: int, max_forms: int):
    return Chem.ResonanceMolSupplier(mol, flags, maxStructs=max_forms + 1)


def _mapped_inventory(mol: Chem.Mol) -> dict[int, int]:
    return {atom.GetAtomMapNum(): atom.GetAtomicNum() for atom in mol.GetAtoms()}


def _key(smiles: str) -> str | None:
    probe = probe_candidate_identity_v2_6(smiles, _CONTEXT)
    return probe.state_key if probe.status == "KEY_AVAILABLE" else None


def _serialized_checked_forms(
    mol: Chem.Mol, flags: int, max_forms: int, expected_key: str,
) -> tuple[list[tuple[str, str]], str | None]:
    """Validate every supplier entry before permitting a selection."""
    inventory = _mapped_inventory(mol)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    charge = Chem.GetFormalCharge(mol)
    try:
        supplier = _resonance_forms(mol, flags, max_forms)
        if len(supplier) > max_forms:
            return [], "RESONANCE_LIMIT"
        forms = tuple(supplier)
    except Exception:
        return [], "RESONANCE_SUPPLIER_ERROR"
    if not forms:
        return [], "RESONANCE_EMPTY"
    checked: list[tuple[str, str]] = []
    for form in forms:
        if not isinstance(form, Chem.Mol):
            return [], "RESONANCE_INVALID_ENTRY"
        try:
            mapped = Chem.MolToSmiles(form, canonical=True, isomericSmiles=True)
            parsed = _parse_mapped(mapped)
            if (_mapped_inventory(parsed) != inventory
                    or rdMolDescriptors.CalcMolFormula(parsed) != formula
                    or Chem.GetFormalCharge(parsed) != charge):
                return [], "RESONANCE_FORM_DRIFT"
            if _key(mapped) != expected_key:
                return [], "CANDIDATE_KEY_DRIFT"
            mapless = Chem.Mol(parsed)
            for atom in mapless.GetAtoms():
                atom.SetAtomMapNum(0)
            mapless_text = Chem.MolToSmiles(
                mapless, canonical=True, isomericSmiles=True)
        except (ActionSubstrateCensored, ActionSubstrateOutOfDomain,
                RuntimeError, ValueError, TypeError):
            return [], "RESONANCE_FORM_INVALID"
        checked.append((mapless_text, mapped))
    return checked, None


def _select_once(smiles: str, *, max_forms: int = 1000) -> dict:
    try:
        molecule = _parse_mapped(smiles)
    except ActionSubstrateOutOfDomain as error:
        return _result("OUT_OF_DOMAIN", str(error))
    except (ActionSubstrateCensored, RuntimeError, TypeError, ValueError) as error:
        return _result("UNKNOWN", str(error))
    source_key = _key(smiles)
    if source_key is None:
        return _result("UNKNOWN", "CANDIDATE_KEY_UNAVAILABLE")
    original_maps = set(_mapped_inventory(molecule))
    hetero_indices = [atom.GetIdx() for atom in molecule.GetAtoms()
                      if atom.GetAtomicNum() in _EXPLICIT_H_PARENTS]
    try:
        expanded = (Chem.AddHs(molecule, onlyOnAtoms=hetero_indices)
                    if hetero_indices else Chem.Mol(molecule))
        _assign_added_h_maps(expanded, original_maps)
        checked, reason = _serialized_checked_forms(
            expanded, _UNCONSTRAINED_FLAGS, max_forms, source_key)
    except Exception:
        return _result("UNKNOWN", "SUBSTRATE_EXPANSION_ERROR", key=source_key)
    if reason is not None:
        return _result("UNKNOWN", reason, key=source_key)
    return _result("AVAILABLE", None, key=source_key,
                   terminal=min(checked)[1], counts=(len(checked),))


def select_fixed_action_substrate(
    smiles: str, *, max_forms: int = 1000, max_rounds: int = 8,
) -> dict:
    """Select a checked mapped fixed point, or return a typed no-terminal result."""
    if not isinstance(max_forms, int) or isinstance(max_forms, bool) or max_forms < 1:
        raise ValueError("max_forms must be positive")
    if not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or max_rounds < 1:
        raise ValueError("max_rounds must be positive")
    try:
        current = Chem.MolToSmiles(_parse_mapped(smiles), canonical=True,
                                   isomericSmiles=True)
    except ActionSubstrateOutOfDomain as error:
        return _result("OUT_OF_DOMAIN", str(error))
    except (ActionSubstrateCensored, RuntimeError, TypeError, ValueError) as error:
        return _result("UNKNOWN", str(error))
    seen = {current}
    counts: list[int] = []
    source_key: str | None = None
    for round_number in range(1, max_rounds + 1):
        selected = _select_once(current, max_forms=max_forms)
        counts.extend(selected["form_counts"])
        if selected["status"] != "AVAILABLE":
            return _result(selected["status"], selected["reason"],
                           key=source_key or selected["candidate_key"],
                           rounds=round_number, counts=tuple(counts))
        if source_key is None:
            source_key = selected["candidate_key"]
        elif selected["candidate_key"] != source_key:
            return _result("UNKNOWN", "CANDIDATE_KEY_DRIFT",
                           key=source_key, rounds=round_number,
                           counts=tuple(counts))
        terminal = selected["mapped_terminal"]
        if terminal == current:
            return _result("AVAILABLE", None, key=source_key,
                           terminal=terminal, rounds=round_number,
                           counts=tuple(counts))
        if terminal in seen:
            return _result("UNKNOWN", "SELECTOR_CYCLE", key=source_key,
                           rounds=round_number, counts=tuple(counts))
        seen.add(terminal)
        current = terminal
    return _result("UNKNOWN", "ROUND_LIMIT", key=source_key,
                   rounds=max_rounds, counts=tuple(counts))


def audit_action_confluence(
    smiles: str, *, max_forms: int = 1000, max_rounds: int = 8,
) -> dict:
    """Check raw occurrence and every ordinary resonance form for one terminal."""
    base = select_fixed_action_substrate(
        smiles, max_forms=max_forms, max_rounds=max_rounds)
    if base["status"] != "AVAILABLE":
        return {**base, "start_count": 0, "starts": []}
    try:
        molecule = _parse_mapped(smiles)
        checked, reason = _serialized_checked_forms(
            molecule, Chem.ALLOW_CHARGE_SEPARATION, max_forms,
            base["candidate_key"])
    except (ActionSubstrateCensored, ActionSubstrateOutOfDomain,
            RuntimeError, ValueError, TypeError):
        checked, reason = [], "ORDINARY_SUPPLIER_ERROR"
    if reason is not None:
        return {**_result("UNKNOWN", reason, key=base["candidate_key"]),
                "start_count": 0, "starts": []}
    starts = [base]
    for _, form in checked:
        starts.append(select_fixed_action_substrate(
            form, max_forms=max_forms, max_rounds=max_rounds))
    summaries = [{"status": value["status"], "reason": value["reason"],
                  "rounds": value["rounds"],
                  "form_counts": value["form_counts"]} for value in starts]
    if (any(value["status"] != "AVAILABLE" for value in starts)
            or len({value["candidate_key"] for value in starts}) != 1
            or len({value["mapped_terminal"] for value in starts}) != 1):
        return {**_result("UNKNOWN", "STARTS_NOT_CONFLUENT",
                          key=base["candidate_key"]),
                "start_count": len(starts), "starts": summaries}
    return {**base, "start_count": len(starts), "starts": summaries}
