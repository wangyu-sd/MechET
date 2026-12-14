"""Complete first-layer discovery of naturally reached mapped occurrences."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import re
from typing import Callable, Sequence

from rdkit import Chem

from .exact_landscape import (
    _ALLOWED_ELEMENTS, _atom_formula_and_maps, _parsed_molecule,
    candidate_count, iter_flow_events, polar_primitive_moves,
)
from .landscape_semantics import LandscapeContext


_REJECTION_CODE = re.compile(r"[A-Z][A-Z0-9_]*\Z")


def summarize_groups(rows: Sequence[Sequence]) -> dict[str, int]:
    """Count unique semantic states and distinct mapped targets per state."""
    by_state: Counter[str] = Counter()
    for key, _, _, _ in rows:
        by_state[key] += 1
    return {
        "distinct_target_states": len(by_state),
        "distinct_mapped_targets": len(rows),
        "alternate_groups": sum(n > 1 for n in by_state.values()),
        "excess_mapped_occurrences": sum(n - 1 for n in by_state.values()),
    }


def _empty(status: str, reason: str, total: int | None) -> dict:
    return {
        "status": status, "reason": reason, "candidate_count": total,
        "attempted_count": None, "executor_accepted_count": None,
        "executor_rejected_count": None, "valid_realization_count": None,
        "executor_rejection_counts": None, "domain_rejection_counts": None,
        "group_rows": None, "summary": None,
    }


def scan_first_layer(
    mapped_terminal: str, *, max_attempts: int,
    execute: Callable[[str, list[dict]], dict],
    candidate_identity: Callable,
) -> dict:
    """Attempt every ordered k<=2 FLOW event or censor the whole root."""
    if type(max_attempts) is not int or max_attempts < 0:
        raise ValueError("max_attempts must be nonnegative")
    if not isinstance(mapped_terminal, str) or not mapped_terminal:
        return _empty("UNKNOWN", "SOURCE_INVALID", None)
    source = _parsed_molecule(mapped_terminal)
    if source is None:
        return _empty("UNKNOWN", "SOURCE_INVALID", None)
    try:
        source_maps, source_formula, source_charge = _atom_formula_and_maps(source)
        if any(z not in _ALLOWED_ELEMENTS for z in source_maps.values()):
            return _empty("UNKNOWN", "SOURCE_OUTSIDE_DOMAIN", None)
        primitives = polar_primitive_moves(mapped_terminal)
    except Exception:
        return _empty("UNKNOWN", "SOURCE_INVALID", None)
    total = candidate_count(len(primitives))
    if total > max_attempts:
        return _empty("UNKNOWN", "EVENT_ATTEMPT_CEILING", total)
    context = LandscapeContext.from_evidence({"domain": "solution_organic"})
    executor_rejections: Counter[str] = Counter()
    domain_rejections: Counter[str] = Counter()
    groups: dict[tuple[str, str], list[int]] = {}
    attempted = accepted = valid = 0
    for index, moves in enumerate(iter_flow_events(primitives)):
        attempted += 1
        try:
            response = execute(mapped_terminal, [move.to_raw() for move in moves])
        except Exception:
            return _empty("UNVERIFIABLE", "EXECUTOR_ERROR", total)
        if not isinstance(response, dict) or type(response.get("ok")) is not bool:
            return _empty("UNKNOWN", "EXECUTOR_OUTPUT_INVALID", total)
        if not response["ok"]:
            code = response.get("code")
            if not isinstance(code, str) or _REJECTION_CODE.fullmatch(code) is None:
                return _empty("UNKNOWN", "EXECUTOR_OUTPUT_INVALID", total)
            executor_rejections[code] += 1
            continue
        accepted += 1
        smiles = response.get("state_smiles")
        if not isinstance(smiles, str) or not smiles:
            return _empty("UNKNOWN", "EXECUTOR_OUTPUT_INVALID", total)
        try:
            target = _parsed_molecule(smiles)
            if target is None:
                return _empty("UNKNOWN", "EXECUTOR_OUTPUT_INVALID", total)
            target_maps, target_formula, target_charge = _atom_formula_and_maps(target)
        except Exception:
            return _empty("UNKNOWN", "ATOM_INVENTORY_CHANGED", total)
        if target_maps.keys() != source_maps.keys():
            return _empty("UNKNOWN", "ATOM_INVENTORY_CHANGED", total)
        if target_maps != source_maps:
            return _empty("UNKNOWN", "ATOM_ELEMENT_CHANGED", total)
        if target_formula != source_formula or target_charge != source_charge:
            return _empty("UNKNOWN", "FORMULA_CHANGED", total)
        if any(atom.GetIsotope() for atom in target.GetAtoms()):
            domain_rejections["ISOTOPE_OUTSIDE_DOMAIN"] += 1
            continue
        if any(atom.GetNumRadicalElectrons() for atom in target.GetAtoms()):
            domain_rejections["RADICAL_OUTSIDE_DOMAIN"] += 1
            continue
        if any(z not in _ALLOWED_ELEMENTS for z in target_maps.values()):
            domain_rejections["ELEMENT_OUTSIDE_DOMAIN"] += 1
            continue
        try:
            identity = candidate_identity(smiles, context)
        except Exception:
            return _empty("UNVERIFIABLE", "IDENTITY_BACKEND_ERROR", total)
        if identity.status != "KEY_AVAILABLE" or not identity.key:
            return _empty("UNKNOWN", identity.reason or "CANDIDATE_IDENTITY_NO_KEY", total)
        try:
            canonical = Chem.MolToSmiles(
                target, canonical=True, isomericSmiles=True)
        except Exception:
            return _empty("UNKNOWN", "MAPPED_TARGET_CANONICAL_ERROR", total)
        mapped_hash = sha256(canonical.encode()).hexdigest()
        group = groups.setdefault((identity.key, mapped_hash), [index, 0])
        group[1] += 1
        valid += 1
    rows = [[key, mapped_hash, first, count]
            for (key, mapped_hash), (first, count) in sorted(groups.items())]
    return {
        "status": "AVAILABLE", "reason": None, "candidate_count": total,
        "attempted_count": attempted, "executor_accepted_count": accepted,
        "executor_rejected_count": sum(executor_rejections.values()),
        "valid_realization_count": valid,
        "executor_rejection_counts": dict(sorted(executor_rejections.items())),
        "domain_rejection_counts": dict(sorted(domain_rejections.items())),
        "group_rows": rows, "summary": summarize_groups(rows),
    }
