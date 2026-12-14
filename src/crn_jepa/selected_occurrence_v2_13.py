"""Prospective cost-ranked natural target sampling and exact-index replay."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from itertools import islice
import re
from typing import Callable

from rdkit import Chem

from .exact_landscape import (
    _ALLOWED_ELEMENTS, _atom_formula_and_maps, _parsed_molecule,
    candidate_count, iter_flow_events, polar_primitive_moves,
)
from .landscape_semantics import LandscapeContext


_SHA = re.compile(r"[0-9a-f]{64}\Z")


def select_pairs(
    group_rows: list[list], *, candidate_count: int, limit: int = 8,
) -> list[dict]:
    """Choose the two earliest distinct mapped targets per cheapest group."""
    if (type(candidate_count) is not int or candidate_count < 1
            or type(limit) is not int or limit < 1
            or not isinstance(group_rows, list)):
        raise ValueError("invalid sample bounds")
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for row in group_rows:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("malformed group row")
        key, mapped_hash, first, multiplicity = row
        if (not isinstance(key, str) or not key
                or not isinstance(mapped_hash, str)
                or _SHA.fullmatch(mapped_hash) is None
                or type(first) is not int or not 0 <= first < candidate_count
                or type(multiplicity) is not int or multiplicity < 1
                or (key, mapped_hash) in seen):
            raise ValueError("malformed group row")
        seen.add((key, mapped_hash))
        grouped[key].append({
            "mapped_target_sha256": mapped_hash,
            "candidate_index": first,
            "multiplicity": multiplicity,
        })
    ranked = []
    for key, occurrences in grouped.items():
        if len(occurrences) < 2:
            continue
        chosen = sorted(occurrences, key=lambda item: (
            item["candidate_index"], item["mapped_target_sha256"]))[:2]
        ranked.append((chosen[-1]["candidate_index"], key, chosen))
    ranked.sort(key=lambda item: (item[0], item[1]))
    if len(ranked) < limit:
        raise ValueError("insufficient alternate groups")
    return [{"rank": rank, "target_state_key": key,
             "occurrences": chosen}
            for rank, (_, key, chosen) in enumerate(ranked[:limit])]


def _failed(reason: str) -> dict:
    return {"status": "UNVERIFIABLE", "reason": reason}


def replay_target(
    mapped_terminal: str, candidate_index: int, expected_state_key: str,
    expected_mapped_sha256: str, execute: Callable, candidate_identity: Callable,
) -> dict:
    """Reexecute one frozen event and keep its mapped target only in memory."""
    if (not isinstance(mapped_terminal, str) or not mapped_terminal
            or type(candidate_index) is not int or candidate_index < 0
            or not isinstance(expected_state_key, str) or not expected_state_key
            or not isinstance(expected_mapped_sha256, str)
            or _SHA.fullmatch(expected_mapped_sha256) is None):
        return _failed("REPLAY_INPUT_INVALID")
    source = _parsed_molecule(mapped_terminal)
    if source is None:
        return _failed("SOURCE_INVALID")
    try:
        source_maps, source_formula, source_charge = _atom_formula_and_maps(source)
        primitives = polar_primitive_moves(mapped_terminal)
        if candidate_index >= candidate_count(len(primitives)):
            return _failed("INDEX_OUT_OF_RANGE")
        moves = next(islice(iter_flow_events(primitives),
                            candidate_index, candidate_index + 1))
    except (StopIteration, ValueError, TypeError):
        return _failed("INDEX_NOT_REPLAYABLE")
    try:
        response = execute(mapped_terminal, [move.to_raw() for move in moves])
    except Exception:
        return _failed("EXECUTOR_ERROR")
    if not isinstance(response, dict) or response.get("ok") is not True:
        return _failed("EXECUTOR_REPLAY_MISMATCH")
    smiles = response.get("state_smiles")
    if not isinstance(smiles, str) or not smiles:
        return _failed("EXECUTOR_OUTPUT_INVALID")
    try:
        target = _parsed_molecule(smiles)
        if target is None:
            return _failed("EXECUTOR_OUTPUT_INVALID")
        target_maps, target_formula, target_charge = _atom_formula_and_maps(target)
    except Exception:
        return _failed("TARGET_PARSE_INVALID")
    if (target_maps != source_maps or target_formula != source_formula
            or target_charge != source_charge):
        return _failed("TARGET_INVENTORY_DRIFT")
    if (any(atom.GetIsotope() or atom.GetNumRadicalElectrons()
            for atom in target.GetAtoms())
            or any(z not in _ALLOWED_ELEMENTS for z in target_maps.values())):
        return _failed("TARGET_DOMAIN_DRIFT")
    try:
        identity = candidate_identity(
            smiles, LandscapeContext.from_evidence({"domain": "solution_organic"}))
        canonical = Chem.MolToSmiles(target, canonical=True, isomericSmiles=True)
    except Exception:
        return _failed("IDENTITY_BACKEND_ERROR")
    if (identity.status != "KEY_AVAILABLE"
            or identity.key != expected_state_key
            or sha256(canonical.encode()).hexdigest() != expected_mapped_sha256):
        return _failed("TARGET_IDENTITY_DRIFT")
    return {"status": "AVAILABLE", "reason": None,
            "mapped_target": smiles}
