"""Count complete polar FLOW event futures before mapped successor deduplication."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
from typing import Mapping

from .action_substrate_v2_7 import select_fixed_action_substrate
from .exact_landscape import (
    _ALLOWED_ELEMENTS, _atom_formula_and_maps, _parsed_molecule,
    candidate_count, iter_flow_events, polar_primitive_moves,
)
from .grounded_actions import GroundedMove
from .landscape_semantics import (
    LandscapeContext, LandscapeEventSignature, LandscapeMappedOccurrence,
    ResonanceEnumerationCensored, SymmetryEnumerationCensored,
)


@dataclass(frozen=True)
class EventFutureV29:
    complete: bool
    reason: str | None
    candidate_count: int
    attempted_count: int
    accepted_count: int
    rejected_count: int
    executor_rejection_counts: Mapping[str, int]
    domain_rejection_counts: Mapping[str, int]
    signature_counts: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class PairFutureV29:
    verdict: str
    reason: str | None
    candidate_key: str | None
    terminal_hashes: tuple[str, ...]
    futures: tuple[EventFutureV29, ...]
    witness: Mapping[str, str | int] | None


def _attempt(
    source: LandscapeMappedOccurrence,
    moves: tuple[GroundedMove, ...],
    source_maps: dict[int, int],
    source_formula: Counter[int],
    source_charge: int,
    max_automorphisms: int,
) -> tuple[str, str | None, tuple[str, str] | None]:
    """Classify one candidate under the frozen executor and domain rules."""
    from mechet.forward_expert import verify_electron_step

    raw_moves = [move.to_raw() for move in moves]
    try:
        execution = verify_electron_step(source.mapped_smiles, raw_moves)
    except Exception:
        return "CENSOR", "EXECUTOR_ERROR", None
    if not isinstance(execution, dict):
        return "CENSOR", "EXECUTOR_OUTPUT_INVALID", None
    if not execution.get("ok"):
        return "EXECUTOR_REJECTED", str(execution.get("code", "UNKNOWN")), None
    target_smiles = execution.get("state_smiles")
    target_mol = (_parsed_molecule(target_smiles)
                  if isinstance(target_smiles, str) else None)
    if target_mol is None:
        return "CENSOR", "EXECUTOR_OUTPUT_INVALID", None
    try:
        target_maps, target_formula, target_charge = _atom_formula_and_maps(target_mol)
    except ValueError:
        return "CENSOR", "ATOM_INVENTORY_CHANGED", None
    if target_maps.keys() != source_maps.keys():
        return "CENSOR", "ATOM_INVENTORY_CHANGED", None
    if target_maps != source_maps:
        return "CENSOR", "ATOM_ELEMENT_CHANGED", None
    if target_formula != source_formula or target_charge != source_charge:
        return "CENSOR", "FORMULA_CHANGED", None
    if any(atom.GetIsotope() for atom in target_mol.GetAtoms()):
        return "DOMAIN_REJECTED", "ISOTOPE_OUTSIDE_DOMAIN", None
    if any(atom.GetNumRadicalElectrons() for atom in target_mol.GetAtoms()):
        return "DOMAIN_REJECTED", "RADICAL_OUTSIDE_DOMAIN", None
    if any(z not in _ALLOWED_ELEMENTS for z in target_maps.values()):
        return "DOMAIN_REJECTED", "ELEMENT_OUTSIDE_DOMAIN", None
    try:
        target = LandscapeMappedOccurrence.from_smiles(
            f"{source.occurrence_id}:v29", target_smiles, source.state.context)
        event = LandscapeEventSignature.from_transition(
            source, target, raw_moves, max_automorphisms=max_automorphisms)
    except SymmetryEnumerationCensored:
        return "CENSOR", "SYMMETRY_LIMIT", None
    except ResonanceEnumerationCensored:
        return "CENSOR", "RESONANCE_LIMIT", None
    except ValueError:
        return "CENSOR", "EVENT_ID_INVALID", None
    return "VALID", None, (event.key, target.state.key)


def stream_event_future(
    source: LandscapeMappedOccurrence, *, max_event_attempts: int,
    max_automorphisms: int = 100000,
) -> EventFutureV29:
    """Return the exact event/target multiset, or no multiset on a censor."""
    if not isinstance(source, LandscapeMappedOccurrence):
        raise TypeError("source must be a mapped landscape occurrence")
    if type(max_event_attempts) is not int or max_event_attempts < 0:
        raise ValueError("max_event_attempts must be nonnegative")
    if type(max_automorphisms) is not int or max_automorphisms < 1:
        raise ValueError("max_automorphisms must be positive")
    original = _parsed_molecule(source.mapped_smiles)
    if original is None:
        raise ValueError("invalid source occurrence")
    source_maps, source_formula, source_charge = _atom_formula_and_maps(original)
    if any(z not in _ALLOWED_ELEMENTS for z in source_maps.values()):
        raise ValueError("source contains an element outside PR18 v1")
    primitives = polar_primitive_moves(source.mapped_smiles)
    total = candidate_count(len(primitives))
    attempted = accepted = rejected = 0
    executor_rejections: Counter[str] = Counter()
    domain_rejections: Counter[str] = Counter()
    signatures: Counter[tuple[str, str]] = Counter()

    def finish(complete: bool, reason: str | None) -> EventFutureV29:
        return EventFutureV29(
            complete, reason, total, attempted, accepted, rejected,
            dict(sorted(executor_rejections.items())),
            dict(sorted(domain_rejections.items())),
            tuple((event, target, count)
                  for (event, target), count in sorted(signatures.items()))
            if complete else (),
        )

    if total > max_event_attempts:
        return finish(False, "EVENT_ATTEMPT_CEILING")
    for moves in iter_flow_events(primitives):
        attempted += 1
        status, reason, pair = _attempt(
            source, moves, source_maps, source_formula, source_charge,
            max_automorphisms)
        if status == "EXECUTOR_REJECTED":
            rejected += 1
            executor_rejections[reason or "UNKNOWN"] += 1
        else:
            accepted += 1
            if status == "DOMAIN_REJECTED":
                domain_rejections[reason or "UNKNOWN"] += 1
            elif status == "CENSOR":
                if reason in {"EXECUTOR_OUTPUT_INVALID", "ATOM_INVENTORY_CHANGED",
                              "ATOM_ELEMENT_CHANGED", "FORMULA_CHANGED"}:
                    domain_rejections[reason] += 1
                return finish(False, reason)
            elif status == "VALID" and pair is not None:
                signatures[pair] += 1
            else:
                return finish(False, "ATTEMPT_SCHEMA_INVALID")
    return finish(True, None)


def compare_selected_pair(
    left: str, right: str, *, max_forms: int = 1000,
    max_rounds: int = 8, max_event_attempts: int = 100000,
    max_automorphisms: int = 100000,
) -> PairFutureV29:
    """Compare two nonidentical mapped selected terminals of one state."""
    selections = tuple(select_fixed_action_substrate(
        smiles, max_forms=max_forms, max_rounds=max_rounds)
        for smiles in (left, right))

    def unknown(reason: str, key: str | None = None,
                hashes: tuple[str, ...] = ()) -> PairFutureV29:
        return PairFutureV29("UNKNOWN", reason, key, hashes, (), None)

    for selected in selections:
        if selected["status"] != "AVAILABLE":
            return unknown(selected["reason"] or selected["status"])
    keys = tuple(selected["candidate_key"] for selected in selections)
    if keys[0] != keys[1]:
        return unknown("CANDIDATE_KEY_MISMATCH")
    terminals = tuple(selected["mapped_terminal"] for selected in selections)
    hashes = tuple(sha256(text.encode()).hexdigest() for text in terminals)
    if terminals[0] == terminals[1]:
        return unknown("UNINFORMATIVE_PAIR", keys[0], hashes)
    context = LandscapeContext.from_evidence({"domain": "solution_organic"})
    try:
        sources = tuple(LandscapeMappedOccurrence.from_smiles(
            f"v29:{index}", text, context) for index, text in enumerate(terminals))
    except ValueError:
        return unknown("SELECTED_TERMINAL_INVALID", keys[0], hashes)
    if sources[0].state.key != sources[1].state.key:
        return unknown("STATE_KEY_MISMATCH", keys[0], hashes)
    futures = tuple(stream_event_future(
        source, max_event_attempts=max_event_attempts,
        max_automorphisms=max_automorphisms) for source in sources)
    for future in futures:
        if not future.complete:
            return unknown(future.reason or "FUTURE_UNKNOWN", keys[0], hashes)
    first = {(event, target): count for event, target, count
             in futures[0].signature_counts}
    second = {(event, target): count for event, target, count
              in futures[1].signature_counts}
    for event, target in sorted(first.keys() | second.keys()):
        a, b = first.get((event, target), 0), second.get((event, target), 0)
        if a != b:
            return PairFutureV29("FAIL_INVARIANCE", None, keys[0], hashes,
                                 futures, {"event_key": event,
                                           "target_state_key": target,
                                           "left_count": a, "right_count": b})
    return PairFutureV29("PASS_LOCAL", None, keys[0], hashes, futures, None)


def public_calibration(limit: int = 1000) -> dict:
    """Time evenly spaced candidates of a fixed public synthetic source."""
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be positive")
    smiles = ".".join(
        f"[NH2:{3*i+1}][CH:{3*i+2}]=[O:{3*i+3}]" for i in range(4))
    source = LandscapeMappedOccurrence.from_smiles(
        "public-calibration", smiles,
        LandscapeContext.from_evidence({"domain": "solution_organic"}))
    molecule = _parsed_molecule(smiles)
    assert molecule is not None
    maps, formula, charge = _atom_formula_and_maps(molecule)
    primitives = polar_primitive_moves(smiles)
    total = candidate_count(len(primitives))
    stride = max(1, total // limit)
    sampled = accepted = 0
    start = perf_counter()
    for index, moves in enumerate(iter_flow_events(primitives)):
        if index % stride:
            continue
        status, _, _ = _attempt(source, moves, maps, formula, charge, 100000)
        sampled += 1
        if status != "EXECUTOR_REJECTED":
            accepted += 1
        if sampled == limit:
            break
    return {"candidate_count": total, "sampled_attempts": sampled,
            "sampled_accepted": accepted,
            "elapsed_seconds": perf_counter() - start}
