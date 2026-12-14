"""Prospective state-only FLOW events with global target-H domain validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping

from rdkit import Chem

from .canonical_landscape_v3 import (
    CanonicalChemicalState, CanonicalStateCensored, CanonicalStateOutOfDomain,
)
from .canonical_landscape_v3_1_candidate_v2 import (
    CandidateChemicalState, CandidateStateCensored,
    CandidateStateOutOfDomain, _parse_normalized,
)
from .exact_landscape import (
    _ALLOWED_ELEMENTS, _atom_formula_and_maps, _parsed_molecule,
    candidate_count, iter_flow_events, polar_primitive_moves,
)
from .ids import stable_hash
from .landscape_semantics import (
    LandscapeEventSignature, LandscapeMappedOccurrence,
    ResonanceEnumerationCensored, SymmetryEnumerationCensored,
)


_CERTIFIED_CHEMICAL_REJECTIONS = frozenset({
    "BE_DELTA_MUST_BE_ONE_ATOMIC_MOVE", "BE_DELTA_BOND_INVALID",
    "BE_DELTA_BOND_ORDER_INVALID", "BE_DELTA_CHARGE_MAP_INVALID",
    "BE_DELTA_CHARGE_PRECONDITION", "ATOM_MAP_MISSING",
    "SOURCE_HAS_NO_RADICAL_ELECTRONS", "SOURCE_HAS_NO_ELECTRON_PAIR",
    "SOURCE_NOT_IN_TARGET_BOND", "CLEAVAGE_TARGET_NOT_IN_BOND",
    "NONLOCAL_BOND_SHIFT", "UNSUPPORTED_MOVE", "INVALID_BOND_ORDER",
})
_CERTIFIED_SANITIZATION_PREFIXES = (
    "Explicit valence for atom ", "Can't kekulize mol.",
    "non-ring atom ",
)


def _certified_executor_rejection(message: str) -> bool:
    return (message in _CERTIFIED_CHEMICAL_REJECTIONS
            or message.startswith(_CERTIFIED_SANITIZATION_PREFIXES))


@dataclass(frozen=True)
class CandidateEvent:
    key: str
    source_state_key: str
    target_state_key: str
    move_count: int


@dataclass(frozen=True)
class LocalCandidateResult:
    complete: bool
    censor_reason: str | None
    candidate_count: int
    attempted_count: int
    executor_accepted_count: int
    executor_rejected_count: int
    executor_rejection_counts: Mapping[str, int]
    domain_rejection_counts: Mapping[str, int]
    successors: tuple[tuple[CandidateEvent, CandidateChemicalState], ...]

    @property
    def semantic_edge_count(self) -> int:
        return len(self.successors)


@dataclass(frozen=True)
class CandidateInventory:
    state_key: str
    substrate_sha256: str
    primitive_count: int
    candidate_count: int
    ordered_primitives: tuple[str, ...]
    ordered_primitive_sha256: str


def candidate_inventory(state: CandidateChemicalState) -> CandidateInventory:
    """Report the complete ordered grammar inputs without executing events."""
    if not isinstance(state, CandidateChemicalState):
        raise TypeError("candidate inventory requires a candidate chemical state")
    substrate = state.action_substrate()
    if CandidateChemicalState.from_smiles(substrate, state.context).key != state.key:
        raise CandidateStateCensored("SOURCE_STATE_DRIFT")
    primitives = polar_primitive_moves(substrate)
    ordered = tuple(json.dumps(move.to_raw(), sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
                    for move in primitives)
    payload = json.dumps({"grammar": "FLOW-k<=2-v3.1-candidate",
                          "state_key": state.key,
                          "ordered_primitives": ordered},
                         sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()
    return CandidateInventory(
        state.key, sha256(substrate.encode()).hexdigest(),
        len(primitives), candidate_count(len(primitives)), ordered,
        sha256(payload).hexdigest())


def _checked_events(primitives, total: int):
    """Stream exactly the frozen grammar cardinality or emit a censor."""
    try:
        events = iter(iter_flow_events(primitives))
    except Exception:
        yield None, "GRAMMAR_ITERATION_ERROR"
        return
    for _ in range(total):
        try:
            yield next(events), None
        except StopIteration:
            yield None, "GRAMMAR_INCOMPLETE"
            return
        except Exception:
            yield None, "GRAMMAR_ITERATION_ERROR"
            return
    try:
        next(events)
    except StopIteration:
        return
    except Exception:
        yield None, "GRAMMAR_ITERATION_ERROR"
        return
    yield None, "GRAMMAR_OVERRUN"


def _frozen_v3_excludes_target(smiles: str, context) -> bool:
    """Resolve only a candidate censor using the already frozen v3 domain."""
    try:
        CanonicalChemicalState.from_smiles(smiles, context).action_substrate()
    except CanonicalStateOutOfDomain:
        return True
    except (CanonicalStateCensored, RuntimeError, TypeError, ValueError):
        return False
    return False


def _has_multicoordinated_h(target_mol: Chem.Mol) -> bool:
    """Check one map-independent target-domain fact before state projection."""
    return any(atom.GetAtomicNum() == 1 and atom.GetDegree() > 1
               for atom in target_mol.GetAtoms())


def enumerate_successors_candidate(
    state: CandidateChemicalState,
    *,
    max_event_attempts: int,
    max_automorphisms: int = 100000,
) -> LocalCandidateResult:
    """Enumerate a whole local grammar or return a censored result."""
    if not isinstance(state, CandidateChemicalState):
        raise TypeError("v3.1 enumeration requires a candidate chemical state")
    if type(max_event_attempts) is not int or max_event_attempts < 0:
        raise ValueError("max_event_attempts must be nonnegative")
    if type(max_automorphisms) is not int or max_automorphisms < 1:
        raise ValueError("max_automorphisms must be positive")
    from mechet.forward_expert import verify_electron_step

    total = attempted = accepted = rejected = 0
    rejection_codes: Counter[str] = Counter()
    domain_rejections: Counter[str] = Counter()
    successors: list[tuple[CandidateEvent, CandidateChemicalState]] = []
    seen: set[tuple[str, str]] = set()

    def result(complete: bool, reason: str | None) -> LocalCandidateResult:
        return LocalCandidateResult(
            complete, reason, total, attempted, accepted, rejected,
            dict(sorted(rejection_codes.items())),
            dict(sorted(domain_rejections.items())),
            tuple(successors) if complete else (),
        )

    try:
        substrate = state.action_substrate()
        if CandidateChemicalState.from_smiles(
                substrate, state.context).key != state.key:
            return result(False, "SOURCE_STATE_DRIFT")
        source_occurrence = LandscapeMappedOccurrence.from_smiles(
            "v3.1-candidate-source", substrate, state.context)
        source_mol = _parsed_molecule(substrate)
        if source_mol is None:
            return result(False, "SOURCE_INVALID")
        source_maps, source_formula, source_charge = _atom_formula_and_maps(
            source_mol)
        primitives = polar_primitive_moves(substrate)
        total = candidate_count(len(primitives))
    except CandidateStateOutOfDomain as error:
        return result(False, f"SOURCE_OUT_OF_DOMAIN:{error}")
    except CandidateStateCensored as error:
        return result(False, f"SOURCE_CENSORED:{error}")
    except (RuntimeError, TypeError, ValueError):
        return result(False, "SOURCE_OR_GRAMMAR_ERROR")
    if total > max_event_attempts:
        return result(False, "EVENT_ATTEMPT_CEILING")

    for moves, grammar_error in _checked_events(primitives, total):
        if grammar_error is not None:
            return result(False, grammar_error)
        attempted += 1
        raw_moves = [move.to_raw() for move in moves]
        try:
            execution = verify_electron_step(substrate, raw_moves)
        except Exception:
            return result(False, "EXECUTOR_ERROR")
        if (not isinstance(execution, dict)
                or type(execution.get("ok")) is not bool):
            return result(False, "EXECUTOR_OUTPUT_INVALID")
        if not execution["ok"]:
            if (execution.get("code") != "CHEMICAL_STATE_INVALID"
                    or execution.get("state_smiles") != ""
                    or not isinstance(execution.get("message"), str)
                    or not execution["message"]):
                return result(False, "EXECUTOR_OUTPUT_INVALID")
            if not _certified_executor_rejection(execution["message"]):
                return result(False, "EXECUTOR_BACKEND_ERROR")
            rejected += 1
            rejection_codes[execution["code"]] += 1
            continue
        if execution.get("code") != "PASS":
            return result(False, "EXECUTOR_OUTPUT_INVALID")
        accepted += 1
        target_smiles = execution.get("state_smiles")
        try:
            target_mol = (_parsed_molecule(target_smiles)
                          if isinstance(target_smiles, str) else None)
        except Exception:
            target_mol = None
        if target_mol is None:
            domain_rejections["EXECUTOR_OUTPUT_INVALID"] += 1
            return result(False, "EXECUTOR_OUTPUT_INVALID")
        try:
            target_maps, target_formula, target_charge = _atom_formula_and_maps(
                target_mol)
        except ValueError:
            domain_rejections["ATOM_INVENTORY_CHANGED"] += 1
            return result(False, "ATOM_INVENTORY_CHANGED")
        if target_maps.keys() != source_maps.keys():
            domain_rejections["ATOM_INVENTORY_CHANGED"] += 1
            return result(False, "ATOM_INVENTORY_CHANGED")
        if target_maps != source_maps:
            domain_rejections["ATOM_ELEMENT_CHANGED"] += 1
            return result(False, "ATOM_ELEMENT_CHANGED")
        if target_formula != source_formula or target_charge != source_charge:
            domain_rejections["FORMULA_CHANGED"] += 1
            return result(False, "FORMULA_CHANGED")
        if any(atom.GetIsotope() for atom in target_mol.GetAtoms()):
            domain_rejections["ISOTOPE_OUTSIDE_DOMAIN"] += 1
            continue
        if any(atom.GetNumRadicalElectrons() for atom in target_mol.GetAtoms()):
            domain_rejections["RADICAL_OUTSIDE_DOMAIN"] += 1
            continue
        if any(z not in _ALLOWED_ELEMENTS for z in target_maps.values()):
            domain_rejections["ELEMENT_OUTSIDE_DOMAIN"] += 1
            continue
        if _has_multicoordinated_h(target_mol):
            domain_rejections["TARGET_H_COORDINATION_OUTSIDE_DOMAIN"] += 1
            continue
        try:
            normalized_target = _parse_normalized(target_smiles)
        except CandidateStateOutOfDomain:
            domain_rejections["TARGET_OUTSIDE_DOMAIN"] += 1
            continue
        except CandidateStateCensored:
            return result(False, "TARGET_CANONICALIZATION_CENSORED")
        if any(atom.GetNumRadicalElectrons() or atom.GetIsotope()
               for atom in normalized_target.GetAtoms()):
            domain_rejections["TARGET_OUTSIDE_DOMAIN"] += 1
            continue
        try:
            target = CandidateChemicalState.from_smiles(
                target_smiles, state.context)
        except CandidateStateOutOfDomain:
            domain_rejections["TARGET_OUTSIDE_DOMAIN"] += 1
            continue
        except CandidateStateCensored:
            if _frozen_v3_excludes_target(target_smiles, state.context):
                domain_rejections["TARGET_OUTSIDE_FROZEN_V3_DOMAIN"] += 1
                continue
            return result(False, "TARGET_CANONICALIZATION_CENSORED")
        try:
            target.action_substrate()
        except CandidateStateOutOfDomain:
            domain_rejections["TARGET_OUTSIDE_DOMAIN"] += 1
            continue
        except CandidateStateCensored:
            return result(False, "TARGET_RECONSTRUCTION_CENSORED")
        try:
            target_occurrence = LandscapeMappedOccurrence.from_smiles(
                f"v3.1-candidate-target:{attempted}", target_smiles,
                state.context)
            old_signature = LandscapeEventSignature.from_transition(
                source_occurrence, target_occurrence, raw_moves,
                max_automorphisms=max_automorphisms)
        except SymmetryEnumerationCensored:
            return result(False, "SYMMETRY_LIMIT")
        except ResonanceEnumerationCensored:
            return result(False, "RESONANCE_LIMIT")
        except (RuntimeError, TypeError, ValueError):
            return result(False, "EVENT_ID_INVALID")
        event_key = stable_hash({
            "source": state.key, "target": target.key,
            "move_count": old_signature.move_count,
            "normalized": old_signature.normalized,
        }, prefix="landscape-event-v3.1-candidate", length=64)
        identity = (event_key, target.key)
        if identity in seen:
            continue
        seen.add(identity)
        successors.append((CandidateEvent(
            event_key, state.key, target.key, old_signature.move_count), target))
    return result(True, None)
