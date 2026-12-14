"""Complete FLOW events generated solely from PR18 v3 canonical states."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Mapping

from .canonical_landscape_v3 import (
    CanonicalChemicalState, CanonicalStateCensored,
    CanonicalStateOutOfDomain,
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
class V3Event:
    key: str
    source_state_key: str
    target_state_key: str
    move_count: int


@dataclass(frozen=True)
class LocalV3Result:
    complete: bool
    censor_reason: str | None
    candidate_count: int
    attempted_count: int
    executor_accepted_count: int
    executor_rejected_count: int
    executor_rejection_counts: Mapping[str, int]
    domain_rejection_counts: Mapping[str, int]
    successors: tuple[tuple[V3Event, CanonicalChemicalState], ...]

    @property
    def semantic_edge_count(self) -> int:
        return len(self.successors)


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


def enumerate_successors_v3(
    state: CanonicalChemicalState,
    *,
    max_event_attempts: int,
    max_automorphisms: int = 100000,
) -> LocalV3Result:
    """Enumerate a whole local grammar or return a censored result."""
    if not isinstance(state, CanonicalChemicalState):
        raise TypeError("v3 enumeration requires a canonical chemical state")
    if type(max_event_attempts) is not int or max_event_attempts < 0:
        raise ValueError("max_event_attempts must be nonnegative")
    if type(max_automorphisms) is not int or max_automorphisms < 1:
        raise ValueError("max_automorphisms must be positive")
    from mechet.forward_expert import verify_electron_step

    total = attempted = accepted = rejected = 0
    rejection_codes: Counter[str] = Counter()
    domain_rejections: Counter[str] = Counter()
    successors: list[tuple[V3Event, CanonicalChemicalState]] = []
    seen: set[tuple[str, str]] = set()

    def result(complete: bool, reason: str | None) -> LocalV3Result:
        return LocalV3Result(
            complete, reason, total, attempted, accepted, rejected,
            dict(sorted(rejection_codes.items())),
            dict(sorted(domain_rejections.items())),
            tuple(successors) if complete else (),
        )

    try:
        substrate = state.action_substrate()
        source_occurrence = LandscapeMappedOccurrence.from_smiles(
            "v3-canonical-source", substrate, state.context)
        if source_occurrence.state.species != state.species:
            return result(False, "SOURCE_STATE_DRIFT")
        source_mol = _parsed_molecule(substrate)
        if source_mol is None:
            return result(False, "SOURCE_INVALID")
        source_maps, source_formula, source_charge = _atom_formula_and_maps(
            source_mol)
        primitives = polar_primitive_moves(substrate)
        total = candidate_count(len(primitives))
    except CanonicalStateOutOfDomain as error:
        return result(False, f"SOURCE_OUT_OF_DOMAIN:{error}")
    except CanonicalStateCensored as error:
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
        try:
            target = CanonicalChemicalState.from_smiles(
                target_smiles, state.context)
        except CanonicalStateOutOfDomain:
            domain_rejections["TARGET_OUTSIDE_DOMAIN"] += 1
            continue
        except CanonicalStateCensored:
            return result(False, "TARGET_CANONICALIZATION_CENSORED")
        try:
            target.action_substrate()
        except CanonicalStateOutOfDomain:
            domain_rejections["TARGET_OUTSIDE_DOMAIN"] += 1
            continue
        except CanonicalStateCensored:
            return result(False, "TARGET_RECONSTRUCTION_CENSORED")
        try:
            target_occurrence = LandscapeMappedOccurrence.from_smiles(
                f"v3-canonical-target:{attempted}", target_smiles,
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
        }, prefix="landscape-event-v3", length=64)
        identity = (event_key, target.key)
        if identity in seen:
            continue
        seen.add(identity)
        successors.append((V3Event(
            event_key, state.key, target.key, old_signature.move_count), target))
    return result(True, None)


@dataclass(frozen=True)
class NetworkV3State:
    state: CanonicalChemicalState
    minimum_depth: int


@dataclass(frozen=True)
class NetworkV3Edge:
    source_state_key: str
    target_state_key: str
    event_key: str
    move_count: int


@dataclass(frozen=True)
class NetworkV3Result:
    complete: bool
    censor_reason: str | None
    horizon: int
    states: tuple[NetworkV3State, ...]
    edges: tuple[NetworkV3Edge, ...]
    state_counts_by_depth: Mapping[int, int]
    attempted_by_depth: Mapping[int, int]
    accepted_by_depth: Mapping[int, int]
    expanded_state_keys: tuple[str, ...]


class ExactLandscapeEnumeratorV3:
    """Expand each canonical chemistry state once at a fixed horizon."""

    def enumerate(
        self,
        root: CanonicalChemicalState,
        *,
        horizon: int = 4,
        max_event_attempts_per_state: int,
        max_states: int,
        max_edges: int,
    ) -> NetworkV3Result:
        if not isinstance(root, CanonicalChemicalState):
            raise TypeError("v3 network root must be canonical chemistry")
        for name, value, minimum in (
            ("horizon", horizon, 0),
            ("max_event_attempts_per_state", max_event_attempts_per_state, 0),
            ("max_states", max_states, 1),
            ("max_edges", max_edges, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        states: dict[str, NetworkV3State] = {
            root.key: NetworkV3State(root, 0)}
        pending = deque([root.key])
        edges: list[NetworkV3Edge] = []
        seen_edges: set[tuple[str, str, str]] = set()
        expanded: list[str] = []
        attempted: Counter[int] = Counter()
        accepted: Counter[int] = Counter()

        def result(complete: bool, reason: str | None) -> NetworkV3Result:
            depths = Counter(row.minimum_depth for row in states.values())
            return NetworkV3Result(
                complete, reason, horizon, tuple(states.values()), tuple(edges),
                dict(sorted(depths.items())), dict(sorted(attempted.items())),
                dict(sorted(accepted.items())), tuple(expanded))

        while pending:
            source_key = pending.popleft()
            source = states[source_key]
            depth = source.minimum_depth
            if depth >= horizon:
                continue
            try:
                local = enumerate_successors_v3(
                    source.state,
                    max_event_attempts=max_event_attempts_per_state)
            except Exception:
                return result(False, "LOCAL:BACKEND_ERROR")
            if (not isinstance(local, LocalV3Result)
                    or type(local.complete) is not bool
                    or any(type(n) is not int or n < 0 for n in (
                        local.candidate_count, local.attempted_count,
                        local.executor_accepted_count,
                        local.executor_rejected_count))
                    or local.executor_accepted_count
                    + local.executor_rejected_count != local.attempted_count
                    or local.attempted_count > local.candidate_count
                    or (local.complete and (
                        local.censor_reason is not None
                        or local.attempted_count != local.candidate_count))
                    or (not local.complete and (
                        not isinstance(local.censor_reason, str)
                        or not local.censor_reason or local.successors))):
                return result(False, "LOCAL:INVALID_AUDIT")
            attempted[depth] += local.attempted_count
            accepted[depth] += local.executor_accepted_count
            if not local.complete:
                return result(False, f"LOCAL:{local.censor_reason}")
            expanded.append(source_key)
            for event, target in local.successors:
                if (not isinstance(event, V3Event)
                        or not isinstance(target, CanonicalChemicalState)
                        or event.source_state_key != source_key
                        or event.target_state_key != target.key
                        or target.context != source.state.context):
                    return result(False, "LOCAL:EVENT_STATE_MISMATCH")
                identity = (source_key, event.key, target.key)
                if target.key not in states and len(states) >= max_states:
                    return result(False, "STATE_CEILING")
                if identity not in seen_edges and len(edges) >= max_edges:
                    return result(False, "EDGE_CEILING")
                if target.key not in states:
                    states[target.key] = NetworkV3State(target, depth + 1)
                    pending.append(target.key)
                if identity in seen_edges:
                    continue
                seen_edges.add(identity)
                edges.append(NetworkV3Edge(
                    source_key, target.key, event.key, event.move_count))
        return result(True, None)
