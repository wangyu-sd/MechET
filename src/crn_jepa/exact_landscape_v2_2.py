"""Complete PR18 v2.2 polar FLOW enumeration and occurrence audit.

Frozen v1 and v2.1 modules are imported as read-only building blocks.
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Sequence

from .action_substrate_v2 import (
    ActionSubstrateCensored,
    ActionSubstrateOutOfDomain,
    normalize_action_occurrence,
)
from .exact_landscape import (
    _ALLOWED_ELEMENTS,
    _atom_formula_and_maps,
    _parsed_molecule,
    LandscapeNetworkEdge,
    LandscapeNetworkResult,
    LandscapeNetworkState,
    LocalLandscapeResult,
    candidate_count,
    iter_flow_events,
    polar_primitive_moves,
)
from .landscape_semantics import (
    LandscapeMappedOccurrence,
    ResonanceEnumerationCensored,
    SymmetryEnumerationCensored,
)
from .landscape_semantics_v2_2 import (
    LandscapeCanonicalizationCensored,
    canonical_occurrence_v2_2,
    event_signature_v2_2,
)
from .occurrence_invariance import (
    OccurrenceFutureFingerprint,
    OccurrenceInvarianceResult,
)


def _execute(smiles: str, moves: list[dict]) -> dict:
    from mechet.forward_expert import verify_electron_step

    return verify_electron_step(smiles, moves)


def _is_rdkit_argument_error(error: BaseException) -> bool:
    return (type(error).__module__ == "Boost.Python"
            and type(error).__name__ == "ArgumentError")


def _empty_censor(reason: str) -> LocalLandscapeResult:
    return LocalLandscapeResult(False, reason, 0, 0, 0, 0, {}, {}, ())


def _enumerate_raw_v2_2(
    source: LandscapeMappedOccurrence,
    *,
    max_event_attempts: int,
    max_automorphisms: int,
) -> LocalLandscapeResult:
    original = _parsed_molecule(source.mapped_smiles)
    if original is None:
        raise ValueError("invalid source occurrence")
    source_maps, source_formula, source_charge = _atom_formula_and_maps(original)
    if any(z not in _ALLOWED_ELEMENTS for z in source_maps.values()):
        raise ValueError("source contains an element outside PR18 v2.2")
    primitives = polar_primitive_moves(source.mapped_smiles)
    total = candidate_count(len(primitives))
    attempts = accepted = rejected = 0
    rejection_codes: Counter[str] = Counter()
    domain_rejections: Counter[str] = Counter()
    successors: list[tuple] = []
    seen: set[tuple[str, str]] = set()

    def result(complete: bool, reason: str | None) -> LocalLandscapeResult:
        return LocalLandscapeResult(
            complete=complete,
            censor_reason=reason,
            candidate_count=total,
            attempted_count=attempts,
            executor_accepted_count=accepted,
            executor_rejected_count=rejected,
            executor_rejection_counts=dict(sorted(rejection_codes.items())),
            domain_rejection_counts=dict(sorted(domain_rejections.items())),
            successors=tuple(successors) if complete else (),
        )

    if total > max_event_attempts:
        return result(False, "EVENT_ATTEMPT_CEILING")

    for moves in iter_flow_events(primitives):
        attempts += 1
        execution = _execute(source.mapped_smiles,
                             [move.to_raw() for move in moves])
        if not execution.get("ok"):
            rejected += 1
            rejection_codes[str(execution.get("code", "UNKNOWN"))] += 1
            continue
        accepted += 1
        target_smiles = execution.get("state_smiles")
        target_mol = (_parsed_molecule(target_smiles)
                      if isinstance(target_smiles, str) else None)
        if target_mol is None:
            domain_rejections["EXECUTOR_OUTPUT_INVALID"] += 1
            return result(False, "EXECUTOR_OUTPUT_INVALID")
        try:
            target_maps, target_formula, target_charge = (
                _atom_formula_and_maps(target_mol))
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
            occurrence = canonical_occurrence_v2_2(
                f"{source.occurrence_id}:m2:{attempts}", target_smiles,
                source.state.context)
            signature = event_signature_v2_2(
                source, occurrence, [move.to_raw() for move in moves],
                max_automorphisms=max_automorphisms)
        except SymmetryEnumerationCensored:
            return result(False, "SYMMETRY_LIMIT")
        except ResonanceEnumerationCensored:
            return result(False, "RESONANCE_LIMIT")
        except LandscapeCanonicalizationCensored:
            domain_rejections["RESONANCE_FORM_INVALID"] += 1
            return result(False, "RESONANCE_FORM_INVALID")
        except ValueError:
            return result(False, "EVENT_ID_INVALID")
        identity = (signature.key, occurrence.mapped_smiles)
        if identity not in seen:
            seen.add(identity)
            successors.append((signature, occurrence))
    return result(True, None)


def enumerate_successors_v2_2(
    source: LandscapeMappedOccurrence,
    *,
    max_event_attempts: int,
    max_automorphisms: int = 100000,
) -> LocalLandscapeResult:
    """Enumerate the full v2.1 grammar with v2.2 semantic identities."""
    if not isinstance(source, LandscapeMappedOccurrence):
        raise TypeError("source must be a mapped landscape occurrence")
    if type(max_event_attempts) is not int or max_event_attempts < 0:
        raise ValueError("max_event_attempts must be a nonnegative integer")
    if type(max_automorphisms) is not int or max_automorphisms < 1:
        raise ValueError("max_automorphisms must be a positive integer")
    try:
        normalized_source = normalize_action_occurrence(source)
    except Exception as error:
        if _is_rdkit_argument_error(error):
            return _empty_censor("RESONANCE_FORM_INVALID")
        raise
    raw = _enumerate_raw_v2_2(
        normalized_source, max_event_attempts=max_event_attempts,
        max_automorphisms=max_automorphisms)
    if not raw.complete:
        return raw
    exclusions = Counter(raw.domain_rejection_counts)
    successors = []
    seen: set[tuple[str, str]] = set()
    for event, target in raw.successors:
        try:
            normalized_target = normalize_action_occurrence(target)
        except ActionSubstrateOutOfDomain as error:
            exclusions[str(error)] += 1
            continue
        except ActionSubstrateCensored as error:
            exclusions[str(error)] += 1
            return LocalLandscapeResult(
                False, f"TARGET:{error}", raw.candidate_count,
                raw.attempted_count, raw.executor_accepted_count,
                raw.executor_rejected_count, raw.executor_rejection_counts,
                dict(sorted(exclusions.items())), ())
        except Exception as error:
            if not _is_rdkit_argument_error(error):
                raise
            exclusions["RESONANCE_FORM_INVALID"] += 1
            return LocalLandscapeResult(
                False, "RESONANCE_FORM_INVALID", raw.candidate_count,
                raw.attempted_count, raw.executor_accepted_count,
                raw.executor_rejected_count, raw.executor_rejection_counts,
                dict(sorted(exclusions.items())), ())
        identity = (event.key, normalized_target.mapped_smiles)
        if identity not in seen:
            seen.add(identity)
            successors.append((event, normalized_target))
    return LocalLandscapeResult(
        True, None, raw.candidate_count, raw.attempted_count,
        raw.executor_accepted_count, raw.executor_rejected_count,
        raw.executor_rejection_counts, dict(sorted(exclusions.items())),
        tuple(successors))


def _future_fingerprint_v2_2(
    occurrence: LandscapeMappedOccurrence,
    max_event_attempts: int,
) -> OccurrenceFutureFingerprint:
    local = enumerate_successors_v2_2(
        occurrence, max_event_attempts=max_event_attempts)
    counts = Counter((event.key, target.state.key)
                     for event, target in local.successors)
    return OccurrenceFutureFingerprint(
        occurrence_id=occurrence.occurrence_id,
        mapped_smiles=occurrence.mapped_smiles,
        state_key=occurrence.state.key,
        complete=local.complete,
        censor_reason=local.censor_reason,
        candidate_count=local.candidate_count,
        attempted_count=local.attempted_count,
        accepted_count=local.executor_accepted_count,
        domain_rejection_counts=dict(local.domain_rejection_counts),
        signature_counts=tuple((event, target, count)
                               for (event, target), count
                               in sorted(counts.items())),
    )


def compare_occurrence_futures_v2_2(
    occurrences: Sequence[LandscapeMappedOccurrence],
    *,
    max_event_attempts: int,
) -> OccurrenceInvarianceResult:
    """Compare every complete event-labelled successor multiset."""
    if len(occurrences) < 2:
        raise ValueError("v2.2 comparison requires at least two occurrences")
    if any(not isinstance(item, LandscapeMappedOccurrence)
           for item in occurrences):
        raise TypeError("v2.2 comparison needs mapped occurrences")
    state_key = occurrences[0].state.key
    context_key = occurrences[0].state.context.key
    if any(item.state.key != state_key
           or item.state.context.key != context_key
           for item in occurrences[1:]):
        raise ValueError("v2.2 occurrences must share one state and context")
    if len({item.occurrence_id for item in occurrences}) != len(occurrences):
        raise ValueError("v2.2 occurrence IDs must be unique")
    rows = tuple(_future_fingerprint_v2_2(item, max_event_attempts)
                 for item in occurrences)
    if any(not row.complete for row in rows):
        return OccurrenceInvarianceResult(state_key, "UNKNOWN", rows, None)
    reference = {(event, target): count for event, target, count
                 in rows[0].signature_counts}
    for row in rows[1:]:
        actual = {(event, target): count for event, target, count
                  in row.signature_counts}
        for event, target in sorted(reference.keys() | actual.keys()):
            left, right = (reference.get((event, target), 0),
                           actual.get((event, target), 0))
            if left != right:
                return OccurrenceInvarianceResult(state_key, "FAIL", rows, {
                    "event_key": event,
                    "target_state_key": target,
                    "left_occurrence_id": rows[0].occurrence_id,
                    "right_occurrence_id": row.occurrence_id,
                    "left_count": left,
                    "right_count": right,
                })
    return OccurrenceInvarianceResult(state_key, "PASS", rows, None)


class ExactLandscapeEnumeratorV2_2:
    """BFS that audits every reached alternate mapped occurrence."""

    def enumerate(
        self,
        root: LandscapeMappedOccurrence,
        *,
        horizon: int,
        max_event_attempts_per_state: int,
        max_states: int,
        max_edges: int,
    ) -> LandscapeNetworkResult:
        if not isinstance(root, LandscapeMappedOccurrence):
            raise TypeError("v2.2 root must be a mapped occurrence")
        for name, value, minimum in (
            ("horizon", horizon, 0),
            ("max_event_attempts_per_state", max_event_attempts_per_state, 0),
            ("max_states", max_states, 1),
            ("max_edges", max_edges, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"v2.2 {name} must be integer >= {minimum}")
        try:
            root = normalize_action_occurrence(root)
        except Exception as error:
            if _is_rdkit_argument_error(error):
                return LandscapeNetworkResult(
                    False, "RESONANCE_FORM_INVALID", horizon, (), (),
                    {}, {}, {}, occurrence_invariance_verified=False)
            raise
        states: dict[str, dict] = {
            root.state.key: {
                "state": root.state, "depth": 0, "occurrences": [root],
            }
        }
        pending = deque([root.state.key])
        expanded: set[str] = set()
        edges: list[LandscapeNetworkEdge] = []
        edge_keys: set[tuple[str, str, str]] = set()
        attempted_by_depth: Counter[int] = Counter()
        accepted_by_depth: Counter[int] = Counter()

        def result(complete: bool, reason: str | None) -> LandscapeNetworkResult:
            rows = tuple(LandscapeNetworkState(
                value["state"], value["depth"], tuple(value["occurrences"]))
                for value in states.values())
            counts = dict(sorted(Counter(row.minimum_depth for row in rows).items()))
            return LandscapeNetworkResult(
                complete, reason, horizon, rows, tuple(edges), counts,
                dict(sorted(attempted_by_depth.items())),
                dict(sorted(accepted_by_depth.items())),
                occurrence_invariance_verified=complete)

        def audit_group(value: dict) -> str | None:
            if len(value["occurrences"]) < 2:
                return None
            comparison = compare_occurrence_futures_v2_2(
                value["occurrences"],
                max_event_attempts=max_event_attempts_per_state)
            if comparison.verdict != "PASS":
                return ("OCCURRENCE_INVARIANCE_FAIL"
                        if comparison.verdict == "FAIL"
                        else "OCCURRENCE_INVARIANCE_UNKNOWN")
            return None

        while pending:
            source_key = pending.popleft()
            value = states[source_key]
            reason = audit_group(value)
            if reason is not None:
                return result(False, reason)
            if value["depth"] >= horizon:
                continue
            source = value["occurrences"][0]
            local = enumerate_successors_v2_2(
                source, max_event_attempts=max_event_attempts_per_state)
            attempted_by_depth[value["depth"]] += local.attempted_count
            accepted_by_depth[value["depth"]] += local.executor_accepted_count
            if not local.complete:
                return result(False, f"LOCAL:{local.censor_reason}")
            expanded.add(source_key)
            for event, target in local.successors:
                target_key = target.state.key
                edge_id = (source_key, event.key, target_key)
                if target_key not in states and len(states) >= max_states:
                    return result(False, "STATE_CEILING")
                if edge_id not in edge_keys and len(edges) >= max_edges:
                    return result(False, "EDGE_CEILING")
                if target_key in expanded:
                    reason = audit_group({
                        "occurrences": [states[target_key]["occurrences"][0],
                                        target]})
                    if reason is not None:
                        return result(False, reason)
                if target_key not in states:
                    states[target_key] = {
                        "state": target.state, "depth": value["depth"] + 1,
                        "occurrences": [],
                    }
                    pending.append(target_key)
                states[target_key]["occurrences"].append(target)
                if edge_id not in edge_keys:
                    edge_keys.add(edge_id)
                    edges.append(LandscapeNetworkEdge(
                        source_key, target_key, event.key, event.move_count,
                        source.occurrence_id, target.occurrence_id))
        return result(True, None)
