"""Candidate v2 exact polar FLOW grammar with occurrence auditing.

The frozen v1 enumerator remains unchanged. V2 defines a separate action
substrate and censors any network whose reached occurrences disagree.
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
    LandscapeNetworkEdge,
    LandscapeNetworkResult,
    LandscapeNetworkState,
    LocalLandscapeResult,
    enumerate_successors,
)
from .landscape_semantics import LandscapeMappedOccurrence
from .occurrence_invariance import (
    OccurrenceFutureFingerprint,
    OccurrenceInvarianceResult,
)


def enumerate_successors_v2(
    source: LandscapeMappedOccurrence,
    *,
    max_event_attempts: int,
    max_automorphisms: int = 100000,
) -> LocalLandscapeResult:
    """Enumerate every M2 candidate on one canonical v2 action substrate."""
    normalized_source = normalize_action_occurrence(source)
    raw = enumerate_successors(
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
        identity = (event.key, normalized_target.mapped_smiles)
        if identity not in seen:
            seen.add(identity)
            successors.append((event, normalized_target))
    return LocalLandscapeResult(
        True, None, raw.candidate_count, raw.attempted_count,
        raw.executor_accepted_count, raw.executor_rejected_count,
        raw.executor_rejection_counts, dict(sorted(exclusions.items())),
        tuple(successors))


def _future_fingerprint(
    occurrence: LandscapeMappedOccurrence,
    max_event_attempts: int,
) -> OccurrenceFutureFingerprint:
    local = enumerate_successors_v2(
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


def compare_occurrence_futures_v2(
    occurrences: Sequence[LandscapeMappedOccurrence],
    *,
    max_event_attempts: int,
) -> OccurrenceInvarianceResult:
    """Compare complete v2 event-labelled successor multisets."""
    if len(occurrences) < 2:
        raise ValueError("v2 comparison requires at least two occurrences")
    if any(not isinstance(item, LandscapeMappedOccurrence)
           for item in occurrences):
        raise TypeError("v2 comparison needs mapped occurrences")
    state_key = occurrences[0].state.key
    context_key = occurrences[0].state.context.key
    if any(item.state.key != state_key or item.state.context.key != context_key
           for item in occurrences[1:]):
        raise ValueError("v2 occurrences must share one state and context")
    if len({item.occurrence_id for item in occurrences}) != len(occurrences):
        raise ValueError("v2 occurrence IDs must be unique")
    rows = tuple(_future_fingerprint(item, max_event_attempts)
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


class ExactLandscapeEnumeratorV2:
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
            raise TypeError("v2 root must be a mapped occurrence")
        for name, value, minimum in (
            ("horizon", horizon, 0),
            ("max_event_attempts_per_state", max_event_attempts_per_state, 0),
            ("max_states", max_states, 1),
            ("max_edges", max_edges, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"v2 {name} must be integer >= {minimum}")
        root = normalize_action_occurrence(root)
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
            comparison = compare_occurrence_futures_v2(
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
            local = enumerate_successors_v2(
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
