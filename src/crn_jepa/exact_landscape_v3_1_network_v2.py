"""Prospective v2 network with complete-local successor conservation."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Mapping

from .canonical_landscape_v3_1_candidate_v2 import CandidateChemicalState
from .exact_landscape_v3_1_candidate_domain_v3 import (
    CandidateEvent, LocalCandidateResult, enumerate_successors_candidate,
)


@dataclass(frozen=True)
class NetworkV3_1State:
    state: CandidateChemicalState
    minimum_depth: int


@dataclass(frozen=True)
class NetworkV3_1Edge:
    source_state_key: str
    target_state_key: str
    event_key: str
    move_count: int


@dataclass(frozen=True)
class NetworkV3_1Result:
    complete: bool
    censor_reason: str | None
    horizon: int
    states: tuple[NetworkV3_1State, ...]
    edges: tuple[NetworkV3_1Edge, ...]
    state_counts_by_depth: Mapping[int, int]
    attempted_by_depth: Mapping[int, int]
    accepted_by_depth: Mapping[int, int]
    expanded_state_keys: tuple[str, ...]


def _valid_local(local: object) -> bool:
    if not isinstance(local, LocalCandidateResult) or type(local.complete) is not bool:
        return False
    counts = (local.candidate_count, local.attempted_count,
              local.executor_accepted_count, local.executor_rejected_count)
    if (any(type(number) is not int or number < 0 for number in counts)
            or local.executor_accepted_count + local.executor_rejected_count
            != local.attempted_count
            or local.attempted_count > local.candidate_count):
        return False
    for mapping in (local.executor_rejection_counts,
                    local.domain_rejection_counts):
        if (not isinstance(mapping, Mapping)
                or any(not isinstance(key, str) or not key
                       or type(value) is not int or value < 0
                       for key, value in mapping.items())):
            return False
    if (sum(local.executor_rejection_counts.values())
            != local.executor_rejected_count
            or sum(local.domain_rejection_counts.values())
            > local.executor_accepted_count):
        return False
    if local.complete:
        return (local.censor_reason is None
                and local.attempted_count == local.candidate_count
                and isinstance(local.successors, tuple)
                and (local.executor_accepted_count
                     == sum(local.domain_rejection_counts.values())
                     or len(local.successors) > 0)
                and len(local.successors)
                + sum(local.domain_rejection_counts.values())
                <= local.executor_accepted_count)
    return (isinstance(local.censor_reason, str)
            and bool(local.censor_reason)
            and local.successors == ())


class ExactLandscapeEnumeratorV3_1_V2:
    """Expand each candidate state once without product or provenance input."""

    def enumerate(
        self,
        root: CandidateChemicalState,
        *,
        horizon: int = 4,
        max_event_attempts_per_state: int,
        max_states: int,
        max_edges: int,
    ) -> NetworkV3_1Result:
        if not isinstance(root, CandidateChemicalState):
            raise TypeError("v3.1 network root must be candidate chemistry")
        for name, value, minimum in (
            ("horizon", horizon, 0),
            ("max_event_attempts_per_state", max_event_attempts_per_state, 0),
            ("max_states", max_states, 1),
            ("max_edges", max_edges, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        states: dict[str, NetworkV3_1State] = {
            root.key: NetworkV3_1State(root, 0)}
        pending = deque([root.key])
        edges: list[NetworkV3_1Edge] = []
        seen_edges: set[tuple[str, str, str]] = set()
        expanded: list[str] = []
        attempted: Counter[int] = Counter()
        accepted: Counter[int] = Counter()

        def result(complete: bool, reason: str | None) -> NetworkV3_1Result:
            depths = Counter(row.minimum_depth for row in states.values())
            return NetworkV3_1Result(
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
                local = enumerate_successors_candidate(
                    source.state,
                    max_event_attempts=max_event_attempts_per_state)
            except Exception:
                return result(False, "LOCAL:BACKEND_ERROR")
            if (not _valid_local(local)
                    or local.attempted_count > max_event_attempts_per_state):
                return result(False, "LOCAL:INVALID_AUDIT")
            attempted[depth] += local.attempted_count
            accepted[depth] += local.executor_accepted_count
            if not local.complete:
                return result(False, f"LOCAL:{local.censor_reason}")
            expanded.append(source_key)
            for item in local.successors:
                if (not isinstance(item, tuple) or len(item) != 2):
                    return result(False, "LOCAL:EVENT_STATE_MISMATCH")
                event, target = item
                if (not isinstance(event, CandidateEvent)
                        or not isinstance(target, CandidateChemicalState)
                        or not isinstance(event.key, str) or not event.key
                        or type(event.move_count) is not int
                        or event.move_count not in (1, 2)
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
                    states[target.key] = NetworkV3_1State(target, depth + 1)
                    pending.append(target.key)
                if identity in seen_edges:
                    continue
                seen_edges.add(identity)
                edges.append(NetworkV3_1Edge(
                    source_key, target.key, event.key, event.move_count))
        return result(True, None)
