"""Handle-aware planning over execution sessions."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Callable, Sequence

from .execution import ExecutionBackend, ExecutionSession
from .schema import ElectronEvent, ReactionState, Species


SessionScoreFn = Callable[
    [ExecutionSession, Sequence[ElectronEvent], ReactionState],
    tuple[Sequence[float], Sequence[float]],
]


def score_increments(
    policy_logits: Sequence[float],
    reachability_logits: Sequence[float],
    *,
    mode: str,
    hybrid_alpha: float = 1.0,
) -> tuple[float, ...]:
    """Return additive log scores for one full proposal group."""
    if not policy_logits or len(policy_logits) != len(reachability_logits):
        raise ValueError("policy and reachability scores must match candidates")
    if hybrid_alpha < 0:
        raise ValueError("hybrid_alpha must be nonnegative")
    peak = max(policy_logits)
    normalizer = peak + math.log(
        sum(math.exp(value - peak) for value in policy_logits)
    )
    log_policy = tuple(value - normalizer for value in policy_logits)
    log_reachability = tuple(
        -max(0.0, -value) - math.log1p(math.exp(-abs(value)))
        for value in reachability_logits
    )
    if mode in {"greedy_local", "cumulative_log_policy"}:
        return log_policy
    if mode == "cumulative_reachability":
        return log_reachability
    if mode == "hybrid_cumulative":
        return tuple(
            policy + hybrid_alpha * reach
            for policy, reach in zip(log_policy, log_reachability)
        )
    raise ValueError(f"unknown search score mode: {mode}")


def transition_scores(
    policy_logits: Sequence[float],
    reachability_logits: Sequence[float],
    *,
    mode: str,
    parent_score: float,
    hybrid_alpha: float = 1.0,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return queue priorities and comparable cumulative dedup scores."""
    increments = score_increments(
        policy_logits, reachability_logits,
        mode=mode, hybrid_alpha=hybrid_alpha,
    )
    if mode == "greedy_local":
        return tuple(policy_logits), tuple(parent_score + x for x in increments)
    cumulative = tuple(parent_score + x for x in increments)
    return cumulative, cumulative


@dataclass(frozen=True)
class SessionSearchBudget:
    max_depth: int = 8
    max_expanded_states: int = 128
    max_executor_calls: int = 512
    proposals_per_state: int = 8


@dataclass(frozen=True)
class SessionSearchResult:
    success: bool
    state_ids: tuple[str, ...]
    occurrence_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    expanded_states: int
    executor_calls: int
    termination: str


def _merge_dynamic_species(
    registry: dict[str, Species],
    session: ExecutionSession,
    state: ReactionState,
) -> None:
    for instance in state.species:
        if instance.species_id not in registry:
            registry[instance.species_id] = session.get_species(
                instance.species_id
            )


def best_first_session_search(
    *,
    start_session: ExecutionSession,
    backend: ExecutionBackend,
    species_registry: dict[str, Species],
    goal: ReactionState,
    score_events: SessionScoreFn,
    budget: SessionSearchBudget,
    score_mode: str = "greedy_local",
    hybrid_alpha: float = 1.0,
) -> SessionSearchResult:
    """Best-first search with exact transitions and comparable path dedup."""
    if start_session.state.state_id == goal.state_id:
        return SessionSearchResult(
            True,
            (start_session.state.state_id,),
            (start_session.occurrence.occurrence_id,),
            (),
            0,
            0,
            "start_is_goal",
        )

    counter = 0
    queue = [
        (
            0.0,
            counter,
            start_session,
            (start_session.state.state_id,),
            (start_session.occurrence.occurrence_id,),
            (),
            0.0,
        )
    ]
    expanded = 0
    calls = 0
    best_score_by_state: dict[str, float] = {
        start_session.state.state_id: 0.0
    }

    while queue:
        if expanded >= budget.max_expanded_states:
            return SessionSearchResult(
                False, (), (), (), expanded, calls, "expanded_state_budget"
            )
        neg_priority, _, session, state_path, occurrence_path, event_path, path_score = (
            heapq.heappop(queue)
        )
        del neg_priority
        if path_score < best_score_by_state[session.state.state_id]:
            continue
        expanded += 1
        if len(event_path) >= budget.max_depth:
            continue

        candidates = session.propose_events(
            limit=budget.proposals_per_state,
        )
        if not candidates:
            continue
        policy_logits, reachability_logits = score_events(
            session, candidates, goal
        )
        priorities, comparable_scores = transition_scores(
            policy_logits, reachability_logits,
            mode=score_mode, parent_score=path_score,
            hybrid_alpha=hybrid_alpha,
        )
        scored = sorted(
            zip(priorities, comparable_scores, candidates),
            key=lambda item: item[0], reverse=True,
        )
        for priority, comparable_score, event in scored:
            if calls >= budget.max_executor_calls:
                return SessionSearchResult(
                    False, (), (), (), expanded, calls, "executor_call_budget"
                )
            calls += 1
            outcome = session.apply(event)
            if (
                not outcome.accepted
                or outcome.target_state is None
                or outcome.target_occurrence is None
            ):
                continue

            target_state = outcome.target_state
            target_occurrence = outcome.target_occurrence
            resolved_event = outcome.resolved_event or event
            next_state_path = state_path + (target_state.state_id,)
            next_occurrence_path = occurrence_path + (
                target_occurrence.occurrence_id,
            )
            next_event_path = event_path + (resolved_event.event_id,)

            if target_state.state_id == goal.state_id:
                return SessionSearchResult(
                    True,
                    next_state_path,
                    next_occurrence_path,
                    next_event_path,
                    expanded,
                    calls,
                    "goal",
                )

            previous = best_score_by_state.get(target_state.state_id)
            if previous is not None and comparable_score <= previous:
                continue
            best_score_by_state[target_state.state_id] = comparable_score

            _merge_dynamic_species(species_registry, session, target_state)
            next_session = backend.bind(
                state=target_state,
                occurrence=target_occurrence,
                species=species_registry,
            )
            counter += 1
            heapq.heappush(
                queue,
                (
                    -priority,
                    counter,
                    next_session,
                    next_state_path,
                    next_occurrence_path,
                    next_event_path,
                    comparable_score,
                ),
            )

    return SessionSearchResult(
        False, (), (), (), expanded, calls, "queue_exhausted"
    )
