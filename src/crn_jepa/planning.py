"""Generic handle-free CRN planning utilities.

For Phase-0 MechET execution use session_planning.py, which preserves private
ExecutionOccurrence handles. This module is retained for future backends that
can execute directly from canonical ReactionState.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Callable, Iterable, Protocol, Sequence

from .executor import Executor
from .schema import ElectronEvent, ReactionState


class EventProposer(Protocol):
    def propose(
        self,
        state: ReactionState,
        *,
        goal: ReactionState | None = None,
        limit: int,
    ) -> Sequence[ElectronEvent]:
        ...


ScoreFn = Callable[[ReactionState, ElectronEvent, ReactionState | None], float]
GoalFn = Callable[[ReactionState], bool]


@dataclass(frozen=True)
class SearchBudget:
    max_depth: int = 8
    max_expanded_states: int = 128
    max_executor_calls: int = 512
    proposals_per_state: int = 8


@dataclass(frozen=True)
class SearchResult:
    success: bool
    state_path: tuple[ReactionState, ...]
    event_path: tuple[ElectronEvent, ...]
    expanded_states: int
    executor_calls: int
    termination: str


def best_first_search(
    *,
    start: ReactionState,
    proposer: EventProposer,
    executor: Executor,
    is_goal: GoalFn,
    score_event: ScoreFn,
    budget: SearchBudget,
    goal: ReactionState | None = None,
) -> SearchResult:
    """Best-first executor search with explicit matched-budget accounting."""
    if is_goal(start):
        return SearchResult(True, (start,), (), 0, 0, "start_is_goal")

    queue: list[
        tuple[float, int, ReactionState, tuple[ReactionState, ...], tuple[ElectronEvent, ...]]
    ] = []
    counter = 0
    heapq.heappush(queue, (0.0, counter, start, (start,), ()))
    expanded = 0
    calls = 0
    seen: set[str] = {start.state_id}

    while queue:
        if expanded >= budget.max_expanded_states:
            return SearchResult(False, (), (), expanded, calls, "expanded_state_budget")
        _, _, state, states, events = heapq.heappop(queue)
        expanded += 1

        if len(events) >= budget.max_depth:
            continue

        candidates = proposer.propose(
            state,
            goal=goal,
            limit=budget.proposals_per_state,
        )
        for event in candidates:
            if calls >= budget.max_executor_calls:
                return SearchResult(False, (), (), expanded, calls, "executor_call_budget")
            calls += 1
            outcome = executor.apply(state, event)
            target = outcome.target_state
            if not outcome.validation.accepted or target is None:
                continue
            next_states = states + (target,)
            next_events = events + (event,)
            if is_goal(target):
                return SearchResult(
                    True,
                    next_states,
                    next_events,
                    expanded,
                    calls,
                    "goal",
                )
            if target.state_id in seen:
                continue
            seen.add(target.state_id)
            priority = -float(score_event(state, event, goal))
            counter += 1
            heapq.heappush(
                queue,
                (priority, counter, target, next_states, next_events),
            )

    return SearchResult(False, (), (), expanded, calls, "queue_exhausted")
