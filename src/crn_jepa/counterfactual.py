"""Generic handle-free counterfactual construction.

For Phase-0 MechET counterfactuals use session_counterfactual.py. This legacy
generic helper is retained only for backends whose canonical ReactionState is
itself executable and should not be used to bypass private execution handles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .data.records import BranchLabel, CounterfactualBranch
from .executor import Executor
from .planning import EventProposer
from .schema import ElectronEvent, ReactionState
from .serialization import event_to_dict


ContinuationPolicy = Callable[
    [ReactionState, ReactionState | None, int],
    ElectronEvent | None,
]
ProductivityFn = Callable[[ReactionState], bool]


@dataclass(frozen=True)
class BranchBuildConfig:
    horizon: int = 4
    max_first_actions: int = 8


def build_counterfactual_branches(
    *,
    root: ReactionState,
    proposer: EventProposer,
    executor: Executor,
    continuation: ContinuationPolicy,
    config: BranchBuildConfig,
    goal: ReactionState | None = None,
    is_verified_productive: ProductivityFn | None = None,
    reference_event_id: str | None = None,
) -> tuple[CounterfactualBranch, ...]:
    """Execute alternative first events and bounded continuations.

    Unknown executable branches remain unknown. The helper never turns a
    non-reference executable branch into a negative merely because it differs
    from the reference event.

    The complete first-event payload is frozen in branch metadata because
    counterfactual actions need not exist in the original normalized dataset.
    """
    first_actions = proposer.propose(
        root,
        goal=goal,
        limit=config.max_first_actions,
    )
    branches: list[CounterfactualBranch] = []

    for index, first_event in enumerate(first_actions):
        common_metadata = {"first_event": event_to_dict(first_event)}
        outcome = executor.apply(root, first_event)
        if not outcome.validation.accepted or outcome.target_state is None:
            branches.append(
                CounterfactualBranch(
                    branch_id=f"{root.state_id}:{index}",
                    root_state_id=root.state_id,
                    first_event_id=first_event.event_id,
                    future_state_ids=(),
                    future_event_ids=(),
                    horizon=config.horizon,
                    label=BranchLabel.EXECUTOR_REJECTED,
                    goal_state_id=goal.state_id if goal else None,
                    metadata=common_metadata,
                )
            )
            continue

        current = outcome.target_state
        state_ids = [current.state_id]
        event_ids = [first_event.event_id]
        seen = {root.state_id, current.state_id}
        label: BranchLabel | None = None

        if is_verified_productive is not None and is_verified_productive(current):
            label = (
                BranchLabel.REFERENCE_PRODUCTIVE
                if first_event.event_id == reference_event_id
                else BranchLabel.ALTERNATE_PRODUCTIVE_VERIFIED
            )

        for step in range(1, config.horizon):
            if label is not None:
                break
            next_event = continuation(current, goal, step)
            if next_event is None:
                break
            next_outcome = executor.apply(current, next_event)
            if not next_outcome.validation.accepted or next_outcome.target_state is None:
                break
            current = next_outcome.target_state
            event_ids.append(next_event.event_id)
            state_ids.append(current.state_id)
            if current.state_id in seen:
                label = BranchLabel.CYCLE_OR_REPEAT
                break
            seen.add(current.state_id)
            if is_verified_productive is not None and is_verified_productive(current):
                label = (
                    BranchLabel.REFERENCE_PRODUCTIVE
                    if first_event.event_id == reference_event_id
                    else BranchLabel.ALTERNATE_PRODUCTIVE_VERIFIED
                )
                break

        if label is None:
            label = BranchLabel.FORMALLY_EXECUTABLE_UNKNOWN

        branches.append(
            CounterfactualBranch(
                branch_id=f"{root.state_id}:{index}",
                root_state_id=root.state_id,
                first_event_id=first_event.event_id,
                future_state_ids=tuple(state_ids),
                future_event_ids=tuple(event_ids),
                horizon=config.horizon,
                label=label,
                goal_state_id=goal.state_id if goal else None,
                metadata=common_metadata,
            )
        )

    return tuple(branches)
