"""Counterfactual branch construction using private execution sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .data.records import BranchLabel, CounterfactualBranch
from .execution import ExecutionBackend, ExecutionSession
from .schema import ElectronEvent, ReactionState, Species
from .serialization import event_to_dict, species_to_dict, state_to_dict
from .training.candidates import add_reference_after_generation


ContinuationSelector = Callable[
    [ExecutionSession, ReactionState, int],
    ElectronEvent | None,
]


@dataclass(frozen=True)
class SessionBranchConfig:
    horizon: int = 4
    max_first_actions: int = 8


def _merge_species(
    registry: dict[str, Species],
    session: ExecutionSession,
    state: ReactionState,
) -> None:
    for instance in state.species:
        if instance.species_id not in registry:
            registry[instance.species_id] = session.get_species(
                instance.species_id
            )


def build_session_counterfactual_branches(
    *,
    root_session: ExecutionSession,
    backend: ExecutionBackend,
    species_registry: dict[str, Species],
    reference_event: ElectronEvent,
    goal: ReactionState,
    continuation: ContinuationSelector,
    reference_continuation: ContinuationSelector | None = None,
    config: SessionBranchConfig,
) -> tuple[CounterfactualBranch, ...]:
    """Evaluate first-action alternatives under a frozen bounded continuation.

    BOUNDED_UNPRODUCTIVE is a task label: the branch did not reach the frozen
    goal under this continuation policy and horizon. It is not a claim that the
    chemistry is globally impossible.
    """
    if config.horizon < 1:
        raise ValueError("horizon must be >= 1")
    if config.max_first_actions < 2:
        raise ValueError("max_first_actions must be >= 2")

    alternatives = root_session.propose_events(
        limit=config.max_first_actions - 1,
    )
    first_actions = add_reference_after_generation(
        alternatives,
        reference_event,
        limit=config.max_first_actions,
    )
    branches: list[CounterfactualBranch] = []

    for index, first_event in enumerate(first_actions):
        is_reference = first_event.event_id == reference_event.event_id
        outcome = root_session.apply(first_event)
        common_metadata = {
            "first_event": event_to_dict(first_event),
            "is_reference": is_reference,
            "reference_event_id": reference_event.event_id,
            "continuation_policy": (
                "reference_verified_suffix"
                if is_reference and reference_continuation is not None
                else "external_frozen"
            ),
            "alternative_generation_uses_gold": False,
            "label_scope": "bounded_frozen_continuation_outcome",
        }
        if (
            not outcome.accepted
            or outcome.target_state is None
            or outcome.target_occurrence is None
        ):
            branches.append(
                CounterfactualBranch(
                    branch_id=(
                        f"{root_session.occurrence.occurrence_id}:branch:{index}"
                    ),
                    root_state_id=root_session.state.state_id,
                    root_occurrence_id=root_session.occurrence.occurrence_id,
                    first_event_id=first_event.event_id,
                    future_state_ids=(),
                    future_occurrence_ids=(),
                    future_event_ids=(),
                    horizon=config.horizon,
                    label=BranchLabel.EXECUTOR_REJECTED,
                    goal_state_id=goal.state_id,
                    metadata={
                        **common_metadata,
                        "termination": "first_event_rejected",
                        "executor_code": outcome.code,
                    },
                )
            )
            continue

        state = outcome.target_state
        occurrence = outcome.target_occurrence
        resolved = outcome.resolved_event or first_event
        state_ids = [state.state_id]
        occurrence_ids = [occurrence.occurrence_id]
        event_ids = [resolved.event_id]
        seen = {root_session.state.state_id, state.state_id}
        termination = "horizon_exhausted"

        if state.state_id == root_session.state.state_id:
            label = BranchLabel.CYCLE_OR_REPEAT
            termination = "cycle_or_repeat"
        elif state.state_id == goal.state_id:
            label = (
                BranchLabel.REFERENCE_PRODUCTIVE
                if first_event.event_id == reference_event.event_id
                else BranchLabel.ALTERNATE_PRODUCTIVE_VERIFIED
            )
            termination = "goal"
        else:
            label = None

        _merge_species(species_registry, root_session, state)
        session = backend.bind(
            state=state,
            occurrence=occurrence,
            species=species_registry,
        )

        for step_index in range(1, config.horizon):
            if label is not None:
                break
            selector = (
                reference_continuation
                if is_reference and reference_continuation is not None
                else continuation
            )
            next_event = selector(session, goal, step_index)
            if next_event is None:
                termination = "continuation_no_candidate"
                break
            next_outcome = session.apply(next_event)
            if (
                not next_outcome.accepted
                or next_outcome.target_state is None
                or next_outcome.target_occurrence is None
            ):
                termination = "continuation_rejected"
                break

            state = next_outcome.target_state
            occurrence = next_outcome.target_occurrence
            resolved = next_outcome.resolved_event or next_event
            event_ids.append(resolved.event_id)
            state_ids.append(state.state_id)
            occurrence_ids.append(occurrence.occurrence_id)

            if state.state_id in seen:
                label = BranchLabel.CYCLE_OR_REPEAT
                termination = "cycle_or_repeat"
                break
            seen.add(state.state_id)

            if state.state_id == goal.state_id:
                label = (
                    BranchLabel.REFERENCE_PRODUCTIVE
                    if first_event.event_id == reference_event.event_id
                    else BranchLabel.ALTERNATE_PRODUCTIVE_VERIFIED
                )
                termination = "goal"
                break

            _merge_species(species_registry, session, state)
            session = backend.bind(
                state=state,
                occurrence=occurrence,
                species=species_registry,
            )

        if label is None:
            label = (
                BranchLabel.FORMALLY_EXECUTABLE_UNKNOWN
                if termination == "continuation_rejected"
                else BranchLabel.BOUNDED_UNPRODUCTIVE
            )

        _merge_species(species_registry, session, state)
        endpoint_species = [
            species_to_dict(species_registry[instance.species_id])
            for instance in state.species
        ]

        branches.append(
            CounterfactualBranch(
                branch_id=(
                    f"{root_session.occurrence.occurrence_id}:branch:{index}"
                ),
                root_state_id=root_session.state.state_id,
                root_occurrence_id=root_session.occurrence.occurrence_id,
                first_event_id=first_event.event_id,
                future_state_ids=tuple(state_ids),
                future_occurrence_ids=tuple(occurrence_ids),
                future_event_ids=tuple(event_ids),
                horizon=config.horizon,
                label=label,
                goal_state_id=goal.state_id,
                metadata={
                    **common_metadata,
                    "termination": termination,
                    "endpoint_state": state_to_dict(state),
                    "endpoint_species": endpoint_species,
                },
            )
        )

    return tuple(branches)
