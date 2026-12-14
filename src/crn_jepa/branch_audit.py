"""Goal-blind bounded continuation audit for Phase-4 first actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from .execution import ExecutedStep, ExecutionBackend, ExecutionSession
from .ids import canonical_json
from .model_inputs import event_to_view
from .persistent_crn import (
    EventGenerator,
    PersistentBudget,
    PersistentCRNExplorer,
)
from .schema import ElectronEvent, ReactionState, Species


FirstActionObserver = Callable[
    [ElectronEvent, ExecutedStep, Mapping[str, Species], float | None, int | None],
    None,
]


@dataclass(frozen=True)
class BranchAuditBudget:
    horizon: int = 4
    first_actions: int = 8
    continuation_expanded_states: int = 2
    continuation_executor_calls: int = 16
    continuation_model_calls: int = 2
    continuation_proposals_per_state: int = 8

    def __post_init__(self) -> None:
        if min(
            self.horizon,
            self.first_actions,
            self.continuation_expanded_states,
            self.continuation_executor_calls,
            self.continuation_model_calls,
            self.continuation_proposals_per_state,
        ) < 1:
            raise ValueError("all branch-audit budgets must be positive")


@dataclass(frozen=True)
class BranchAuditRow:
    first_event_id: str
    is_reference: bool
    proposed_by_policy: bool
    proposal_logprob: float | None
    label: str
    executor_code: str
    successor_state_id: str | None
    continuation_termination: str | None
    continuation_model_calls: int
    continuation_executor_calls: int
    continuation_accepted_events: int
    continuation_rejected_events: int
    reachable_state_ids: tuple[str, ...]
    continuation_transition_signature: tuple[tuple[str, str, str], ...]
    model_visible_reference_equivalent: bool


BranchStateObserver = Callable[
    [ElectronEvent, BranchAuditRow, Mapping[str, ReactionState], Mapping[str, Species]],
    None,
]


def executor_action_key(event: ElectronEvent) -> tuple:
    """Identify the mapped move executed, ignoring inventory display IDs."""
    raw_moves = event.metadata.get("raw_moves") or ()
    if not raw_moves:
        return ("model_view_fallback", event_to_view(event).semantic_key())
    normalized = []
    for move in raw_moves:
        endpoints = []
        for name in ("source", "sink"):
            endpoint = move[name]
            endpoints.append({
                "kind": str(endpoint["kind"]),
                "atoms": sorted(int(atom) for atom in endpoint["atoms"]),
            })
        normalized.append({
            "source": endpoints[0],
            "sink": endpoints[1],
            "electrons": int(move["electrons"]),
        })
    return ("mapped_executor_moves", canonical_json(normalized))


def bounded_branch_label(
    *,
    is_reference: bool,
    accepted: bool,
    evaluable: bool,
    goal_reached: bool,
) -> str:
    """Label only the declared frozen-policy, finite-budget question."""
    if not accepted:
        return "executor_rejected"
    if not evaluable:
        return "executable_unresolved"
    if goal_reached:
        return (
            "reference_productive" if is_reference
            else "alternate_productive_verified"
        )
    return "bounded_unproductive"


def generate_first_action_slate(
    root_session: ExecutionSession,
    generator: EventGenerator,
    reference_event: ElectronEvent,
    budget: BranchAuditBudget,
) -> tuple[tuple[ElectronEvent, float | None, bool, bool, bool], ...]:
    """Freeze proposals before adding the exact reference action for audit."""
    if reference_event.source_state_id != root_session.state.state_id:
        raise ValueError("reference event/root state mismatch")
    generated = tuple(generator.propose(
        root_session,
        event_depth=0,
        remaining_budget=budget.horizon,
        limit=budget.first_actions,
    ))
    if len(generated) > budget.first_actions:
        raise ValueError("generator exceeded first-action budget")

    reference_key = executor_action_key(reference_event)
    reference_view_key = event_to_view(reference_event).semantic_key()
    first_actions: list[tuple[ElectronEvent, float | None, bool, bool, bool]] = []
    seen = set()
    for proposal in generated:
        event = proposal.event
        if event.source_state_id != root_session.state.state_id:
            raise ValueError("first-action source state mismatch")
        key = executor_action_key(event)
        if key in seen:
            continue
        seen.add(key)
        first_actions.append((
            event, proposal.logprob, True, key == reference_key,
            event_to_view(event).semantic_key() == reference_view_key,
        ))
    if reference_key not in seen:
        first_actions.append((reference_event, None, False, True, True))
    return tuple(first_actions)


def audit_first_actions(
    *,
    root_session: ExecutionSession,
    backend: ExecutionBackend,
    species_registry: Mapping[str, Species],
    generator: EventGenerator,
    reference_event: ElectronEvent,
    goal_state_id: str,
    budget: BranchAuditBudget,
    first_action_observer: FirstActionObserver | None = None,
    branch_state_observer: BranchStateObserver | None = None,
) -> tuple[BranchAuditRow, ...]:
    """Generate without gold, then audit every proposed first action equally.

    The reference event is injected only if its mapped executor action is missing.
    An injected row is marked audit-only for later proposal-ranking analyses.
    """
    if not goal_state_id:
        raise ValueError("goal state ID is required for audit")

    first_actions = generate_first_action_slate(
        root_session, generator, reference_event, budget,
    )

    rows = []

    def append_completed(
        event: ElectronEvent,
        row: BranchAuditRow,
        states: Mapping[str, ReactionState],
        available_species: Mapping[str, Species],
    ) -> None:
        if set(states) != set(row.reachable_state_ids):
            raise ValueError("branch snapshot/reachable state mismatch")
        needed_species = {
            instance.species_id
            for state in states.values()
            for instance in state.species
        }
        if not needed_species <= set(available_species):
            raise ValueError("branch snapshot lacks referenced species")
        rows.append(row)
        if branch_state_observer is not None:
            branch_state_observer(
                event, row, states,
                {key: available_species[key] for key in sorted(needed_species)},
            )

    for rank, (event, logprob, proposed, is_reference, view_equivalent) in enumerate(
        first_actions, start=1,
    ):
        outcome = root_session.apply(event)
        accepted = bool(outcome.accepted)
        target = outcome.target_state
        occurrence = outcome.target_occurrence
        resolved = outcome.resolved_event
        registry = dict(species_registry)
        if target is not None:
            for instance in target.species:
                if instance.species_id not in registry:
                    species = root_session.get_species(instance.species_id)
                    registry[species.species_id] = species
        if first_action_observer is not None:
            first_action_observer(
                event, outcome, registry, logprob, rank if proposed else None,
            )
        if not accepted:
            append_completed(event, BranchAuditRow(
                event.event_id, is_reference, proposed, logprob,
                bounded_branch_label(
                    is_reference=is_reference, accepted=False,
                    evaluable=False, goal_reached=False,
                ),
                str(outcome.code), None, None, 0, 0, 0, 0, (), (),
                view_equivalent,
            ), {}, registry)
            continue
        if target is None or occurrence is None or resolved is None:
            append_completed(event, BranchAuditRow(
                event.event_id, is_reference, proposed, logprob,
                bounded_branch_label(
                    is_reference=is_reference, accepted=True,
                    evaluable=False, goal_reached=False,
                ),
                str(outcome.code),
                target.state_id if target is not None else None,
                "incomplete_executor_result", 0, 0, 0, 0,
                (target.state_id,) if target is not None else (), (),
                view_equivalent,
            ), {target.state_id: target} if target is not None else {}, registry)
            continue
        if occurrence.canonical_state_id != target.state_id:
            raise ValueError("first-action occurrence/state mismatch")

        if target.state_id == goal_state_id or budget.horizon == 1:
            reached = target.state_id == goal_state_id
            append_completed(event, BranchAuditRow(
                event.event_id, is_reference, proposed, logprob,
                bounded_branch_label(
                    is_reference=is_reference, accepted=True,
                    evaluable=True, goal_reached=reached,
                ),
                str(outcome.code), target.state_id,
                "first_action_goal" if reached else "horizon_exhausted",
                0, 0, 0, 0, (target.state_id,), (),
                view_equivalent,
            ), {target.state_id: target}, registry)
            continue

        session = backend.bind(
            state=target, occurrence=occurrence, species=registry,
        )
        explorer = PersistentCRNExplorer(
            start_session=session,
            backend=backend,
            species_registry=registry,
            generator=generator,
            budget=PersistentBudget(
                max_depth=budget.horizon - 1,
                max_expanded_states=budget.continuation_expanded_states,
                max_executor_calls=budget.continuation_executor_calls,
                max_proposal_model_calls=budget.continuation_model_calls,
                proposals_per_state=budget.continuation_proposals_per_state,
            ),
            frontier_mode="policy_likelihood",
        )
        result = explorer.run()
        reached = goal_state_id in explorer.network.states
        append_completed(event, BranchAuditRow(
            event.event_id, is_reference, proposed, logprob,
            bounded_branch_label(
                is_reference=is_reference, accepted=True,
                evaluable=True, goal_reached=reached,
            ),
            str(outcome.code), target.state_id, result.termination,
            result.proposal_model_calls, result.executor_calls,
            result.accepted_events, result.rejected_events,
            tuple(sorted(explorer.network.states)), result.transition_signature,
            view_equivalent,
        ), explorer.network.states, explorer.network.species)
    return tuple(rows)
