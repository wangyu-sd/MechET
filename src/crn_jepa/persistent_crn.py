"""Persistent, scorer-independent executable CRN exploration.

Canonical states are expanded at most once. Executor occurrences retain private
handles, while every accepted resolved ElectronEvent remains a network edge.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Mapping, Protocol, Sequence

from .crn import ChemicalReactionNetwork
from .execution import ExecutionBackend, ExecutionOccurrence, ExecutionSession
from .schema import ElectronEvent, ReactionState, Species


@dataclass(frozen=True)
class PersistentBudget:
    max_depth: int
    max_expanded_states: int
    max_executor_calls: int
    max_proposal_model_calls: int
    proposals_per_state: int

    def __post_init__(self) -> None:
        if min(
            self.max_depth,
            self.max_expanded_states,
            self.max_executor_calls,
            self.max_proposal_model_calls,
            self.proposals_per_state,
        ) < 1:
            raise ValueError("all persistent CRN budgets must be positive")


@dataclass(frozen=True)
class ScoredProposal:
    event: ElectronEvent
    logprob: float


class EventGenerator(Protocol):
    def propose(
        self,
        session: ExecutionSession,
        *,
        event_depth: int,
        remaining_budget: int,
        limit: int,
    ) -> Sequence[ScoredProposal]:
        ...


class RootActionScorer(Protocol):
    def score(
        self,
        root: ReactionState,
        event: ElectronEvent,
        successor: ReactionState,
        species: Mapping[str, Species],
        *,
        policy_logprob: float,
        policy_rank: int,
    ) -> float:
        ...


@dataclass(frozen=True)
class AcceptedTrace:
    executor_call: int
    source_state_id: str
    target_state_id: str
    depth: int
    first_action_id: str
    path_state_ids: tuple[str, ...]


@dataclass(frozen=True)
class PersistentCRNResult:
    termination: str
    core_state_ids: tuple[str, ...]
    expanded_state_ids: tuple[str, ...]
    frontier_state_ids: tuple[str, ...]
    terminal_state_ids: tuple[str, ...]
    proposal_model_calls: int
    executor_calls: int
    proposed_events: int
    accepted_events: int
    rejected_events: int
    duplicate_successors: int
    cycle_events: int
    transition_signature: tuple[tuple[str, str, str], ...]
    root_score_calls: int = 0
    accepted_trace: tuple[AcceptedTrace, ...] = ()
    pruned_state_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class _StateRecord:
    state: ReactionState
    occurrence: ExecutionOccurrence
    depth: int
    path_score: float
    path_state_ids: tuple[str, ...]
    local_score: float = 0.0
    root_score: float = 0.0
    first_action_id: str = ""


class PersistentCRNExplorer:
    """Expand canonical states under one fixed action and executor budget.

    The frontier mode changes only *which* discovered state is expanded next.
    It cannot alter proposal generation, executor legality, or accounting.
    """

    def __init__(
        self,
        *,
        start_session: ExecutionSession,
        backend: ExecutionBackend,
        species_registry: Mapping[str, Species],
        generator: EventGenerator,
        budget: PersistentBudget,
        frontier_mode: str = "policy_likelihood",
        random_seed: int = 0,
        root_scorer: RootActionScorer | None = None,
        beam_width: int = 3,
    ) -> None:
        if frontier_mode not in {
            "random", "policy_likelihood", "local_policy", "root_critic",
            "executor_bfs", "policy_beam",
        }:
            raise ValueError(f"unknown frontier mode: {frontier_mode}")
        if frontier_mode == "root_critic" and root_scorer is None:
            raise ValueError("root_critic mode requires a root scorer")
        if frontier_mode == "policy_beam" and beam_width < 1:
            raise ValueError("policy beam width must be positive")
        if (
            start_session.occurrence.canonical_state_id
            != start_session.state.state_id
        ):
            raise ValueError("start occurrence canonical state mismatch")
        self.backend = backend
        self.generator = generator
        self.budget = budget
        self.frontier_mode = frontier_mode
        self.beam_width = beam_width
        self.root_scorer = root_scorer
        self._rng = random.Random(random_seed)
        self._start_session = start_session
        self.species_registry = dict(species_registry)
        self.network = ChemicalReactionNetwork()
        self._add_state(start_session.state, start_session)
        root = _StateRecord(
            start_session.state,
            start_session.occurrence,
            0,
            0.0,
            (start_session.state.state_id,),
        )
        self._records = {start_session.state.state_id: root}
        self._frontier = {start_session.state.state_id: root}
        self._expanded: list[str] = []
        self._expanded_set: set[str] = set()
        self._terminal: set[str] = set()
        self._pruned: set[str] = set()
        self._beam_expanded_by_depth: dict[int, int] = {}
        self.proposal_model_calls = 0
        self.executor_calls = 0
        self.proposed_events = 0
        self.accepted_events = 0
        self.rejected_events = 0
        self.duplicate_successors = 0
        self.cycle_events = 0
        self.root_score_calls = 0
        self.accepted_trace: list[AcceptedTrace] = []

    def _add_state(self, state: ReactionState, session: ExecutionSession) -> None:
        previous = self.network.states.get(state.state_id)
        if previous is not None:
            if previous != state:
                raise ValueError(f"conflicting canonical state: {state.state_id}")
            return
        for instance in state.species:
            species = self.species_registry.get(instance.species_id)
            if species is None:
                species = session.get_species(instance.species_id)
                self.species_registry[species.species_id] = species
            self.network.add_species(species)
        self.network.add_state(state)

    def _pop_frontier(self) -> _StateRecord:
        if self.frontier_mode == "random":
            state_id = self._rng.choice(tuple(sorted(self._frontier)))
        elif self.frontier_mode == "executor_bfs":
            state_id = min(
                self._frontier,
                key=lambda key: (self._frontier[key].depth, key),
            )
        elif self.frontier_mode == "policy_beam":
            state_id = min(
                self._frontier,
                key=lambda key: (
                    self._frontier[key].depth,
                    -self._frontier[key].path_score,
                    key,
                ),
            )
        else:
            state_id = min(
                self._frontier,
                key=lambda key: (
                    tuple(-value for value in self._record_score(self._frontier[key])),
                    key,
                ),
            )
        record = self._frontier.pop(state_id)
        if self.frontier_mode == "policy_beam":
            self._beam_expanded_by_depth[record.depth] = (
                self._beam_expanded_by_depth.get(record.depth, 0) + 1
            )
        return record

    def _trim_beam_frontier(self) -> None:
        if self.frontier_mode != "policy_beam":
            return
        while self._frontier:
            depth = min(record.depth for record in self._frontier.values())
            if self._beam_expanded_by_depth.get(depth, 0) < self.beam_width:
                return
            for state_id, record in tuple(self._frontier.items()):
                if record.depth == depth:
                    del self._frontier[state_id]
                    self._pruned.add(state_id)

    def _record_score(self, record: _StateRecord) -> tuple[float, ...]:
        if self.frontier_mode == "executor_bfs":
            return (0.0,)
        if self.frontier_mode == "local_policy":
            return (record.local_score,)
        if self.frontier_mode == "root_critic":
            return (record.root_score, record.path_score)
        return (record.path_score,)

    def _session_for(self, record: _StateRecord) -> ExecutionSession:
        if record.occurrence.occurrence_id == self._start_session.occurrence.occurrence_id:
            return self._start_session
        return self.backend.bind(
            state=record.state,
            occurrence=record.occurrence,
            species=self.species_registry,
        )

    def _accept(
        self,
        source: _StateRecord,
        session: ExecutionSession,
        proposal: ScoredProposal,
        outcome,
        *,
        policy_rank: int,
    ) -> None:
        target = outcome.target_state
        occurrence = outcome.target_occurrence
        event = outcome.resolved_event
        if target is None or occurrence is None or event is None:
            raise ValueError("accepted step lacks resolved target/event")
        if occurrence.canonical_state_id != target.state_id:
            raise ValueError("executor occurrence canonical state mismatch")
        if event.source_state_id != source.state.state_id:
            raise ValueError("resolved event source canonical state mismatch")
        if event.target_state_id != target.state_id:
            raise ValueError("resolved event target canonical state mismatch")
        if outcome.source.occurrence_id != session.occurrence.occurrence_id:
            raise ValueError("executor step source occurrence mismatch")

        existed = target.state_id in self.network.states
        next_depth = source.depth + 1
        next_score = source.path_score + proposal.logprob
        root_score = source.root_score
        first_action_id = source.first_action_id
        if source.depth == 0:
            first_action_id = proposal.event.event_id
            if self.root_scorer is not None:
                scorer_species = dict(self.species_registry)
                for instance in target.species:
                    if instance.species_id not in scorer_species:
                        scorer_species[instance.species_id] = session.get_species(
                            instance.species_id
                        )
                root_score = float(self.root_scorer.score(
                    source.state, proposal.event, target, scorer_species,
                    policy_logprob=proposal.logprob,
                    policy_rank=policy_rank,
                ))
                if not math.isfinite(root_score):
                    raise ValueError("root scorer returned nonfinite score")
                self.root_score_calls += 1
        cycle = target.state_id in source.path_state_ids
        self._add_state(target, session)
        self.network.add_event(event)
        self.accepted_events += 1
        self.duplicate_successors += int(existed)
        self.cycle_events += int(cycle)
        path_state_ids = source.path_state_ids + (target.state_id,)
        self.accepted_trace.append(AcceptedTrace(
            executor_call=self.executor_calls,
            source_state_id=source.state.state_id,
            target_state_id=target.state_id,
            depth=next_depth,
            first_action_id=first_action_id,
            path_state_ids=path_state_ids,
        ))

        if cycle or target.state_id in self._expanded_set or target.state_id in self._pruned:
            return
        previous = self._records.get(target.state_id)
        candidate = _StateRecord(
            target, occurrence, next_depth, next_score, path_state_ids,
            proposal.logprob, root_score, first_action_id,
        )
        if previous is None or (
            next_depth < previous.depth
            or (
                next_depth == previous.depth
                and self._record_score(candidate) > self._record_score(previous)
            )
        ):
            record = candidate
            self._records[target.state_id] = record
            if next_depth < self.budget.max_depth:
                self._terminal.discard(target.state_id)
                self._frontier[target.state_id] = record
            else:
                self._frontier.pop(target.state_id, None)
                self._terminal.add(target.state_id)

    def _result(self, termination: str) -> PersistentCRNResult:
        signature = tuple(sorted(
            (event.source_state_id, event.event_id, event.target_state_id or "")
            for event in self.network.events.values()
        ))
        return PersistentCRNResult(
            termination=termination,
            core_state_ids=tuple(self._expanded),
            expanded_state_ids=tuple(self._expanded),
            frontier_state_ids=tuple(sorted(self._frontier)),
            terminal_state_ids=tuple(sorted(self._terminal)),
            proposal_model_calls=self.proposal_model_calls,
            executor_calls=self.executor_calls,
            proposed_events=self.proposed_events,
            accepted_events=self.accepted_events,
            rejected_events=self.rejected_events,
            duplicate_successors=self.duplicate_successors,
            cycle_events=self.cycle_events,
            transition_signature=signature,
            root_score_calls=self.root_score_calls,
            accepted_trace=tuple(self.accepted_trace),
            pruned_state_ids=tuple(sorted(self._pruned)),
        )

    def run(self) -> PersistentCRNResult:
        while self._frontier:
            self._trim_beam_frontier()
            if not self._frontier:
                return self._result("beam_frontier_exhausted")
            if len(self._expanded) >= self.budget.max_expanded_states:
                return self._result("expanded_state_budget")
            if self.proposal_model_calls >= self.budget.max_proposal_model_calls:
                return self._result("proposal_model_call_budget")
            if self.executor_calls >= self.budget.max_executor_calls:
                return self._result("executor_call_budget")

            record = self._pop_frontier()
            state_id = record.state.state_id
            if state_id in self._expanded_set:
                raise AssertionError("canonical state selected for second expansion")
            self._expanded.append(state_id)
            self._expanded_set.add(state_id)
            session = self._session_for(record)
            self.proposal_model_calls += 1
            proposals = tuple(self.generator.propose(
                session,
                event_depth=record.depth,
                remaining_budget=self.budget.max_depth - record.depth,
                limit=self.budget.proposals_per_state,
            ))
            if len(proposals) > self.budget.proposals_per_state:
                raise ValueError("generator exceeded proposals_per_state")
            if len({item.event.event_id for item in proposals}) != len(proposals):
                raise ValueError("generator returned duplicate event IDs")
            self.proposed_events += len(proposals)
            accepted_before = self.accepted_events

            for policy_rank, proposal in enumerate(proposals, start=1):
                if not math.isfinite(proposal.logprob):
                    raise ValueError("proposal logprob must be finite")
                if proposal.event.source_state_id != state_id:
                    raise ValueError("proposal source canonical state mismatch")
                if proposal.event.target_state_id is not None:
                    raise ValueError("proposal contains a target before execution")
                if self.executor_calls >= self.budget.max_executor_calls:
                    return self._result("executor_call_budget")
                self.executor_calls += 1
                outcome = session.apply(proposal.event)
                if not outcome.accepted:
                    self.rejected_events += 1
                    continue
                self._accept(
                    record, session, proposal, outcome, policy_rank=policy_rank
                )

            if self.accepted_events == accepted_before:
                self._terminal.add(state_id)

        return self._result("frontier_exhausted")
