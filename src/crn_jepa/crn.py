"""In-memory Chemical Reaction Network container."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable, Iterator

from .schema import ElectronEvent, ReactionState, Species


@dataclass(frozen=True)
class PathResult:
    state_ids: tuple[str, ...]
    event_ids: tuple[str, ...]


class ChemicalReactionNetwork:
    """Index species, executable states, and chemical hyperedges.

    Species plus consumed/produced participant lists define the chemistry-level
    hyperedge semantics. Source/target ReactionState IDs provide the executable
    realization used for trajectory and planning benchmarks.
    """

    def __init__(self) -> None:
        self.species: dict[str, Species] = {}
        self.states: dict[str, ReactionState] = {}
        self.events: dict[str, ElectronEvent] = {}
        self._outgoing: dict[str, list[str]] = defaultdict(list)
        self._incoming: dict[str, list[str]] = defaultdict(list)

    def get_species(self, species_id: str) -> Species:
        return self.species[species_id]

    def add_species(self, item: Species) -> None:
        previous = self.species.get(item.species_id)
        if previous is not None and previous != item:
            raise ValueError(f"conflicting species_id: {item.species_id}")
        self.species[item.species_id] = item

    def add_state(self, item: ReactionState) -> None:
        missing = sorted(
            {instance.species_id for instance in item.species}
            - set(self.species)
        )
        if missing:
            raise KeyError(f"state references unknown species: {missing}")
        previous = self.states.get(item.state_id)
        if previous is not None and previous != item:
            raise ValueError(f"conflicting state_id: {item.state_id}")
        self.states[item.state_id] = item

    def add_event(self, item: ElectronEvent) -> None:
        if item.source_state_id not in self.states:
            raise KeyError(f"unknown source state: {item.source_state_id}")
        if item.target_state_id is not None and item.target_state_id not in self.states:
            raise KeyError(f"unknown target state: {item.target_state_id}")
        previous = self.events.get(item.event_id)
        if previous is not None and previous != item:
            raise ValueError(f"conflicting event_id: {item.event_id}")
        if previous is not None:
            return
        self.events[item.event_id] = item
        self._outgoing[item.source_state_id].append(item.event_id)
        if item.target_state_id is not None:
            self._incoming[item.target_state_id].append(item.event_id)

    def outgoing_events(self, state_id: str) -> tuple[ElectronEvent, ...]:
        return tuple(self.events[eid] for eid in self._outgoing.get(state_id, ()))

    def incoming_events(self, state_id: str) -> tuple[ElectronEvent, ...]:
        return tuple(self.events[eid] for eid in self._incoming.get(state_id, ()))

    def successor_states(self, state_id: str) -> tuple[ReactionState, ...]:
        result = []
        for event in self.outgoing_events(state_id):
            if event.target_state_id is not None:
                result.append(self.states[event.target_state_id])
        return tuple(result)

    def consumed_species(self, event_id: str) -> tuple[Species, ...]:
        event = self.events[event_id]
        state = self.states[event.source_state_id]
        by_instance = {item.instance_id: item for item in state.species}
        return tuple(
            self.species[by_instance[iid].species_id]
            for iid in event.consumed_instance_ids
        )

    def produced_species(self, event_id: str) -> tuple[Species, ...]:
        event = self.events[event_id]
        if event.target_state_id is None:
            return ()
        state = self.states[event.target_state_id]
        by_instance = {item.instance_id: item for item in state.species}
        return tuple(
            self.species[by_instance[iid].species_id]
            for iid in event.produced_instance_ids
        )

    def iter_paths(
        self,
        start_state_id: str,
        *,
        max_depth: int,
    ) -> Iterator[PathResult]:
        if start_state_id not in self.states:
            raise KeyError(start_state_id)
        queue = deque([(start_state_id, (start_state_id,), ())])
        while queue:
            current, state_path, event_path = queue.popleft()
            yield PathResult(state_path, event_path)
            if len(event_path) >= max_depth:
                continue
            for event in self.outgoing_events(current):
                target = event.target_state_id
                if target is None:
                    continue
                queue.append(
                    (
                        target,
                        state_path + (target,),
                        event_path + (event.event_id,),
                    )
                )

    def shortest_path(
        self,
        start_state_id: str,
        target_state_id: str,
        *,
        max_depth: int,
    ) -> PathResult | None:
        for path in self.iter_paths(start_state_id, max_depth=max_depth):
            if path.state_ids[-1] == target_state_id:
                return path
        return None

    def validate_references(self) -> list[str]:
        errors: list[str] = []
        for state in self.states.values():
            for instance in state.species:
                if instance.species_id not in self.species:
                    errors.append(
                        f"state {state.state_id} missing species {instance.species_id}"
                    )
        for event in self.events.values():
            if event.source_state_id not in self.states:
                errors.append(
                    f"event {event.event_id} missing source {event.source_state_id}"
                )
            if (
                event.target_state_id is not None
                and event.target_state_id not in self.states
            ):
                errors.append(
                    f"event {event.event_id} missing target {event.target_state_id}"
                )
        return errors

    @classmethod
    def from_records(
        cls,
        species: Iterable[Species],
        states: Iterable[ReactionState],
        events: Iterable[ElectronEvent],
    ) -> "ChemicalReactionNetwork":
        crn = cls()
        for item in species:
            crn.add_species(item)
        for item in states:
            crn.add_state(item)
        for item in events:
            crn.add_event(item)
        return crn
