"""Unified graph-feature provider with optional disk cache and lazy mappings."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..chemistry.graph_features import StateGraphFeatures, featurize_state
from ..schema import ReactionState, Species
from .state_cache import StateFeatureStore


class _SpeciesLookup(Mapping[str, Species]):
    def __init__(
        self,
        base: Mapping[str, Species],
        overlay: dict[str, Species],
    ) -> None:
        self.base = base
        self.overlay = overlay

    def __getitem__(self, key: str) -> Species:
        if key in self.overlay:
            return self.overlay[key]
        return self.base[key]

    def __iter__(self):
        seen = set(self.overlay)
        yield from self.overlay
        for key in self.base:
            if key not in seen:
                yield key

    def __len__(self) -> int:
        return len(set(self.overlay) | set(self.base))


class GraphProvider:
    """Resolve model-visible state features without forcing eager materialization."""

    def __init__(
        self,
        species: Mapping[str, Species],
        states: Mapping[str, ReactionState],
        *,
        cache_path: str | Path | None = None,
    ) -> None:
        self.base_species = species
        self.states = states
        self.dynamic_species: dict[str, Species] = {}
        self.species = _SpeciesLookup(
            self.base_species,
            self.dynamic_species,
        )
        self.cache = (
            StateFeatureStore(cache_path, readonly=True)
            if cache_path is not None
            else None
        )
        self.memory: dict[str, StateGraphFeatures] = {}

    def add_species(self, item: Species) -> None:
        self.dynamic_species[item.species_id] = item

    def get(self, state_id: str) -> StateGraphFeatures:
        if state_id in self.memory:
            return self.memory[state_id]
        if self.cache is not None and state_id in self.cache:
            return self.cache.get(state_id)
        item = featurize_state(
            self.states[state_id],
            self.species,
        )
        self.memory[state_id] = item
        return item

    def get_state(self, state: ReactionState) -> StateGraphFeatures:
        if state.state_id in self.memory:
            return self.memory[state.state_id]
        if self.cache is not None and state.state_id in self.cache:
            return self.cache.get(state.state_id)
        item = featurize_state(state, self.species)
        self.memory[state.state_id] = item
        return item

    def close(self) -> None:
        if self.cache is not None:
            self.cache.close()

    def __enter__(self) -> "GraphProvider":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
