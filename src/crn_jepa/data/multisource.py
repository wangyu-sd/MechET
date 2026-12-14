"""Streaming source-balanced utilities for Stage-2 multi-source training."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .source_records import iter_source_records


@dataclass(frozen=True)
class SourceStreamSpec:
    source_id: str
    root: Path
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.source_id:
            raise ValueError("source_id must be non-empty")
        if self.weight <= 0:
            raise ValueError("source weight must be positive")


def _validate_specs(specs: tuple[SourceStreamSpec, ...]) -> None:
    if not specs:
        raise ValueError("at least one source stream is required")
    ids = [spec.source_id for spec in specs]
    if len(set(ids)) != len(ids):
        raise ValueError("source_id values must be unique")


def allocate_source_quotas(
    specs: tuple[SourceStreamSpec, ...],
    total_records: int,
) -> dict[str, int]:
    """Convert positive source weights into exact deterministic integer quotas.

    The largest-remainder method preserves the requested total exactly. Ties are
    resolved by declared source order, so allocation is stable across Python
    versions and independent of dictionary ordering.
    """

    _validate_specs(specs)
    if total_records < 0:
        raise ValueError("total_records must be non-negative")
    if total_records == 0:
        return {spec.source_id: 0 for spec in specs}

    total_weight = sum(spec.weight for spec in specs)
    exact = [
        total_records * spec.weight / total_weight
        for spec in specs
    ]
    quotas = [math.floor(value) for value in exact]
    remainder = total_records - sum(quotas)
    ranked = sorted(
        range(len(specs)),
        key=lambda index: (-(exact[index] - quotas[index]), index),
    )
    for index in ranked[:remainder]:
        quotas[index] += 1
    return {
        spec.source_id: quota
        for spec, quota in zip(specs, quotas, strict=True)
    }


class BalancedSourceStream:
    """Legacy weighted interleaver that consumes every finite source once.

    Source weights affect interleaving order only; they do not control final
    exposure after a complete pass. Paper-facing source-balanced experiments
    should use FixedBudgetSourceStream.
    """

    def __init__(
        self,
        specs: tuple[SourceStreamSpec, ...],
        *,
        seed: int = 17,
    ) -> None:
        _validate_specs(specs)
        self.specs = specs
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[dict]:
        iterators = {
            spec.source_id: iter(iter_source_records(spec.root))
            for spec in self.specs
        }
        active = {
            spec.source_id: spec
            for spec in self.specs
        }
        while active:
            ids = tuple(active)
            weights = tuple(active[key].weight for key in ids)
            source_id = self.rng.choices(ids, weights=weights, k=1)[0]
            try:
                row = next(iterators[source_id])
            except StopIteration:
                del active[source_id]
                continue
            yield {
                "mixture_source_id": source_id,
                "record": row,
            }


class FixedBudgetSourceStream:
    """Deterministic finite-budget sampler with exact source exposure.

    Weights are converted to integer quotas before sampling. Selection among
    sources is randomized by remaining quota, which interleaves sources without
    changing final counts.

    The conservative default errors if a source is shorter than its quota.
    Explicit cycle mode deterministically reopens that source and emits a cycle
    index so repeated exposure is visible in the downstream manifest.
    """

    def __init__(
        self,
        specs: tuple[SourceStreamSpec, ...],
        *,
        total_records: int,
        seed: int = 17,
        on_exhaustion: str = "error",
    ) -> None:
        _validate_specs(specs)
        if on_exhaustion not in {"error", "cycle"}:
            raise ValueError("on_exhaustion must be 'error' or 'cycle'")
        self.specs = specs
        self.total_records = total_records
        self.seed = seed
        self.on_exhaustion = on_exhaustion
        self.quotas = allocate_source_quotas(specs, total_records)

    def __iter__(self) -> Iterator[dict]:
        rng = random.Random(self.seed)
        specs_by_id = {
            spec.source_id: spec
            for spec in self.specs
        }
        iterators = {
            spec.source_id: iter(iter_source_records(spec.root))
            for spec in self.specs
        }
        remaining = dict(self.quotas)
        cycle_index = {
            spec.source_id: 0
            for spec in self.specs
        }

        while any(value > 0 for value in remaining.values()):
            ids = tuple(
                source_id
                for source_id in specs_by_id
                if remaining[source_id] > 0
            )
            weights = tuple(remaining[source_id] for source_id in ids)
            source_id = rng.choices(ids, weights=weights, k=1)[0]

            try:
                row = next(iterators[source_id])
            except StopIteration:
                if self.on_exhaustion == "error":
                    emitted = self.quotas[source_id] - remaining[source_id]
                    raise RuntimeError(
                        f"source {source_id!r} exhausted after {emitted} rows "
                        f"before quota {self.quotas[source_id]}"
                    )
                cycle_index[source_id] += 1
                iterator = iter(
                    iter_source_records(specs_by_id[source_id].root)
                )
                iterators[source_id] = iterator
                try:
                    row = next(iterator)
                except StopIteration as exc:
                    raise RuntimeError(
                        f"source {source_id!r} is empty and cannot satisfy "
                        f"quota {self.quotas[source_id]}"
                    ) from exc

            remaining[source_id] -= 1
            yield {
                "mixture_source_id": source_id,
                "mixture_cycle_index": cycle_index[source_id],
                "record": row,
            }
