"""Exact first-action windows and target-safe batches for Phase-4 E1."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
import random

from .schema import ElectronEvent


def _key(row: Mapping) -> tuple[str, str, int, int]:
    return (
        str(row["split"]), str(row["reaction_id"]),
        int(row["segment_index"]), int(row["start_index"]),
    )


def prepare_point_windows(
    windows: Iterable[Mapping],
    events: Mapping[str, ElectronEvent],
    *,
    split: str,
) -> tuple[dict, ...]:
    """Keep h1/2 observations only after first-event continuity checks."""
    if split not in {"train", "valid"}:
        raise ValueError("expected train or valid split")
    rows = tuple(windows)
    if any(row["split"] != split for row in rows):
        raise ValueError("window split mismatch")
    immediate = {}
    for row in rows:
        if int(row["horizon"]) == 1:
            key = _key(row)
            target = str(row["target_state_id"])
            if key in immediate and immediate[key] != target:
                raise ValueError("conflicting h1 companion")
            immediate[key] = target
    records = []
    for row in rows:
        horizon = int(row["horizon"])
        if horizon not in (1, 2):
            continue
        event_id = str(row["first_event_id"])
        event = events[event_id]
        root_id = str(row["root_state_id"])
        if event.source_state_id != root_id:
            raise ValueError("first-event source mismatch")
        key = _key(row)
        if key not in immediate:
            raise ValueError("missing h1 companion")
        successor_id = event.target_state_id
        if successor_id is None or successor_id != immediate[key]:
            raise ValueError("first-event immediate successor mismatch")
        records.append({
            "query_id": "|".join((split, str(row["reaction_id"]),
                                  str(row["segment_index"]),
                                  str(row["start_index"]), str(horizon))),
            "split": split,
            "reaction_id": str(row["reaction_id"]),
            "root_state_id": root_id,
            "first_event_id": event_id,
            "immediate_successor_state_id": successor_id,
            "target_state_id": str(row["target_state_id"]),
            "horizon": horizon,
        })
    if len({row["query_id"] for row in records}) != len(records):
        raise ValueError("duplicate point-window query ID")
    return tuple(records)


def target_unique_batches(
    rows: Iterable[Mapping],
    *,
    batch_size: int,
    seed: int,
    epoch: int,
) -> tuple[tuple[dict, ...], ...]:
    """Use each row once while keeping diagonal contrastive labels valid."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    rng = random.Random((seed, epoch).__repr__())
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["target_state_id"])].append(dict(row))
    for group in grouped.values():
        rng.shuffle(group)
    batches = []
    while grouped:
        targets = list(grouped)
        rng.shuffle(targets)
        batch = []
        for target in targets[:batch_size]:
            batch.append(grouped[target].pop())
            if not grouped[target]:
                del grouped[target]
        batches.append(tuple(batch))
    return tuple(batches)
