"""Frozen, leakage-safe bounded future-set examples for Phase 4 E2b."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import random
from typing import Mapping, Sequence


_VIEW_KEYS = {"event_id", "event_family", "direction", "moves"}
_MOVE_KEYS = {
    "move_type", "electron_delta", "charge_delta", "radical_delta",
    "source_site_code", "sink_site_code",
}


def future_set_key(ids: Sequence[str]) -> str:
    """Hash the canonical ID set, independent of input ordering."""
    distinct = sorted(set(ids))
    if not distinct or len(distinct) != len(ids):
        raise ValueError("future set must be nonempty with unique IDs")
    payload = json.dumps(distinct, separators=(",", ":"), ensure_ascii=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def build_set_rows(
    case_rows: Sequence[Mapping],
    snapshot_rows: Sequence[Mapping],
    *,
    split: str,
) -> tuple[dict, ...]:
    """Derive E2b examples from the paired E2a report and snapshots.

    The predictor-input object is a strict projection. Labels, goals,
    continuation outcomes, and reaction IDs exist only outside that object.
    """
    if split not in {"train", "valid"}:
        raise ValueError("E2b split must be train or valid")
    branch_rows = [
        (case, branch) for case in case_rows for branch in case["branches"]
    ]
    if len(branch_rows) != len(snapshot_rows):
        raise ValueError("report/snapshot branch pairing mismatch")
    seen_queries: set[str] = set()
    records = []
    for (case, branch), snapshot in zip(branch_rows, snapshot_rows):
        event_id = branch["first_event_id"]
        case_id = case["case_id"]
        root_id = case["root_state_id"]
        successor_id = branch["successor_state_id"]
        if (
            snapshot["case_id"] != case_id
            or snapshot["root_state_id"] != root_id
            or snapshot["first_event_id"] != event_id
            or snapshot["successor_state_id"] != successor_id
            or list(snapshot["reachable_state_ids"])
            != list(branch["reachable_state_ids"])
        ):
            raise ValueError("report/snapshot branch pairing mismatch")
        view = snapshot["event_view"]
        if (
            set(view) != _VIEW_KEYS or view["event_id"] != event_id
            or not view["moves"]
            or any(set(move) != _MOVE_KEYS for move in view["moves"])
        ):
            raise ValueError("unsafe or mismatched event view")
        if not branch["proposed_by_policy"] or branch["label"] == "executor_rejected":
            continue
        if successor_id is None:
            continue
        future = sorted(
            set(branch["reachable_state_ids"]) - {successor_id, root_id}
        )
        if not future:
            continue
        query_id = f"{case_id}|{event_id}"
        if query_id in seen_queries:
            raise ValueError("duplicate E2b query ID")
        seen_queries.add(query_id)
        records.append({
            "query_id": query_id,
            "split": split,
            "predictor_input": {
                "root_state_id": root_id,
                "event_view": {
                    "event_id": view["event_id"],
                    "event_family": view["event_family"],
                    "direction": view["direction"],
                    "moves": [dict(move) for move in view["moves"]],
                },
                "horizon": 4,
            },
            "future_state_ids": future,
            "future_set_key": future_set_key(future),
            "audit": {
                "case_id": case_id,
                "reaction_id": case["reaction_id"],
                "root_key": case_id,
                "first_event_id": event_id,
                "first_successor_state_id": successor_id,
            },
        })
    return tuple(records)


def eligible_catalogs(rows: Sequence[Mapping]) -> dict[str, tuple[str, ...]]:
    """Return identical distinct-set catalogs for each eligible root query."""
    by_root: dict[str, list[Mapping]] = defaultdict(list)
    for row in rows:
        by_root[row["audit"]["root_key"]].append(row)
    result = {}
    for root_rows in by_root.values():
        catalog = tuple(sorted({row["future_set_key"] for row in root_rows}))
        if len(catalog) < 2:
            continue
        for row in root_rows:
            if row["query_id"] in result:
                raise ValueError("duplicate E2b query ID")
            result[row["query_id"]] = catalog
    return result


def complete_root_batches(
    rows: Sequence[Mapping], *, roots_per_batch: int, seed: int, epoch: int,
) -> tuple[tuple[Mapping, ...], ...]:
    """Shuffle roots, keeping every branch of each root in the same batch."""
    if roots_per_batch <= 0:
        raise ValueError("roots_per_batch must be positive")
    by_root: dict[str, list[Mapping]] = defaultdict(list)
    for row in rows:
        by_root[row["audit"]["root_key"]].append(row)
    roots = sorted(by_root)
    random.Random(seed + epoch).shuffle(roots)
    return tuple(
        tuple(row for root in roots[start:start + roots_per_batch]
              for row in by_root[root])
        for start in range(0, len(roots), roots_per_batch)
    )
