"""Frozen first-successor local targets for the Phase-4 E3 probe."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from typing import Mapping, Sequence

from .identifiability_controls import _fingerprint
from .schema import ReactionState, Species


def local_change_bits(
    root_fp: Sequence[float], successor_fp: Sequence[float],
) -> tuple[float, ...]:
    """Return gained then lost radius-2 Morgan bits."""
    if len(root_fp) != 256 or len(successor_fp) != 256:
        raise ValueError("local fingerprint width must be 256")
    if any(bit not in (0, 0.0, 1, 1.0)
           for bit in (*root_fp, *successor_fp)):
        raise ValueError("local fingerprints must be binary")
    gained = tuple(float(after > before)
                   for before, after in zip(root_fp, successor_fp))
    lost = tuple(float(before > after)
                 for before, after in zip(root_fp, successor_fp))
    return gained + lost


def local_target_key(target: Sequence[float]) -> str:
    if len(target) != 512 or any(bit not in (0, 0.0, 1, 1.0)
                                 for bit in target):
        raise ValueError("local target must be 512 binary bits")
    return sha256(bytes(int(bit) for bit in target)).hexdigest()


def validate_registry_chemistry(
    normalized: Mapping[str, ReactionState],
    sidecar: Mapping[str, ReactionState],
) -> None:
    """Context metadata may differ; canonical state chemistry may not."""
    for state_id in normalized.keys() & sidecar.keys():
        if normalized[state_id].species != sidecar[state_id].species:
            raise ValueError(f"state {state_id} has conflicting species")


def build_local_target_rows(
    records: Sequence[Mapping],
    root_states: Mapping[str, ReactionState],
    successor_states: Mapping[str, ReactionState],
    species: Mapping[str, Species],
) -> tuple[dict, ...]:
    """Derive one target per E2b query, with no target in model inputs."""
    seen: set[str] = set()
    fingerprints: dict[str, tuple[float, ...]] = {}

    def fingerprint(state_id: str, registry: Mapping[str, ReactionState]):
        if state_id not in fingerprints:
            fingerprints[state_id] = _fingerprint(registry[state_id], species)
        return fingerprints[state_id]

    rows = []
    for record in records:
        query_id = str(record["query_id"])
        if query_id in seen:
            raise ValueError(f"duplicate local query ID: {query_id}")
        seen.add(query_id)
        root_id = str(record["predictor_input"]["root_state_id"])
        successor_id = str(record["audit"]["first_successor_state_id"])
        if root_id not in root_states:
            raise ValueError(f"missing root structure: {root_id}")
        if successor_id not in successor_states:
            raise ValueError(f"missing successor structure: {successor_id}")
        target = local_change_bits(
            fingerprint(root_id, root_states),
            fingerprint(successor_id, successor_states),
        )
        rows.append({
            "query_id": query_id,
            "root_key": str(record["audit"]["root_key"]),
            "local_target_key": local_target_key(target),
            "local_target": list(target),
        })
    return tuple(rows)


def eligible_local_catalogs(rows: Sequence[Mapping]) -> dict[str, tuple[str, ...]]:
    """Same-root catalogs of at least two distinct nonzero local targets."""
    by_root: dict[str, list[Mapping]] = defaultdict(list)
    seen: set[str] = set()
    for row in rows:
        query_id = str(row["query_id"])
        if query_id in seen:
            raise ValueError(f"duplicate local query ID: {query_id}")
        seen.add(query_id)
        target = row["local_target"]
        if row["local_target_key"] != local_target_key(target):
            raise ValueError("local target/key mismatch")
        by_root[str(row["root_key"])].append(row)
    catalogs = {}
    for root_rows in by_root.values():
        nonzero = [row for row in root_rows if any(row["local_target"])]
        catalog = tuple(sorted({row["local_target_key"] for row in nonzero}))
        if len(catalog) < 2:
            continue
        for row in nonzero:
            catalogs[row["query_id"]] = catalog
    return catalogs
