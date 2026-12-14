"""JSON serialization helpers for CRN-JEPA core records."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from .schema import (
    Context,
    Domain,
    ElectronEvent,
    ElectronMove,
    EventDirection,
    EvidenceKind,
    ReactionState,
    Species,
    SpeciesInstance,
)


def species_to_dict(item: Species) -> dict[str, Any]:
    return asdict(item)


def species_from_dict(data: dict[str, Any]) -> Species:
    return Species(**data)


def context_to_dict(item: Context) -> dict[str, Any]:
    data = asdict(item)
    data["domain"] = item.domain.value
    return data


def context_from_dict(data: dict[str, Any]) -> Context:
    data = dict(data)
    data["domain"] = Domain(data.get("domain", Domain.UNKNOWN.value))
    for key in ("solvent", "catalyst", "additives"):
        data[key] = tuple(data.get(key, ()))
    return Context(**data)


def state_to_dict(item: ReactionState) -> dict[str, Any]:
    return {
        "state_id": item.state_id,
        "species": [asdict(s) for s in item.species],
        "context": context_to_dict(item.context),
        "metadata": dict(item.metadata),
    }


def state_from_dict(data: dict[str, Any]) -> ReactionState:
    return ReactionState(
        state_id=data["state_id"],
        species=tuple(SpeciesInstance(**x) for x in data["species"]),
        context=context_from_dict(data.get("context", {})),
        metadata=data.get("metadata", {}),
    )


def event_to_dict(item: ElectronEvent) -> dict[str, Any]:
    return {
        "event_id": item.event_id,
        "source_state_id": item.source_state_id,
        "target_state_id": item.target_state_id,
        "consumed_instance_ids": list(item.consumed_instance_ids),
        "produced_instance_ids": list(item.produced_instance_ids),
        "moves": [asdict(m) for m in item.moves],
        "evidence": item.evidence.value,
        "source_dataset": item.source_dataset,
        "source_record_id": item.source_record_id,
        "event_family": item.event_family,
        "domain": item.domain.value,
        "direction": item.direction.value,
        "metadata": dict(item.metadata),
    }


def event_from_dict(data: dict[str, Any]) -> ElectronEvent:
    return ElectronEvent(
        event_id=data["event_id"],
        source_state_id=data["source_state_id"],
        target_state_id=data.get("target_state_id"),
        consumed_instance_ids=tuple(data.get("consumed_instance_ids", ())),
        produced_instance_ids=tuple(data.get("produced_instance_ids", ())),
        moves=tuple(ElectronMove(**x) for x in data.get("moves", ())),
        evidence=EvidenceKind(data["evidence"]),
        source_dataset=data["source_dataset"],
        source_record_id=data["source_record_id"],
        event_family=data.get("event_family", "unknown"),
        domain=Domain(data.get("domain", Domain.UNKNOWN.value)),
        direction=EventDirection(
            data.get("direction", EventDirection.DOMAIN_NATIVE.value)
        ),
        metadata=data.get("metadata", {}),
    )


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}") from exc
