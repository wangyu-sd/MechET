"""Stable identifiers used across CRN-JEPA artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any


def _normalize(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): _normalize(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, tuple):
        return [_normalize(v) for v in value]
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, set):
        return sorted((_normalize(v) for v in value), key=repr)
    if hasattr(value, "__dataclass_fields__"):
        return {
            name: _normalize(getattr(value, name))
            for name in value.__dataclass_fields__
        }
    return value


def canonical_json(value: Any) -> str:
    """Serialize supported objects deterministically for hashing/manifests."""
    return json.dumps(
        _normalize(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def stable_hash(value: Any, *, prefix: str = "", length: int = 20) -> str:
    """Return a compact content hash.

    The prefix is semantic metadata such as species, state, event, or record.
    IDs are content-addressed and must not depend on transient atom-map handles.
    """
    if length < 8:
        raise ValueError("length must be >= 8")
    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    token = digest[:length]
    return f"{prefix}:{token}" if prefix else token


def stable_multiset_hash(
    values: Sequence[str],
    *,
    context: Any | None = None,
    prefix: str = "state",
) -> str:
    """Hash an order-invariant multiset while preserving multiplicity."""
    payload = {
        "members": sorted(str(v) for v in values),
        "context": _normalize(context),
    }
    return stable_hash(payload, prefix=prefix)
