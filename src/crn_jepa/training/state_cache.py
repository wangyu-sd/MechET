"""Disk-backed cache for deterministic state graph features.

The cache removes RDKit parsing/canonical graph construction from the training
hot path. SQLite is used as a simple, auditable random-access backend; a future
packed tensor implementation can preserve the same get(state_id) interface.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import zlib

from ..chemistry.graph_features import StateGraphFeatures
from ..features import FEATURE_SCHEMA_VERSION


def _encode(item: StateGraphFeatures) -> bytes:
    payload = {
        "state_id": item.state_id,
        "atom_features": item.atom_features,
        "edge_index": item.edge_index,
        "edge_features": item.edge_features,
        "molecule_index": item.molecule_index,
        "domain": item.domain,
        "context_tokens": item.context_tokens,
        "context_numeric": item.context_numeric,
    }
    return zlib.compress(
        json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        level=6,
    )


def _decode(blob: bytes) -> StateGraphFeatures:
    data = json.loads(zlib.decompress(blob).decode("utf-8"))
    return StateGraphFeatures(
        state_id=data["state_id"],
        atom_features=tuple(tuple(row) for row in data["atom_features"]),
        edge_index=tuple(tuple(row) for row in data["edge_index"]),
        edge_features=tuple(tuple(row) for row in data["edge_features"]),
        molecule_index=tuple(data["molecule_index"]),
        domain=data["domain"],
        context_tokens=tuple(data.get("context_tokens") or ()),
        context_numeric=tuple(float(x) for x in data.get("context_numeric") or ()),
    )


class StateFeatureStore:
    def __init__(
        self,
        path: str | Path,
        *,
        readonly: bool = False,
    ) -> None:
        self.path = Path(path)
        self.readonly = readonly
        if readonly:
            uri = f"file:{self.path}?mode=ro"
            self.connection = sqlite3.connect(uri, uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path)
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS state_features (
                    state_id TEXT PRIMARY KEY,
                    payload BLOB NOT NULL
                )
                """
            )
            self.connection.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                ("feature_schema_version", FEATURE_SCHEMA_VERSION),
            )
            self.connection.commit()
        self._check_schema()

    def _check_schema(self) -> None:
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?",
            ("feature_schema_version",),
        ).fetchone()
        if row is None:
            raise ValueError("state feature cache lacks feature schema metadata")
        if row[0] != FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"state feature cache schema mismatch: "
                f"cache={row[0]}, runtime={FEATURE_SCHEMA_VERSION}"
            )

    def set_metadata(self, key: str, value: str) -> None:
        if self.readonly:
            raise RuntimeError("cache is read-only")
        self.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            (str(key), str(value)),
        )

    def metadata(self) -> dict[str, str]:
        return dict(
            self.connection.execute(
                "SELECT key, value FROM metadata ORDER BY key"
            ).fetchall()
        )

    def put(self, item: StateGraphFeatures) -> None:
        if self.readonly:
            raise RuntimeError("cache is read-only")
        self.connection.execute(
            "INSERT OR REPLACE INTO state_features(state_id, payload) VALUES (?, ?)",
            (item.state_id, sqlite3.Binary(_encode(item))),
        )

    def commit(self) -> None:
        if not self.readonly:
            self.connection.commit()

    def __contains__(self, state_id: str) -> bool:
        row = self.connection.execute(
            "SELECT 1 FROM state_features WHERE state_id = ?",
            (state_id,),
        ).fetchone()
        return row is not None

    def get(self, state_id: str) -> StateGraphFeatures:
        row = self.connection.execute(
            "SELECT payload FROM state_features WHERE state_id = ?",
            (state_id,),
        ).fetchone()
        if row is None:
            raise KeyError(state_id)
        return _decode(row[0])

    def count(self) -> int:
        return int(
            self.connection.execute(
                "SELECT COUNT(*) FROM state_features"
            ).fetchone()[0]
        )

    def state_ids(self) -> set[str]:
        """Read cache coverage in one query for large artifact audits."""
        return {
            row[0]
            for row in self.connection.execute(
                "SELECT state_id FROM state_features"
            )
        }

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "StateFeatureStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.commit()
        self.close()
