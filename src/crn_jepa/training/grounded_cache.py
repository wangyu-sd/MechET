"""Disk-backed cache for Phase-3 grounded graph/action-space features."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import zlib

from ..grounded_actions import GroundedContainer, GroundedInventory
from ..models.grounded_graph import GroundedGraph


GROUNDING_SCHEMA_VERSION = "crn_jepa_grounded_policy_v1"


class CachedGroundedInventory:
    def __init__(
        self,
        sources: tuple[GroundedContainer, ...],
        sink_map: dict[GroundedContainer, tuple[GroundedContainer, ...]],
    ) -> None:
        self._sources = sources
        self._sink_map = sink_map

    @property
    def sources(self) -> tuple[GroundedContainer, ...]:
        return self._sources

    def compatible_sinks(
        self,
        source: GroundedContainer,
    ) -> tuple[GroundedContainer, ...]:
        return self._sink_map.get(source, ())


def _container_dict(item: GroundedContainer) -> dict:
    return {
        "kind": item.kind,
        "atom_maps": list(item.atom_maps),
    }


def _container_from_dict(item: dict) -> GroundedContainer:
    return GroundedContainer(
        str(item["kind"]),
        tuple(int(x) for x in item["atom_maps"]),
    )


def _encode(
    graph: GroundedGraph,
    inventory: GroundedInventory,
) -> bytes:
    sources = tuple(inventory.sources)
    payload = {
        "graph": {
            "atom_features": graph.atom_features,
            "edge_index": graph.edge_index,
            "edge_features": graph.edge_features,
            "alignment_features": graph.alignment_features,
            "atom_maps": graph.atom_maps,
        },
        "sources": [_container_dict(item) for item in sources],
        "sinks": [
            {
                "source": _container_dict(source),
                "values": [
                    _container_dict(item)
                    for item in inventory.compatible_sinks(source)
                ],
            }
            for source in sources
        ],
    }
    return zlib.compress(
        json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        level=6,
    )


def _decode(blob: bytes) -> tuple[GroundedGraph, CachedGroundedInventory]:
    data = json.loads(zlib.decompress(blob).decode("utf-8"))
    graph_data = data["graph"]
    graph = GroundedGraph(
        atom_features=tuple(
            tuple(int(x) for x in row)
            for row in graph_data["atom_features"]
        ),
        edge_index=tuple(
            tuple(int(x) for x in row)
            for row in graph_data["edge_index"]
        ),
        edge_features=tuple(
            tuple(int(x) for x in row)
            for row in graph_data["edge_features"]
        ),
        alignment_features=tuple(
            tuple(float(x) for x in row)
            for row in graph_data["alignment_features"]
        ),
        atom_maps=tuple(int(x) for x in graph_data["atom_maps"]),
    )
    sources = tuple(_container_from_dict(item) for item in data["sources"])
    sink_map = {}
    for row in data["sinks"]:
        source = _container_from_dict(row["source"])
        sink_map[source] = tuple(
            _container_from_dict(item) for item in row["values"]
        )
    return graph, CachedGroundedInventory(sources, sink_map)


class GroundedFeatureStore:
    def __init__(self, path: str | Path, *, readonly: bool = False) -> None:
        self.path = Path(path)
        self.readonly = readonly
        if readonly:
            self.connection = sqlite3.connect(
                f"file:{self.path}?mode=ro",
                uri=True,
            )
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
                CREATE TABLE IF NOT EXISTS grounded_features (
                    example_id TEXT PRIMARY KEY,
                    payload BLOB NOT NULL
                )
                """
            )
            self.connection.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                ("grounding_schema_version", GROUNDING_SCHEMA_VERSION),
            )
            self.connection.commit()
        self._check_schema()

    def _check_schema(self) -> None:
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?",
            ("grounding_schema_version",),
        ).fetchone()
        if row is None or row[0] != GROUNDING_SCHEMA_VERSION:
            raise ValueError("grounded feature cache schema mismatch")

    def put(
        self,
        example_id: str,
        graph: GroundedGraph,
        inventory: GroundedInventory,
    ) -> None:
        if self.readonly:
            raise RuntimeError("cache is read-only")
        self.connection.execute(
            """
            INSERT OR REPLACE INTO grounded_features(example_id, payload)
            VALUES (?, ?)
            """,
            (str(example_id), sqlite3.Binary(_encode(graph, inventory))),
        )

    def get(
        self,
        example_id: str,
    ) -> tuple[GroundedGraph, CachedGroundedInventory]:
        row = self.connection.execute(
            "SELECT payload FROM grounded_features WHERE example_id = ?",
            (str(example_id),),
        ).fetchone()
        if row is None:
            raise KeyError(example_id)
        return _decode(row[0])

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

    def count(self) -> int:
        return int(
            self.connection.execute(
                "SELECT COUNT(*) FROM grounded_features"
            ).fetchone()[0]
        )

    def commit(self) -> None:
        if not self.readonly:
            self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "GroundedFeatureStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.commit()
        self.close()
