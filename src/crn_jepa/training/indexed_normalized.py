"""Disk index over normalized CRN-JEPA JSONL artifacts.

JSONL remains the human-auditable source of truth. SQLite stores only byte
offsets and source hashes so full-scale training can load records lazily.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
import json
from pathlib import Path
import sqlite3
from typing import Callable, Generic, TypeVar

from ..artifacts import sha256_file
from ..data.records import MechanismSegment, TrajectoryRecord
from ..execution import ExecutionOccurrence
from ..schema import ElectronEvent, ReactionState, Species
from ..serialization import event_from_dict, species_from_dict, state_from_dict


T = TypeVar("T")


_KIND_SPECS = {
    "species": ("species.jsonl", "species_id"),
    "states": ("states.jsonl", "state_id"),
    "events": ("events.jsonl", "event_id"),
    "occurrences": ("occurrences.jsonl", "occurrence_id"),
    "trajectories": ("trajectories.jsonl", "reaction_id"),
}


def _trajectory_from_dict(data: dict) -> TrajectoryRecord:
    return TrajectoryRecord(
        reaction_id=data["reaction_id"],
        segments=tuple(
            MechanismSegment(
                state_ids=tuple(segment["state_ids"]),
                event_ids=tuple(segment["event_ids"]),
                occurrence_ids=tuple(segment.get("occurrence_ids") or ()),
            )
            for segment in data["segments"]
        ),
        source_dataset=data["source_dataset"],
        split=data["split"],
        metadata=data.get("metadata"),
    )


def _occurrence_from_dict(data: dict) -> ExecutionOccurrence:
    return ExecutionOccurrence(
        occurrence_id=data["occurrence_id"],
        canonical_state_id=data["canonical_state_id"],
        backend=data["backend"],
        source_dataset=data["source_dataset"],
        source_record_id=data["source_record_id"],
        private_payload=data.get("private_payload", {}),
        metadata=data.get("metadata", {}),
    )


_DECODERS = {
    "species": species_from_dict,
    "states": state_from_dict,
    "events": event_from_dict,
    "occurrences": _occurrence_from_dict,
    "trajectories": _trajectory_from_dict,
}


def build_normalized_index(
    split_dir: str | Path,
    output: str | Path,
    *,
    commit_every: int = 10000,
) -> dict:
    split_dir = Path(split_dir)
    output = Path(output)
    if commit_every < 1:
        raise ValueError("commit_every must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    connection = sqlite3.connect(output)
    try:
        connection.executescript(
            """
            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE records (
                kind TEXT NOT NULL,
                record_key TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                byte_offset INTEGER NOT NULL,
                byte_length INTEGER NOT NULL,
                PRIMARY KEY(kind, record_key)
            );
            CREATE UNIQUE INDEX records_kind_ordinal
                ON records(kind, ordinal);
            """
        )

        total = 0
        counts = {}
        for kind, (filename, key_field) in _KIND_SPECS.items():
            path = split_dir / filename
            if not path.exists():
                if kind == "occurrences":
                    counts[kind] = 0
                    continue
                raise FileNotFoundError(path)

            ordinal = 0
            with path.open("rb") as handle:
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    key = str(row[key_field])
                    connection.execute(
                        """
                        INSERT INTO records(
                            kind, record_key, ordinal, byte_offset, byte_length
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (kind, key, ordinal, offset, len(line)),
                    )
                    ordinal += 1
                    total += 1
                    if total % commit_every == 0:
                        connection.commit()

            counts[kind] = ordinal
            connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                (f"{kind}.filename", filename),
            )
            connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                (f"{kind}.sha256", sha256_file(path)),
            )
            connection.execute(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                (f"{kind}.rows", str(ordinal)),
            )

        manifest_path = split_dir.parent / "manifest.json"
        connection.execute(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            ("split_dir", str(split_dir)),
        )
        connection.execute(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            (
                "normalized_manifest_sha256",
                sha256_file(manifest_path) if manifest_path.exists() else "",
            ),
        )
        connection.commit()
    finally:
        connection.close()

    return {
        "split_dir": str(split_dir),
        "index": str(output),
        "counts": counts,
        "sha256": sha256_file(output),
    }


class _IndexedMapping(Mapping[str, T], Generic[T]):
    def __init__(
        self,
        store: "IndexedNormalizedSplit",
        kind: str,
        decoder: Callable[[dict], T],
        *,
        cache_size: int = 0,
    ) -> None:
        self.store = store
        self.kind = kind
        self.decoder = decoder
        self.cache_size = max(0, int(cache_size))
        self.cache: OrderedDict[str, T] = OrderedDict()

    def __getitem__(self, key: str) -> T:
        key = str(key)
        if key in self.cache:
            value = self.cache.pop(key)
            self.cache[key] = value
            return value
        value = self.decoder(self.store._read(self.kind, key))
        if self.cache_size:
            self.cache[key] = value
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return value

    def __iter__(self) -> Iterator[str]:
        rows = self.store.connection.execute(
            """
            SELECT record_key FROM records
            WHERE kind = ?
            ORDER BY ordinal
            """,
            (self.kind,),
        )
        for row in rows:
            yield str(row[0])

    def __len__(self) -> int:
        return self.store.count(self.kind)


class _IndexedTrajectories(Sequence[TrajectoryRecord]):
    def __init__(self, store: "IndexedNormalizedSplit") -> None:
        self.store = store

    def __len__(self) -> int:
        return self.store.count("trajectories")

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return tuple(self[i] for i in range(start, stop, step))
        if index < 0:
            index += len(self)
        row = self.store.connection.execute(
            """
            SELECT record_key FROM records
            WHERE kind = ? AND ordinal = ?
            """,
            ("trajectories", int(index)),
        ).fetchone()
        if row is None:
            raise IndexError(index)
        return _trajectory_from_dict(
            self.store._read("trajectories", str(row[0]))
        )

    def __iter__(self) -> Iterator[TrajectoryRecord]:
        rows = self.store.connection.execute(
            """
            SELECT record_key FROM records
            WHERE kind = ?
            ORDER BY ordinal
            """,
            ("trajectories",),
        )
        for row in rows:
            yield _trajectory_from_dict(
                self.store._read("trajectories", str(row[0]))
            )


class IndexedNormalizedSplit:
    """Lazy normalized split compatible with the eager NormalizedSplit fields."""

    def __init__(
        self,
        split_dir: str | Path,
        index_path: str | Path,
        *,
        validate_hashes: bool = False,
        event_cache_size: int = 50000,
        state_cache_size: int = 2048,
        species_cache_size: int = 4096,
        occurrence_cache_size: int = 4096,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.index_path = Path(index_path)
        uri = f"file:{self.index_path}?mode=ro"
        self.connection = sqlite3.connect(uri, uri=True)
        self._handles = {}
        self._metadata = dict(
            self.connection.execute(
                "SELECT key, value FROM metadata ORDER BY key"
            ).fetchall()
        )

        if validate_hashes:
            self.validate_sources()

        manifest_path = self.split_dir.parent / "manifest.json"
        self.feature_schema_version = None
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            self.feature_schema_version = manifest.get(
                "feature_schema_version"
            )

        self.species: Mapping[str, Species] = _IndexedMapping(
            self,
            "species",
            species_from_dict,
            cache_size=species_cache_size,
        )
        self.states: Mapping[str, ReactionState] = _IndexedMapping(
            self,
            "states",
            state_from_dict,
            cache_size=state_cache_size,
        )
        self.events: Mapping[str, ElectronEvent] = _IndexedMapping(
            self,
            "events",
            event_from_dict,
            cache_size=event_cache_size,
        )
        self.occurrences: Mapping[str, ExecutionOccurrence] = _IndexedMapping(
            self,
            "occurrences",
            _occurrence_from_dict,
            cache_size=occurrence_cache_size,
        )
        self.trajectories: Sequence[TrajectoryRecord] = _IndexedTrajectories(
            self
        )

    def count(self, kind: str) -> int:
        value = self._metadata.get(f"{kind}.rows")
        return int(value or 0)

    def _handle(self, kind: str):
        if kind in self._handles:
            return self._handles[kind]
        filename = self._metadata.get(f"{kind}.filename")
        if not filename:
            raise KeyError(f"indexed kind unavailable: {kind}")
        handle = (self.split_dir / filename).open("rb")
        self._handles[kind] = handle
        return handle

    def _read(self, kind: str, key: str) -> dict:
        row = self.connection.execute(
            """
            SELECT byte_offset, byte_length FROM records
            WHERE kind = ? AND record_key = ?
            """,
            (kind, key),
        ).fetchone()
        if row is None:
            raise KeyError(key)
        offset, length = int(row[0]), int(row[1])
        handle = self._handle(kind)
        handle.seek(offset)
        payload = handle.read(length)
        return json.loads(payload)

    def validate_sources(self) -> None:
        for kind, (filename, _) in _KIND_SPECS.items():
            expected = self._metadata.get(f"{kind}.sha256")
            if expected is None:
                if kind == "occurrences":
                    continue
                raise ValueError(f"index lacks source hash for {kind}")
            actual = sha256_file(self.split_dir / filename)
            if actual != expected:
                raise ValueError(
                    f"indexed source mismatch for {kind}: "
                    f"expected={expected}, actual={actual}"
                )

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        self.connection.close()

    def __enter__(self) -> "IndexedNormalizedSplit":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
