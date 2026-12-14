"""Bounded-memory JSONL shard writer with reproducibility manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from ..artifacts import file_record, write_manifest


class ShardedRecordWriter:
    def __init__(
        self,
        root: str | Path,
        *,
        shard_size: int = 100_000,
        prefix: str = "records",
    ) -> None:
        if shard_size < 1:
            raise ValueError("shard_size must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.shard_size = int(shard_size)
        self.prefix = prefix
        self._handle = None
        self._shard_index = -1
        self._rows_in_shard = 0
        self.total_rows = 0
        self.shards: list[dict[str, Any]] = []

    def _open_next(self) -> None:
        if self._handle is not None:
            self._close_current()
        self._shard_index += 1
        path = self.root / f"{self.prefix}-{self._shard_index:05d}.jsonl"
        self._handle = path.open("w", encoding="utf-8")
        self._rows_in_shard = 0

    def _close_current(self) -> None:
        if self._handle is None:
            return
        path = Path(self._handle.name)
        self._handle.close()
        record = file_record(path)
        record["rows"] = self._rows_in_shard
        self.shards.append(record)
        self._handle = None

    def write(self, row: Mapping[str, Any]) -> None:
        if self._handle is None or self._rows_in_shard >= self.shard_size:
            self._open_next()
        self._handle.write(
            json.dumps(dict(row), ensure_ascii=False, sort_keys=True)
        )
        self._handle.write("\n")
        self._rows_in_shard += 1
        self.total_rows += 1

    def close(self) -> None:
        self._close_current()

    def manifest(
        self,
        *,
        metadata: Mapping[str, Any],
        path: str | Path | None = None,
    ) -> Path:
        self.close()
        payload = {
            "schema_version": 1,
            "artifact_type": "crn_jepa_streaming_source_records",
            "rows": self.total_rows,
            "shard_size": self.shard_size,
            "shards": self.shards,
            **dict(metadata),
        }
        destination = (
            Path(path) if path is not None else self.root / "manifest.json"
        )
        return write_manifest(destination, payload)

    def __enter__(self) -> "ShardedRecordWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
