"""Cross-source mechanism signatures and SQLite audit support."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from ..ids import stable_hash


def mechanism_signature(row: Mapping[str, Any]) -> str:
    species = {
        item["species_id"]: item["canonical_smiles"]
        for item in row["species"]
    }
    states = {
        item["state_id"]: item
        for item in row["states"]
    }
    if len(row["events"]) != 1:
        raise ValueError("Stage-2 elementary source record must contain one event")
    event = row["events"][0]
    source_state = states[event["source_state_id"]]
    target_state = states[event["target_state_id"]]
    reactants = sorted(
        species[item["species_id"]]
        for item in source_state["species"]
        for _ in range(int(item.get("count", 1)))
    )
    products = sorted(
        species[item["species_id"]]
        for item in target_state["species"]
        for _ in range(int(item.get("count", 1)))
    )
    moves = sorted(
        (
            move["move_type"],
            int(move.get("electron_delta", 0)),
            int(move.get("charge_delta", 0)),
            int(move.get("radical_delta", 0)),
            move.get("source_site_code"),
            move.get("sink_site_code"),
        )
        for move in event["moves"]
    )
    return stable_hash(
        {
            "reactants": reactants,
            "products": products,
            "moves": moves,
        },
        prefix="mechanism",
        length=32,
    )


class DuplicateAuditDB:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS occurrences (
                signature TEXT NOT NULL,
                source_id TEXT NOT NULL,
                record_id TEXT NOT NULL,
                PRIMARY KEY(signature, source_id, record_id)
            )
            """
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_occ_signature ON occurrences(signature)"
        )

    def add(self, *, signature: str, source_id: str, record_id: str) -> None:
        self.connection.execute(
            "INSERT OR IGNORE INTO occurrences(signature, source_id, record_id) "
            "VALUES (?, ?, ?)",
            (signature, source_id, record_id),
        )

    def commit(self) -> None:
        self.connection.commit()

    def cross_source_count(self) -> int:
        return int(
            self.connection.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT signature
                    FROM occurrences
                    GROUP BY signature
                    HAVING COUNT(DISTINCT source_id) > 1
                )
                """
            ).fetchone()[0]
        )

    def iter_cross_source(self):
        cursor = self.connection.execute(
            """
            SELECT signature, GROUP_CONCAT(DISTINCT source_id)
            FROM occurrences
            GROUP BY signature
            HAVING COUNT(DISTINCT source_id) > 1
            ORDER BY signature
            """
        )
        yield from cursor

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "DuplicateAuditDB":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.commit()
        self.close()
