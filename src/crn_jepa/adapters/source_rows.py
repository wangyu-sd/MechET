"""Source-specific streaming tabular row readers."""

from __future__ import annotations

import csv
from itertools import chain
from pathlib import Path
from typing import Iterator

from .mechanism_common import normalize_header


def _read_raw_rows(
    path: str | Path,
    *,
    delimiter: str | None = None,
):
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        if delimiter is None:
            sample = handle.read(65536)
            handle.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample)
            except csv.Error:
                dialect = csv.excel
            reader = csv.reader(handle, dialect=dialect)
        else:
            reader = csv.reader(handle, delimiter=delimiter)
        yield from reader


def _looks_like_header(row: list[str]) -> bool:
    if any(">>" in value for value in row):
        return False
    tokens = {normalize_header(value) for value in row}
    markers = {
        "smirks",
        "reaction_smirks",
        "arrow_codes",
        "arrow_code",
        "arrows",
        "solvent",
        "temperature",
        "orbital_pair",
        "orbital_pair_classification",
        "smirks_and_arrow_codes",
        "initial_condition",
        "class_3",
        "class_7",
    }
    return bool(tokens & markers)


def _dict_rows_from_values(
    header: list[str], rows: Iterator[list[str]],
) -> Iterator[dict[str, str]]:
    keys = [normalize_header(value) or f"column_{i}" for i, value in enumerate(header)]
    for values in rows:
        yield {
            key: (values[index].strip() if index < len(values) else "")
            for index, key in enumerate(keys)
        }


def _dict_rows(path: str | Path) -> Iterator[dict[str, str]]:
    rows = _read_raw_rows(path)
    try:
        header = next(rows)
    except StopIteration:
        return
    yield from _dict_rows_from_values(header, rows)


def iter_pmechdb_rows(
    path: str | Path,
    *,
    dataset_kind: str,
) -> Iterator[dict[str, str]]:
    # PMechDB's official documentation specifies comma-separated files.
    # The combinatorial preamble can make Sniffer infer carriage returns.
    raw = _read_raw_rows(path, delimiter=",")
    try:
        first = next(raw)
    except StopIteration:
        return
    if _looks_like_header(first):
        yield from _dict_rows_from_values(first, raw)
        return
    if "combinatorial" in dataset_kind.lower() and len(first) == 4:
        second = next(raw, None)
        if second is not None and _looks_like_header(second):
            yield from _dict_rows_from_values(second, raw)
            return
        if second is not None:
            raw = chain((second,), raw)

    def convert(values: list[str]) -> dict[str, str]:
        values = [str(item).strip() for item in values]
        row: dict[str, str] = {}
        if len(values) >= 2 and ">>" in values[0] and "=" in values[1]:
            row["smirks"] = values[0]
            row["arrow_codes"] = values[1]
            rest = values[2:]
        else:
            row["mechanism"] = values[0] if values else ""
            rest = values[1:]

        if "combinatorial" in dataset_kind.lower():
            names = ("solvent", "temperature_k", "snne", "orbital_pair")
        else:
            names = ("orbital_pair", "source", "note")
        for name, value in zip(names, rest):
            row[name] = value
        return row

    yield convert(first)
    for values in raw:
        yield convert(values)


def iter_rmechdb_rows(path: str | Path) -> Iterator[dict[str, str]]:
    raw = _read_raw_rows(path)
    try:
        first = next(raw)
    except StopIteration:
        return
    if _looks_like_header(first):
        yield from _dict_rows(path)
        return

    def convert(values: list[str]) -> dict[str, str]:
        values = [str(item).strip() for item in values]
        names = (
            "smirks",
            "arrow_codes",
            "initial_condition",
            "class_3",
            "class_7",
        )
        return {
            name: (values[index] if index < len(values) else "")
            for index, name in enumerate(names)
        }

    yield convert(first)
    for values in raw:
        yield convert(values)


def iter_proton_transfer_rows(path: str | Path) -> Iterator[dict[str, str]]:
    raw = _read_raw_rows(path)
    try:
        first = next(raw)
    except StopIteration:
        return
    if _looks_like_header(first):
        yield from _dict_rows(path)
        return

    def convert(values: list[str]) -> dict[str, str]:
        values = [str(item).strip() for item in values]
        row: dict[str, str] = {}
        if len(values) >= 2 and ">>" in values[0] and "=" in values[1]:
            row["smirks"] = values[0]
            row["arrow_codes"] = values[1]
            rest = values[2:]
        else:
            row["mechanism"] = values[0] if values else ""
            rest = values[1:]
        for index, value in enumerate(rest):
            row[f"extra_{index}"] = value
        return row

    yield convert(first)
    for values in raw:
        yield convert(values)
