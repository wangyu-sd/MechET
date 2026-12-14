"""Sealed-test readers and canonical records for PR12 reaction tasks."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator
from zipfile import ZipFile

from crn_jepa.chemistry.rdkit_backend import canonical_unmapped_smiles


@dataclass(frozen=True)
class RawReaction:
    source: str
    split: str
    row_index: int
    reaction_id: str
    reaction_smiles: str


@dataclass(frozen=True)
class NormalizedReaction:
    source: str
    split: str
    row_index: int
    reaction_id: str
    task: str
    input_molecules: tuple[str, ...]
    target_molecules: tuple[str, ...]
    reaction_fingerprint: str


def canonical_side(smiles: str) -> tuple[str, ...]:
    """Canonicalize a molecule multiset without losing repeated components."""
    if not smiles:
        return ()
    components = smiles.split(".")
    if any(not component for component in components):
        raise ValueError("empty reaction component")
    return tuple(sorted(canonical_unmapped_smiles(item) for item in components))


def parse_reaction_smiles(
    raw: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    parts = raw.strip().split(">")
    if len(parts) != 3 or not parts[0] or not parts[2]:
        raise ValueError("reaction must have nonempty reactants and products")
    reactants, reagents, products = map(canonical_side, parts)
    if not reactants or not products:
        raise ValueError("reaction sides cannot be empty")
    return reactants, reagents, products


def _allowed_split(split: str, choices: tuple[str, ...]) -> None:
    if split not in choices:
        raise ValueError(f"split {split!r} is not open for PR12 U0")


def iter_mit_rows(archive: Path, split: str) -> Iterator[RawReaction]:
    """Yield original MIT reactions, discarding the answer-side center field."""
    _allowed_split(split, ("train", "valid"))
    with ZipFile(archive) as source, source.open(f"data/{split}.txt") as stream:
        for index, raw in enumerate(stream, start=1):
            fields = raw.decode("utf-8").strip().split(None, 1)
            if len(fields) != 2 or not fields[1]:
                raise ValueError(f"MIT row {index} lacks reaction-center field")
            yield RawReaction(
                "uspto_mit", split, index, f"mit:{split}:{index}", fields[0],
            )


def iter_openretro_rows(root: Path, split: str) -> Iterator[RawReaction]:
    """Yield raw OpenRetro reaction SMILES, excluding reaction-class hints."""
    _allowed_split(split, ("train", "val"))
    with (root / f"raw_{split}.csv").open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or not {"id", "rxn_smiles"} <= set(rows.fieldnames):
            raise ValueError("OpenRetro raw CSV lacks id or rxn_smiles")
        for index, row in enumerate(rows, start=1):
            reaction_id = row.get("id")
            reaction_smiles = row.get("rxn_smiles")
            if not reaction_id or not reaction_smiles:
                raise ValueError(f"OpenRetro row {index} lacks id or reaction")
            yield RawReaction(
                "uspto_50k", split, index, reaction_id, reaction_smiles,
            )


def normalize_row(row: RawReaction, task: str) -> NormalizedReaction:
    if task not in {"forward", "retro"}:
        raise ValueError("task must be forward or retro")
    reactants, reagents, products = parse_reaction_smiles(row.reaction_smiles)
    fingerprint = sha256(json.dumps(
        [reactants, products], separators=(",", ":"),
    ).encode()).hexdigest()
    if task == "forward":
        inputs, target = tuple(sorted(reactants + reagents)), products
    else:
        inputs, target = products, reactants
    return NormalizedReaction(
        row.source, row.split, row.row_index, row.reaction_id,
        task, inputs, target, fingerprint,
    )
