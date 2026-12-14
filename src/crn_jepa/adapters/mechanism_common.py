"""Shared parsing/normalization utilities for elementary mechanism corpora.

The parser is deliberately tolerant about tabular column names but strict about
chemistry. A record is accepted only when mapped reactants/products and arrow
codes can be parsed without guessing hidden mechanism information.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from rdkit import Chem

from ..chemistry.rdkit_backend import (
    diff_state_instances,
    mapped_state_to_records,
    parse_smiles,
)
from ..chemistry.site_codes import container_site_code
from ..data.base import SourceBundle
from ..data.records import MechanismSegment, TrajectoryRecord
from ..ids import stable_hash
from ..schema import (
    Context,
    Domain,
    ElectronEvent,
    ElectronMove,
    EventDirection,
    EvidenceKind,
)


_SMIRKS_RE = re.compile(r"(?P<reaction>\S+>>\S+)")
_ARROW_SUFFIX_RE = re.compile(
    r"(?P<arrows>\d+(?:,\d+)?=\d+(?:,\d+)?"
    r"(?:;\d+(?:,\d+)?=\d+(?:,\d+)?)*)$"
)
_INT_RE = re.compile(r"^-?\d+$")


@dataclass(frozen=True)
class ParsedMechanismRow:
    record_id: str
    smirks: str
    arrow_codes: str
    metadata: Mapping[str, Any]


def normalize_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def normalized_row(row: Mapping[str, Any]) -> dict[str, str]:
    return {
        normalize_header(key): "" if value is None else str(value).strip()
        for key, value in row.items()
        if key is not None
    }


def first_present(row: Mapping[str, str], aliases: Sequence[str]) -> str:
    for alias in aliases:
        value = row.get(normalize_header(alias), "")
        if value:
            return value
    return ""


def split_smirks(value: str) -> tuple[str, str]:
    text = str(value or "").strip()
    if ">>" not in text:
        raise ValueError("reaction SMIRKS must contain >>")
    left, right = text.split(">>", 1)
    if not left or not right:
        raise ValueError("reaction SMIRKS requires non-empty reactants/products")
    parse_smiles(left)
    parse_smiles(right)
    return left, right


def split_combined_mechanism_cell(value: str) -> tuple[str, str]:
    """Split a cell containing a SMIRKS plus arrow codes.

    We identify the arrow-code suffix by grammar instead of splitting on "=",
    because "=" is also a legal SMILES bond symbol.
    """
    text = str(value or "").strip()

    arrow_match = _ARROW_SUFFIX_RE.search(text)
    if arrow_match:
        arrows = arrow_match.group("arrows")
        reaction = text[: arrow_match.start()].rstrip(" \t|,:")
        try:
            split_smirks(reaction)
            return reaction, arrows
        except ValueError:
            pass

    for separator in ("\t", "|"):
        if separator in text:
            left, right = text.rsplit(separator, 1)
            left = left.strip()
            right = right.strip()
            try:
                split_smirks(left)
                if _ARROW_SUFFIX_RE.fullmatch(right):
                    return left, right
            except ValueError:
                pass

    parts = text.rsplit(None, 1)
    if len(parts) == 2 and _ARROW_SUFFIX_RE.fullmatch(parts[1]):
        split_smirks(parts[0])
        return parts[0], parts[1]

    raise ValueError(
        "combined mechanism cell lacks an unambiguous SMIRKS + arrow-code suffix"
    )


def resolve_smirks_and_arrows(
    row: Mapping[str, str],
    *,
    combined_aliases: Sequence[str] = (
        "reaction",
        "mechanism",
        "smirks_and_arrows",
        "smirks_arrow",
        "reaction_arrow",
        "rxn",
    ),
    smirks_aliases: Sequence[str] = (
        "smirks",
        "reaction_smirks",
        "reaction_smiles",
    ),
    arrow_aliases: Sequence[str] = (
        "arrows",
        "arrow",
        "arrow_codes",
        "arrow_code",
        "electron_flow",
        "electron_flow_specification",
    ),
) -> tuple[str, str]:
    smirks = first_present(row, smirks_aliases)
    arrows = first_present(row, arrow_aliases)
    if smirks and arrows:
        split_smirks(smirks)
        return smirks, arrows
    combined = first_present(row, combined_aliases)
    if combined:
        return split_combined_mechanism_cell(combined)
    # Last-resort: inspect values, but accept only one unambiguous candidate.
    candidates = []
    for value in row.values():
        if ">>" in value:
            try:
                candidates.append(split_combined_mechanism_cell(value))
            except ValueError:
                pass
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError("unable to identify unambiguous SMIRKS + arrow-code fields")


def _parse_endpoint(token: str) -> tuple[int, ...]:
    token = str(token).strip()
    if not token:
        raise ValueError("empty arrow endpoint")
    parts = tuple(int(piece.strip()) for piece in token.split(","))
    if not parts or len(parts) > 2:
        raise ValueError(f"unsupported arrow endpoint: {token!r}")
    if any(value <= 0 for value in parts):
        raise ValueError("arrow atom-map indices must be positive")
    return tuple(sorted(parts))


def parse_arrow_codes(
    arrow_codes: str,
    *,
    mapped_reactants: str,
    radical: bool,
) -> tuple[ElectronMove, ...]:
    """Parse DeepRXN arrow codes: endpoint=endpoint;endpoint=endpoint.

    Single-atom sources are interpreted as LP for polar data and ATOM radical
    sources for radical data. Two-atom endpoints are bonds. The raw arrow code
    is retained in metadata for source audit.
    """
    chunks = [
        item.strip()
        for item in re.split(r";+", str(arrow_codes or ""))
        if item.strip()
    ]
    if not chunks:
        raise ValueError("empty arrow-code specification")

    present_maps = {
        int(atom.GetAtomMapNum())
        for atom in parse_smiles(mapped_reactants).GetAtoms()
        if int(atom.GetAtomMapNum()) > 0
    }
    moves: list[ElectronMove] = []
    for raw in chunks:
        if raw.count("=") != 1:
            raise ValueError(f"arrow must contain one '=': {raw!r}")
        source_text, sink_text = raw.split("=", 1)
        source_atoms = _parse_endpoint(source_text)
        sink_atoms = _parse_endpoint(sink_text)
        missing = (set(source_atoms) | set(sink_atoms)) - present_maps
        if missing:
            raise ValueError(
                f"arrow references atom maps absent from reactants: {sorted(missing)}"
            )

        source_kind = (
            "BOND"
            if len(source_atoms) == 2
            else ("ATOM" if radical else "LP")
        )
        sink_kind = "BOND" if len(sink_atoms) == 2 else "ATOM"
        source = {"kind": source_kind, "atoms": list(source_atoms)}
        sink = {"kind": sink_kind, "atoms": list(sink_atoms)}
        moves.append(
            ElectronMove(
                move_type="radical_flow" if radical else "electron_flow",
                source=str(source),
                sink=str(sink),
                electron_delta=1 if radical else 2,
                radical_delta=0,
                source_site_code=container_site_code(mapped_reactants, source),
                sink_site_code=container_site_code(mapped_reactants, sink),
                metadata={"raw_arrow_code": raw},
            )
        )
    return tuple(moves)


def build_elementary_bundle(
    *,
    source_id: str,
    source_version: str,
    record_id: str,
    smirks: str,
    arrow_codes: str,
    split: str,
    context: Context,
    evidence: EvidenceKind,
    event_family: str,
    radical: bool,
    metadata: Mapping[str, Any],
) -> SourceBundle:
    reactants, products = split_smirks(smirks)
    reactant_species, source_state = mapped_state_to_records(
        reactants,
        context=context,
    )
    product_species, target_state = mapped_state_to_records(
        products,
        context=context,
    )
    moves = parse_arrow_codes(
        arrow_codes,
        mapped_reactants=reactants,
        radical=radical,
    )
    consumed, produced = diff_state_instances(source_state, target_state)
    event_id = stable_hash(
        {
            "source_id": source_id,
            "record_id": record_id,
            "source_state_id": source_state.state_id,
            "target_state_id": target_state.state_id,
            "arrow_codes": arrow_codes,
            "event_family": event_family,
        },
        prefix="event",
    )
    event = ElectronEvent(
        event_id=event_id,
        source_state_id=source_state.state_id,
        target_state_id=target_state.state_id,
        consumed_instance_ids=consumed,
        produced_instance_ids=produced,
        moves=moves,
        evidence=evidence,
        source_dataset=source_id,
        source_record_id=record_id,
        event_family=event_family,
        domain=context.domain,
        direction=EventDirection.CHEMICAL_FORWARD,
        metadata={
            **dict(metadata),
            "raw_smirks": smirks,
            "raw_arrow_codes": arrow_codes,
        },
    )
    trajectory = TrajectoryRecord(
        reaction_id=record_id,
        segments=(
            MechanismSegment(
                state_ids=(source_state.state_id, target_state.state_id),
                event_ids=(event_id,),
            ),
        ),
        source_dataset=source_id,
        split=split,
        metadata=dict(metadata),
    )
    species_by_id = {
        item.species_id: item
        for item in tuple(reactant_species) + tuple(product_species)
    }
    return SourceBundle(
        source_id=source_id,
        source_version=source_version,
        record_id=record_id,
        species=tuple(species_by_id.values()),
        states=(source_state, target_state),
        events=(event,),
        trajectory=trajectory,
    )


def sniff_csv(path) -> csv.Dialect:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(65536)
    try:
        return csv.Sniffer().sniff(sample)
    except csv.Error:
        return csv.excel


def iter_csv_rows(path) -> Iterable[dict[str, str]]:
    dialect = sniff_csv(path)
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, dialect=dialect)
        if reader.fieldnames:
            for row in reader:
                yield normalized_row(row)
            return

    # Headerless fallback.
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, dialect=dialect)
        for row in reader:
            yield {f"column_{index}": str(value).strip() for index, value in enumerate(row)}
