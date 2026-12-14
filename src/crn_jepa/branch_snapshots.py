"""Auditable, structure-complete bounded branch snapshots for Phase 4 E2a."""

from __future__ import annotations

import re
from typing import Mapping, Sequence

from .branch_audit import BranchAuditRow
from .model_inputs import event_to_view
from .schema import ElectronEvent, ReactionState, Species
from .serialization import species_to_dict, state_to_dict


_ATOM_MAP = re.compile(r":\d+\]")
_SNAPSHOT_KEYS = {
    "case_id", "root_state_id", "first_event_id", "successor_state_id",
    "reachable_state_ids", "event_view", "states", "species",
}
_EVENT_VIEW_KEYS = {"event_id", "event_family", "direction", "moves"}
_MOVE_VIEW_KEYS = {
    "move_type", "electron_delta", "charge_delta", "radical_delta",
    "source_site_code", "sink_site_code",
}
_CONTEXT_KEYS = {
    "domain", "phase", "solvent", "catalyst", "additives",
    "temperature_k", "pressure_pa", "ionization_mode",
    "precursor_adduct", "collision_energy", "instrument_family", "metadata",
}
_STATE_SPECIES_KEYS = {"instance_id", "species_id", "role", "count"}


def _validate_structure(snapshot: Mapping) -> None:
    if set(snapshot) != _SNAPSHOT_KEYS:
        raise ValueError("snapshot contains missing or forbidden fields")
    view = snapshot["event_view"]
    if set(view) != _EVENT_VIEW_KEYS or view["event_id"] != snapshot["first_event_id"]:
        raise ValueError("snapshot event view is invalid or contaminated")
    if not view["moves"] or any(set(move) != _MOVE_VIEW_KEYS for move in view["moves"]):
        raise ValueError("snapshot event view has invalid moves")
    states = snapshot["states"]
    species = snapshot["species"]
    if set(states) != set(snapshot["reachable_state_ids"]):
        raise ValueError("snapshot reachable state membership mismatch")
    if len(states) != len(snapshot["reachable_state_ids"]):
        raise ValueError("snapshot duplicate reachable state ID")
    successor = snapshot["successor_state_id"]
    if successor is not None and successor not in states:
        raise ValueError("snapshot successor absent from reachable states")
    needed_species = set()
    for state_id, state in states.items():
        if set(state) != {"state_id", "species", "context", "metadata"}:
            raise ValueError("snapshot state contains unexpected fields")
        if state["state_id"] != state_id:
            raise ValueError("snapshot state ID mismatch")
        if set(state["context"]) != _CONTEXT_KEYS:
            raise ValueError("snapshot state context contains unexpected fields")
        if state["metadata"] or state["context"].get("metadata"):
            raise ValueError("snapshot state metadata must be empty")
        for item in state["species"]:
            if set(item) != _STATE_SPECIES_KEYS:
                raise ValueError("snapshot state species contains unexpected fields")
            needed_species.add(item["species_id"])
    if set(species) != needed_species:
        raise ValueError("snapshot referenced species mismatch")
    for species_id, item in species.items():
        if set(item) != {
            "species_id", "canonical_smiles", "formal_charge",
            "multiplicity", "isotope_signature", "metadata",
        }:
            raise ValueError("snapshot species contains unexpected fields")
        if item["species_id"] != species_id or item["metadata"]:
            raise ValueError("snapshot species ID or metadata mismatch")
        if _ATOM_MAP.search(item["canonical_smiles"]):
            raise ValueError("snapshot species contains private atom map")


def snapshot_row(
    case_id: str,
    root_state_id: str,
    event: ElectronEvent,
    row: BranchAuditRow,
    states: Mapping[str, ReactionState],
    species: Mapping[str, Species],
) -> dict:
    """Serialize a completed branch without provenance or private handles."""
    if not case_id or not root_state_id:
        raise ValueError("snapshot requires case and root identifiers")
    if event.event_id != row.first_event_id or event.source_state_id != root_state_id:
        raise ValueError("snapshot action/report pairing mismatch")
    if set(states) != set(row.reachable_state_ids):
        raise ValueError("snapshot reachable state membership mismatch")
    captured_states = {}
    for state_id, state in sorted(states.items()):
        if state.state_id != state_id:
            raise ValueError("snapshot state ID mismatch")
        encoded = state_to_dict(state)
        encoded["metadata"] = {}
        encoded["context"]["metadata"] = {}
        captured_states[state_id] = encoded
    captured_species = {}
    for species_id, item in sorted(species.items()):
        if item.species_id != species_id:
            raise ValueError("snapshot species ID mismatch")
        encoded = species_to_dict(item)
        encoded["metadata"] = {}
        captured_species[species_id] = encoded
    snapshot = {
        "case_id": case_id,
        "root_state_id": root_state_id,
        "first_event_id": event.event_id,
        "successor_state_id": row.successor_state_id,
        "reachable_state_ids": list(row.reachable_state_ids),
        "event_view": event_to_view(event).to_dict(),
        "states": captured_states,
        "species": captured_species,
    }
    _validate_structure(snapshot)
    return snapshot


def validate_snapshot_pairing(
    case_rows: Sequence[Mapping],
    feature_rows: Sequence[Mapping],
    snapshot_rows: Sequence[Mapping],
) -> dict[str, int]:
    """Require exact, ordered one-to-one report/feature/snapshot membership."""
    report_rows = [
        (case["case_id"], case["root_state_id"], branch)
        for case in case_rows for branch in case["branches"]
    ]
    report_keys = [(case_id, branch["first_event_id"])
                   for case_id, _, branch in report_rows]
    feature_keys = [(row["case_id"], row["first_event_id"])
                    for row in feature_rows]
    snapshot_keys = [(row["case_id"], row["first_event_id"])
                     for row in snapshot_rows]
    if (report_keys != feature_keys or report_keys != snapshot_keys
            or len(report_keys) != len(set(report_keys))):
        raise ValueError("branch report/feature/snapshot pairing mismatch")
    if len({case["case_id"] for case in case_rows}) != len(case_rows):
        raise ValueError("duplicate case ID in branch report")
    by_case = {case["case_id"]: case for case in case_rows}
    for (case_id, root_state_id, branch), feature, snapshot in zip(
        report_rows, feature_rows, snapshot_rows,
    ):
        if (
            feature.get("reaction_id") != by_case[case_id]["reaction_id"]
            or feature.get("label") != branch["label"]
            or feature.get("executor_accepted")
            != (branch["label"] != "executor_rejected")
            or feature.get("proposed_by_policy") != branch["proposed_by_policy"]
            or feature.get("is_reference") != branch["is_reference"]
        ):
            raise ValueError(f"{case_id}: feature/report branch mismatch")
        _validate_structure(snapshot)
        if snapshot["root_state_id"] != root_state_id:
            raise ValueError(f"{case_id}: snapshot root/report pairing mismatch")
        if (snapshot["successor_state_id"] != branch["successor_state_id"]
                or list(snapshot["reachable_state_ids"])
                != list(branch["reachable_state_ids"])):
            raise ValueError(f"{case_id}: snapshot reachable/report pairing mismatch")
    return {
        "cases": len(case_rows),
        "branches": len(report_rows),
        "accepted": sum(
            branch["label"] != "executor_rejected"
            for _, _, branch in report_rows
        ),
    }
