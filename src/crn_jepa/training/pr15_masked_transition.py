"""Strict join of PR15 A1 actions and runtime-qualified transition targets."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping


PREPARED_MANIFEST_SHA256 = "fb6efcfd94eec268ec345da01f0a10e62758c3d76009b5b92ed2ad681e3d09ea"
TRANSITION_MANIFEST_SHA256 = "fe898a12f0f036d3f79133df6f5e60fb06e2b462a88b3b29307332d390170d5d"
VIEW_FIELDS = {"current_mapped_smiles", "direction", "event_depth", "remaining_budget"}
TIERS = {"flower", "pmech_manual", "pmech_combinatorial"}


@dataclass(frozen=True)
class MaskedTransitionExample:
    example_id: str
    source_tier: str
    model_view: Mapping
    gold_moves: tuple[Mapping, ...]
    observed_successor_mapped_smiles: str | None
    executor_successor_mapped_smiles: str


def join_action_target(action: dict, target: dict) -> MaskedTransitionExample:
    if (set(action) != {"example_id", "source_tier", "model_view", "gold_moves"}
            or set(target) != {"example_id", "source_tier",
                               "next_state_mapped_smiles", "recorded_product_alignment",
                               "executor_transition_consistency_eligible",
                               "observed_transition_objective_eligible"}):
        raise ValueError("A1 action or transition row schema mismatch")
    if (action["example_id"] != target["example_id"]
            or action["source_tier"] != target["source_tier"]):
        raise ValueError("A1 action/target identity mismatch")
    view = action["model_view"]
    if (action["source_tier"] not in TIERS or set(view) != VIEW_FIELDS
            or not isinstance(view["current_mapped_smiles"], str)
            or not view["current_mapped_smiles"]
            or not 1 <= len(action["gold_moves"]) <= 6):
        raise ValueError("A1 model view or gold action mismatch")
    aligned = target["recorded_product_alignment"]
    eligible = target["observed_transition_objective_eligible"]
    if (type(aligned) is not bool or type(eligible) is not bool
            or aligned != eligible
            or target["executor_transition_consistency_eligible"] is not True):
        raise ValueError("A1 transition eligibility mismatch")
    successor = target["next_state_mapped_smiles"]
    if not isinstance(successor, str) or not successor:
        raise ValueError("A1 executor successor missing")
    return MaskedTransitionExample(
        example_id=action["example_id"],
        source_tier=action["source_tier"],
        model_view=view,
        gold_moves=tuple(action["gold_moves"]),
        observed_successor_mapped_smiles=successor if aligned else None,
        executor_successor_mapped_smiles=successor,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _private_shard(root: Path, name: str, size: int, digest: str) -> Path:
    root = root.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("A1 private shard escaped its artifact root")
    if path.stat().st_size != size or _sha256_file(path) != digest:
        raise ValueError("A1 private shard size/SHA-256 mismatch")
    return path


def load_pinned_schedule(prepared_root: Path, transition_root: Path,
                         ) -> tuple[tuple[MaskedTransitionExample, ...], dict]:
    """Authenticate both full private shards and enforce the observed-target mask."""
    prepared_root = prepared_root.resolve()
    transition_root = transition_root.resolve()
    prepared_path = prepared_root / "manifest.json"
    transition_path = transition_root / "manifest.json"
    if (_sha256_file(prepared_path) != PREPARED_MANIFEST_SHA256
            or _sha256_file(transition_path) != TRANSITION_MANIFEST_SHA256):
        raise ValueError("A1 manifest SHA-256 mismatch")
    prepared = json.loads(prepared_path.read_text())
    transition = json.loads(transition_path.read_text())
    if (prepared["artifact_type"] != "pr15_a1_derived_candidate_grounded_schedule_v1"
            or transition["artifact_type"]
            != "pr15_a1_derived_candidate_transition_alignment_v1"
            or transition["prepared_manifest_sha256"] != PREPARED_MANIFEST_SHA256
            or transition["prepared_shard_sha256"] != prepared["prepared_sha256"]
            or prepared["model_fit_started"] or transition["model_fit_started"]
            or prepared["locked_test_accessed"] or transition["locked_test_accessed"]
            or transition["rdkit_version"] != "2024.09.6"
            or prepared["prepared_rows"] != 32000
            or transition["rows"] != 32000):
        raise ValueError("A1 source lineage, runtime or denominator mismatch")
    action_path = _private_shard(
        prepared_root, prepared["prepared_file"],
        prepared["prepared_bytes"], prepared["prepared_sha256"])
    target_path = _private_shard(
        transition_root, transition["file"],
        transition["bytes"], transition["sha256"])
    rows = []
    counts = Counter()
    with action_path.open() as actions, target_path.open() as targets:
        for action_raw, target_raw in zip(actions, targets, strict=True):
            row = join_action_target(json.loads(action_raw), json.loads(target_raw))
            rows.append(row)
            counts[row.source_tier] += 1
            if row.observed_successor_mapped_smiles is not None:
                counts["observed_transition_eligible"] += 1
            else:
                counts[f"{row.source_tier}_recorded_mismatch"] += 1
    if (len(rows) != 32000 or len({row.example_id for row in rows}) != 32000
            or counts["flower"] != 16000
            or counts["pmech_manual"] != 8000
            or counts["pmech_combinatorial"] != 8000
            or counts["observed_transition_eligible"] != 31920
            or any(counts[f"{tier}_recorded_mismatch"]
                   != transition["counts"][f"{tier}_recorded_mismatch"]
                   for tier in TIERS)):
        raise ValueError("A1 joined target-mask counts disagree with pinned audit")
    return tuple(rows), dict(counts)
