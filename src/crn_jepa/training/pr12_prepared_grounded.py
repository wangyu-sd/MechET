"""SHA-verified, source-neutral first-step data for PR12 R1-P1c."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable, Sequence

from ..grounded_actions import (
    GroundedMove, MechETGroundedInventory, canonicalize_lp_atom_move,
)
from ..models.directional_grounded_event_policy import (
    DirectionalGroundedElectronFlowPolicy,
)
from ..models.grounded_event_policy import teacher_forced_event_loss
from ..models.grounded_graph import build_grounded_graph
from .multisource_grounded import SourceNeutralGroundedExample


_VIEW_FIELDS = frozenset({
    "current_mapped_smiles", "direction", "event_depth", "remaining_budget",
})
_ROW_FIELDS = frozenset({
    "example_id", "source_family", "model_view", "gold_moves",
})
_SOURCE_DIRECTIONS = {
    "flower": "retrosynthetic_inverse",
    "pmech_manual": "chemical_forward",
}
PINNED_PREPARED_MANIFEST_SHA256 = (
    "785dc75dec9c6ae9d3f977b2568756d146b55b7e9cb4a8e0360b09bf2f22515f"
)
FROZEN_SOURCE_COUNTS = {"flower": 1024, "pmech_manual": 512}
FROZEN_ARM_COUNTS = {
    "flower_only": {"flower": 1024},
    "mixed_pretrained": {"flower": 512, "pmech_manual": 512},
    "mixed_scratch": {"flower": 512, "pmech_manual": 512},
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _private_path(repo_root: Path, name: str) -> Path:
    path = (repo_root / name).resolve()
    if not path.is_relative_to((repo_root / "outputs").resolve()):
        raise ValueError("prepared private artifact must remain under outputs")
    return path


def load_prepared_sources(
    result_path: Path, training_protocol_path: Path, repo_root: Path,
) -> tuple[dict, dict[str, tuple[SourceNeutralGroundedExample, ...]]]:
    """Read every pinned private row and reject extra model-visible fields."""
    protocol = json.loads(training_protocol_path.read_text())
    result = json.loads(result_path.read_text())
    if any(result[key] for key in (
        "model_fit_authorized", "validation_accessed",
        "proton_probe_accessed", "locked_test_accessed",
    )):
        raise ValueError("prepared result includes excluded data or authorizes a fit")
    if result["private_manifest_sha256"] != PINNED_PREPARED_MANIFEST_SHA256:
        raise ValueError("frozen prepared manifest SHA-256 mismatch")
    if {source: result[f"{source}_prepared_rows"] for source in FROZEN_SOURCE_COUNTS} != FROZEN_SOURCE_COUNTS:
        raise ValueError("frozen source denominator mismatch")
    manifest_path = _private_path(repo_root, result["private_manifest"])
    if _sha256_file(manifest_path) != result["private_manifest_sha256"]:
        raise ValueError("prepared manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text())
    fields = protocol["observation_contract"]["fields"]
    if (manifest["training_protocol_sha256"] != _sha256_file(training_protocol_path)
            or len(fields) != len(_VIEW_FIELDS) or set(fields) != _VIEW_FIELDS
            or manifest["model_view_fields"] != fields
            or manifest["first_step_remaining_budget"]
            != protocol["first_step_remaining_budget"]
            or manifest["max_event_moves"]
            != protocol["smoke_optimization_contract"]["max_event_moves"]
            or manifest["model_initialized"] or manifest["optimizer_updates"] != 0
            or manifest["validation_accessed"]
            or manifest["proton_probe_accessed"]
            or manifest["locked_test_accessed"]):
        raise ValueError("prepared manifest protocol or no-fit gate mismatch")
    if (set(manifest["source_shards"]) != set(_SOURCE_DIRECTIONS)
            or manifest["arm_source_counts"] != FROZEN_ARM_COUNTS
            or set(manifest["arm_order_sha256"]) != set(FROZEN_ARM_COUNTS)):
        raise ValueError("prepared source set mismatch")

    sources = {}
    for source, pin in manifest["source_shards"].items():
        path = _private_path(repo_root, pin["path"])
        if path.stat().st_size != pin["bytes"] or _sha256_file(path) != pin["sha256"]:
            raise ValueError(f"prepared {source} shard size/SHA-256 mismatch")
        examples = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                view = row["model_view"]
                if (set(row) != _ROW_FIELDS or set(view) != _VIEW_FIELDS
                        or row["source_family"] != source
                        or view["direction"] != _SOURCE_DIRECTIONS[source]
                        or view["event_depth"] != 0
                        or view["remaining_budget"]
                        != manifest["first_step_remaining_budget"]
                        or not 1 <= len(row["gold_moves"]) <= manifest["max_event_moves"]):
                    raise ValueError("prepared model view, source, or gold schema mismatch")
                moves = tuple(GroundedMove.from_raw(move) for move in row["gold_moves"])
                if any(canonicalize_lp_atom_move(move) != move for move in moves):
                    raise ValueError("prepared gold labels are not canonical")
                examples.append(SourceNeutralGroundedExample(
                    example_id=row["example_id"],
                    source_family=source,
                    direction=view["direction"],
                    current_mapped_smiles=view["current_mapped_smiles"],
                    raw_moves=tuple(row["gold_moves"]),
                    event_depth=view["event_depth"],
                    remaining_budget=view["remaining_budget"],
                ))
        if (len(examples) != pin["rows"]
                or len(examples) != FROZEN_SOURCE_COUNTS[source]
                or len({item.example_id for item in examples}) != len(examples)):
            raise ValueError("frozen source denominator or prepared ID mismatch")
        sources[source] = tuple(examples)
    return manifest, sources


def load_prepared_arm(
    arm_name: str,
    items: Iterable[dict],
    result_path: Path,
    training_protocol_path: Path,
    repo_root: Path,
) -> tuple[SourceNeutralGroundedExample, ...]:
    """Join a named frozen arm using its verified manifest pins."""
    if arm_name not in FROZEN_ARM_COUNTS:
        raise ValueError("unknown frozen PR12 arm")
    manifest, sources = load_prepared_sources(
        result_path, training_protocol_path, repo_root,
    )
    expected_order_sha256 = manifest["arm_order_sha256"][arm_name]
    expected_counts = FROZEN_ARM_COUNTS[arm_name]
    by_id = {
        source: {example.example_id: example for example in rows}
        for source, rows in sources.items()
    }
    if any(len(by_id[source]) != len(rows) for source, rows in sources.items()):
        raise ValueError("duplicate prepared example ID")
    order_digest = hashlib.sha256()
    counts: Counter[str] = Counter()
    seen = set()
    ordered = []
    for item in items:
        source = item["mixture_source_id"]
        cycle = item["mixture_cycle_index"]
        record = item["record"]
        record_id = record["record_id"]
        example = by_id.get(source, {}).get(record_id)
        if example is None:
            raise ValueError("frozen arm missing prepared example")
        if cycle != 0 or (source, record_id) in seen:
            raise ValueError("frozen arm repeated prepared example")
        seen.add((source, record_id))
        original_sha = hashlib.sha256(
            json.dumps(record, sort_keys=True).encode()
        ).hexdigest()
        order_digest.update(f"{source}:{cycle}:{original_sha}\n".encode())
        counts[source] += 1
        ordered.append(example)
    if order_digest.hexdigest() != expected_order_sha256:
        raise ValueError("frozen arm order SHA-256 mismatch")
    if dict(counts) != expected_counts:
        raise ValueError("frozen arm source counts mismatch")
    return tuple(ordered)


def move_order_rng(seed: int, epoch: int, example_index: int) -> random.Random:
    """Give each exposure a stable unordered-event permutation stream."""
    if epoch < 0 or example_index < 0:
        raise ValueError("epoch and example index must be nonnegative")
    digest = hashlib.sha256(
        f"pr12-r1-p1c-move-order:{seed}:{epoch}:{example_index}".encode()
    ).digest()
    return random.Random(int.from_bytes(digest, "big"))


def prepared_event_loss(
    model: DirectionalGroundedElectronFlowPolicy,
    example: SourceNeutralGroundedExample,
    *, seed: int, epoch: int, example_index: int,
):
    """Teacher-force canonical gold while encoding only current observation."""
    if not isinstance(model, DirectionalGroundedElectronFlowPolicy):
        raise TypeError("PR12 first-step loss requires a direction-aware policy")
    if len(example.raw_moves) > model.max_event_moves:
        raise ValueError("prepared gold event exceeds decoder move capacity")
    view = example.model_view()
    current = view["current_mapped_smiles"]
    graph = build_grounded_graph(current, None)
    inventory = MechETGroundedInventory(current)
    return teacher_forced_event_loss(
        model, graph, inventory, example.raw_moves,
        event_depth=view["event_depth"],
        remaining_budget=view["remaining_budget"],
        direction=view["direction"],
        rng=move_order_rng(seed, epoch, example_index),
        marginal_source_loss=False,
    )
