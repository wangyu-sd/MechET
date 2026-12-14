"""Pinned A1 action, transition and two-step future targets for A2 training."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping

from .pr15_masked_transition import MaskedTransitionExample, load_pinned_schedule


FUTURE_MANIFEST_SHA256 = "ae0abc7d16851db6b92bd8729d4992f3f445b39fa8a4ab6f0ba3426aaea08ab3"
FUTURE_ROW_FIELDS = frozenset({
    "example_id", "source_tier", "direction", "horizon_local_events",
    "future_h2_eligible", "future_h2_reason", "next_pair_id",
    "future_state_mapped_smiles",
})
NONTERMINAL_REASONS = frozenset({
    "eligible", "first_recorded_mismatch", "intermediate_fragment_change",
    "second_executor_rejected", "second_recorded_mismatch",
})


@dataclass(frozen=True)
class MaskedFutureExample:
    transition: MaskedTransitionExample
    future_h2_mapped_smiles: str | None
    future_h2_reason: str
    next_pair_id: str | None

    @property
    def model_view(self) -> Mapping:
        return self.transition.model_view


def join_future_target(row: MaskedTransitionExample, target: dict) -> MaskedFutureExample:
    if (set(target) != FUTURE_ROW_FIELDS
            or target["example_id"] != row.example_id
            or target["source_tier"] != row.source_tier
            or target["direction"] != row.model_view["direction"]
            or target["horizon_local_events"] != 2
            or type(target["future_h2_eligible"]) is not bool):
        raise ValueError("A2 future row identity or schema mismatch")
    tier = row.source_tier
    reason = target["future_h2_reason"]
    next_id = target["next_pair_id"]
    future = target["future_state_mapped_smiles"]
    eligible = target["future_h2_eligible"]
    if tier in {"pmech_manual", "pmech_combinatorial"}:
        if (reason != "source_has_no_future_evidence" or eligible
                or next_id is not None or future is not None):
            raise ValueError("PMechDB future target or mask violates source evidence")
    elif tier == "flower":
        if reason == "terminal_pair":
            if next_id is not None:
                raise ValueError("A2 terminal pair has a next pair")
        elif reason in NONTERMINAL_REASONS:
            if not isinstance(next_id, str) or not next_id:
                raise ValueError("A2 future next pair missing")
        else:
            raise ValueError("A2 future disposition unknown")
        if reason == "first_recorded_mismatch":
            if row.observed_successor_mapped_smiles is not None:
                raise ValueError("A2 first-step recorded mask mismatch")
        elif reason not in {"terminal_pair"}:
            if row.observed_successor_mapped_smiles is None:
                raise ValueError("A2 future target lacks first-step alignment")
        if (eligible != (reason == "eligible")
                or (eligible and (not isinstance(future, str) or not future))
                or (not eligible and future is not None)):
            raise ValueError("A2 future mask/target disagreement")
    else:
        raise ValueError("A2 unknown future source tier")
    return MaskedFutureExample(row, future, reason, next_id)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pinned_future_schedule(
    prepared_root: Path, transition_root: Path, future_root: Path,
) -> tuple[tuple[MaskedFutureExample, ...], dict[str, int]]:
    """Authenticate the full three-objective schedule and private future mask."""
    future_root = future_root.resolve()
    manifest_path = future_root / "manifest.json"
    if _sha256_file(manifest_path) != FUTURE_MANIFEST_SHA256:
        raise ValueError("A2 future manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text())
    if (manifest["artifact_type"] != "pr15_a1_derived_two_step_future_targets_v1"
            or manifest["rows"] != 32000
            or manifest["future_h2_eligible_rows"] != 10534
            or manifest["pmech_future_supervision"]
            or manifest["model_fit_started"] or manifest["validation_accessed"]
            or manifest["locked_test_accessed"]
            or manifest["learned_future_score_computed"]):
        raise ValueError("A2 future manifest coverage or access mismatch")
    sidecar = (future_root / manifest["file"]).resolve()
    if not sidecar.is_relative_to(future_root):
        raise ValueError("A2 future sidecar escaped artifact root")
    if (sidecar.stat().st_size != manifest["bytes"]
            or _sha256_file(sidecar) != manifest["sha256"]):
        raise ValueError("A2 future sidecar size or SHA-256 mismatch")
    transitions, _ = load_pinned_schedule(prepared_root, transition_root)
    rows = []
    counts = Counter()
    with sidecar.open(encoding="utf-8") as targets:
        for transition, raw in zip(transitions, targets, strict=True):
            row = join_future_target(transition, json.loads(raw))
            rows.append(row)
            counts[f"{transition.source_tier}_{row.future_h2_reason}"] += 1
            if transition.source_tier == "flower" and row.future_h2_reason != "terminal_pair":
                counts["flower_reference_has_next"] += 1
                if row.future_h2_reason != "first_recorded_mismatch":
                    counts["flower_reference_first_aligned"] += 1
    if len(rows) != 32000 or dict(sorted(counts.items())) != manifest["counts"]:
        raise ValueError("A2 future target counts disagree with authenticated artifact")
    return tuple(rows), dict(sorted(counts.items()))
