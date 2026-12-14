"""Goal-isolated scoring and audit helpers for the P4-F0 search pilot."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path

import joblib

from .artifacts import sha256_file
from .persistent_crn import AcceptedTrace
from .scalar_features import first_action_features
from .serialization import read_jsonl


def load_f0_roots(path: Path, *, expected_sha256: str):
    from scripts.phase4.replay_persistent_crn import load_start_cases

    if sha256_file(path) != expected_sha256:
        raise ValueError("F0 root SHA mismatch")
    cases = load_start_cases(path)
    if len(cases) != 32:
        raise ValueError("F0 requires 32 root cases")
    return cases


def load_f0_goals(
    path: Path, *, expected_sha256: str, expected_case_ids: set[str]
) -> dict[str, str]:
    """Open privileged goal IDs only in the post-search evaluator."""
    if sha256_file(path) != expected_sha256:
        raise ValueError("F0 goal SHA mismatch")
    rows = list(read_jsonl(path))
    goals: dict[str, str] = {}
    for row in rows:
        if set(row) != {"case_id", "goal_state_id", "reference_event_id"}:
            raise ValueError("F0 goal row has unexpected fields")
        case_id = row["case_id"]
        if case_id in goals or not isinstance(row["goal_state_id"], str):
            raise ValueError("F0 duplicate or malformed goal case")
        goals[case_id] = row["goal_state_id"]
    if set(goals) != expected_case_ids:
        raise ValueError("F0 root/goal case pairing mismatch")
    return goals


def assert_root_parity(arms: Mapping[str, Mapping]) -> None:
    """Root proposals, accepted successors and shadow scores must match."""
    if not arms:
        raise ValueError("no F0 arms to compare")
    fields = ("root_proposals", "root_outcomes", "root_scores")
    baseline = next(iter(arms.values()))
    for name, arm in arms.items():
        if any(arm[field] != baseline[field] for field in fields):
            raise ValueError(f"F0 root parity failed in {name}")


def stable_critic_probability(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("C0 critic returned invalid probability")
    return round(value, 12)


def score_search_result(
    *,
    start_state_id: str,
    goal_state_id: str,
    accepted_trace: Sequence[AcceptedTrace],
    max_executor_calls: int,
    executor_calls: int | None = None,
) -> dict:
    """Score an already-finished search from executor-derived state IDs."""
    if max_executor_calls != 64:
        raise ValueError("F0 requires the frozen 64 executor-call cap")
    spent_calls = max_executor_calls if executor_calls is None else executor_calls
    if not 0 <= spent_calls <= max_executor_calls:
        raise ValueError("invalid spent executor calls")
    first_success_call = None
    productive_states: set[str] = set()
    accepted_states: set[str] = set()
    last_call = 0
    for item in accepted_trace:
        if not (last_call < item.executor_call <= spent_calls):
            raise ValueError("accepted trace executor calls are not ordered")
        if (
            item.path_state_ids[0] != start_state_id
            or item.path_state_ids[-1] != item.target_state_id
            or item.path_state_ids[-2] != item.source_state_id
            or len(item.path_state_ids) != item.depth + 1
        ):
            raise ValueError("accepted trace path is invalid")
        last_call = item.executor_call
        accepted_states.add(item.target_state_id)
        if item.target_state_id == goal_state_id:
            if first_success_call is None:
                first_success_call = item.executor_call
            productive_states.update(item.path_state_ids)
    curve = {
        str(call): first_success_call is not None and first_success_call <= call
        for call in (16, 32, 48, 64)
    }
    auc = (
        (max_executor_calls - first_success_call + 1) / max_executor_calls
        if first_success_call is not None else 0.0
    )
    accepted_states.discard(start_state_id)
    return {
        "first_success_call": first_success_call,
        "restricted_calls_to_success": first_success_call or max_executor_calls,
        "endpoint_success_at_calls": curve,
        "success_call_auc": auc,
        "productive_unique_states": len(productive_states),
        "productive_states_per_executor_call": (
            len(productive_states) / spent_calls if spent_calls else 0.0
        ),
        "unique_accepted_states": len(accepted_states),
    }


class FrozenC0RootScorer:
    """Score accepted root actions using the SHA-pinned C0 forest only."""

    def __init__(self, model_path: Path, *, expected_sha256: str) -> None:
        if sha256_file(model_path) != expected_sha256:
            raise ValueError("C0 critic SHA mismatch")
        self.model = joblib.load(model_path)
        self.scores: dict[str, float] = {}

    def score(
        self, root, event, successor, species, *, policy_logprob: float,
        policy_rank: int,
    ) -> float:
        features = first_action_features(
            root, event, successor, species,
            policy_logprob=policy_logprob, policy_rank=policy_rank,
        )
        value = stable_critic_probability(
            self.model.predict_proba([features])[0, 1]
        )
        self.scores[event.event_id] = value
        return value
