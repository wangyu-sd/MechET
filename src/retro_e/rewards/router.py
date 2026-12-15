"""Unified Stage-2 Task Reward Router dispatching multi-step trees, 1e/2e elementary steps, and endpoint-only tasks."""
from __future__ import annotations

from enum import Enum
from typing import Any, Mapping

from ..chemistry import ElectronMode
from .endpoint_outcome import EndpointOutcomeReward


class Stage2TaskType(str, Enum):
    """Unified Stage-2 task taxonomy processed by a single RL trainer & Co-Evolution Agent."""

    MULTI_STEP_TREE = "multi_step_tree"
    ELEMENTARY_1E_2E = "elementary_1e_2e"
    ENDPOINT_FRONTIER = "endpoint_frontier"


class TaskRewardRouter:
    """Routes any Stage-2 rollout record to its verifiable physical reward without trainer patches."""

    def __init__(
        self,
        *,
        electron_mode: ElectronMode = ElectronMode.UNIFIED_1E_2E,
        tree_scorer: Any | None = None,
    ) -> None:
        self.electron_mode = electron_mode
        self.tree_scorer = tree_scorer
        self.endpoint_scorer = EndpointOutcomeReward(mode=electron_mode)

    def score_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        task_type = Stage2TaskType(str(record.get("task_type", Stage2TaskType.ENDPOINT_FRONTIER.value)))

        if task_type == Stage2TaskType.MULTI_STEP_TREE:
            if self.tree_scorer is not None:
                return dict(self.tree_scorer(record))
            return {
                "task_type": task_type.value,
                "total_reward": float(record.get("reward", 0.0)),
                "reason": "passthrough_tree_reward",
            }

        # Both ELEMENTARY_1E_2E and ENDPOINT_FRONTIER pass through exact conservation + endpoint verification
        res = self.endpoint_scorer.score(
            state_before=str(record["state_before"]),
            state_after=str(record["state_after"]),
            target_major_product=str(record["target_major_product"]),
            intermediate_states=record.get("intermediate_states") or (),
        )
        return {
            "task_type": task_type.value,
            "total_reward": res.total_reward,
            "conservation_ok": res.conservation_ok,
            "topology_match": res.topology_match,
            "stereo_match": res.stereo_match,
            "stereo_score": res.stereo_score,
            "has_radicals": res.has_radicals,
            "uhf_unpaired_electrons": res.uhf_unpaired_electrons,
            "reason": res.reason,
        }
