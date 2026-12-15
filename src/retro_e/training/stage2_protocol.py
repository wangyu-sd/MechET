"""Unified Stage-2i post-training protocol for Retro-E-Plan (v2 Audited).

Fixes all P0/P1 protocol & chemistry bugs:
  1. `UnifiedCurriculumPool`: enforces non-empty `task_id`, samples WITHOUT replacement
     within each domain when `k <= len(pool)` (preventing `ep_conversations` collisions),
     and remaps any weight key absent from `self.pools` cleanly without silent drop.
  2. `compute_unified_episode_reward`: uses open-system `EndpointOutcomeReward.score_precursor_set`
     (structural precursor multiset F1 + symmetry-class R/S + E/Z stereo fidelity), verifies
     conservation strictly on internal pre-strip electron-flow states (never falsely rejecting
     open-system stripped precursors with `-0.25`), honors per-record `allow_external_set` and
     `electron_mode`, and emits an explicit `solved: bool` flag.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from rdkit import Chem, RDLogger

from ..chemistry.electron_substrate import ElectronMode
from ..rewards.endpoint_outcome import EndpointOutcomeReward
from ..rewards.router import Stage2TaskType

RDLogger.DisableLog("rdApp.*")


def _canon(smiles: str) -> Optional[str]:
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


@dataclass
class Stage2ProtocolState:
    """Live Stage-2i control state hot-reloaded from `coevolution_sync_ack.json`."""

    electron_mode: ElectronMode = ElectronMode.UNIFIED_1E_2E
    anchor_weight: float = 0.15
    domain_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "multistep_tree": 0.50,
            "elementary_1e_2e": 0.25,
            "asymmetric_catalysis": 0.15,
            "biocatalysis_and_hard": 0.10,
        }
    )

    def update_from_ack(self, ack: Mapping[str, Any]) -> None:
        raw_mode = ack.get("electron_mode")
        # Sticky/monotonic: once UNIFIED_1E_2E, never silently downgrade to POLAR_2E
        if raw_mode == ElectronMode.UNIFIED_1E_2E.value:
            self.electron_mode = ElectronMode.UNIFIED_1E_2E
        elif raw_mode == ElectronMode.POLAR_2E.value and self.electron_mode is not ElectronMode.UNIFIED_1E_2E:
            self.electron_mode = ElectronMode.POLAR_2E

        if "anchor_weight" in ack and ack["anchor_weight"] is not None:
            self.anchor_weight = max(0.0, min(1.0, float(ack["anchor_weight"])))

        raw_weights = ack.get("domain_weights")
        if isinstance(raw_weights, Mapping) and raw_weights:
            clean = {str(k): max(0.0, float(v)) for k, v in raw_weights.items()}
            total = sum(clean.values())
            if total > 0:
                self.domain_weights = {k: v / total for k, v in clean.items()}


class UnifiedCurriculumPool:
    """Multi-domain Stage-2i target pool with collision-free wave-weighted sampling."""

    def __init__(self, records_by_domain: Mapping[str, Sequence[Dict[str, Any]]]) -> None:
        self.pools: Dict[str, List[Dict[str, Any]]] = {}
        for dom, items in records_by_domain.items():
            clean_items: List[Dict[str, Any]] = []
            for idx, item in enumerate(items):
                rec = dict(item)
                if not rec.get("task_id"):
                    rec["task_id"] = f"{dom}_{idx}"
                clean_items.append(rec)
            if clean_items:
                self.pools[str(dom)] = clean_items

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: Path,
        *,
        stock_smiles: Optional[set[str]] = None,
    ) -> "UnifiedCurriculumPool":
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tgt = _canon(str(row.get("target") or ""))
                if not tgt:
                    continue
                if stock_smiles and tgt in stock_smiles:
                    continue
                dom = str(row.get("domain") or "multistep_tree")
                row["target"] = tgt
                row["domain"] = dom
                row["task_id"] = str(row.get("task_id") or f"{dom}_{idx}")
                buckets.setdefault(dom, []).append(row)
        return cls(buckets)

    @property
    def total_size(self) -> int:
        return sum(len(v) for v in self.pools.values())

    def domain_sizes(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self.pools.items()}

    def sample_round_targets(
        self,
        *,
        round_idx: int,
        total_targets: int,
        domain_weights: Mapping[str, float],
        seed: int = 17,
    ) -> List[Dict[str, Any]]:
        if total_targets <= 0 or not self.pools:
            return []

        # Remap any positive weight for missing domains into active domains so zero mass is dropped
        active_domains = sorted(self.pools.keys())
        raw_w = {dom: max(0.0, float(domain_weights.get(dom, 0.0))) for dom in active_domains}
        missing_mass = sum(
            max(0.0, float(v)) for k, v in domain_weights.items() if k not in self.pools
        )
        if missing_mass > 0.0 and active_domains:
            fallback = "biocatalysis_and_hard" if "biocatalysis_and_hard" in raw_w else active_domains[0]
            raw_w[fallback] += missing_mass

        total_w = sum(raw_w.values())
        if total_w <= 0.0:
            active_weights = [1.0] * len(active_domains)
        else:
            active_weights = [raw_w[d] / total_w for d in active_domains]

        rng = random.Random(seed + round_idx * 7919)
        chosen_domains = rng.choices(active_domains, weights=active_weights, k=total_targets)
        domain_counts = Counter(chosen_domains)

        sampled: List[Dict[str, Any]] = []
        for dom, k in domain_counts.items():
            pool = self.pools[dom]
            if k <= len(pool):
                sampled.extend(rng.sample(pool, k=k))
            else:
                sampled.extend(rng.choices(pool, k=k))
        rng.shuffle(sampled)
        return sampled


def compute_unified_episode_reward(
    *,
    target_record: Mapping[str, Any],
    base_tree_reward: float,
    base_tree_closed: bool = False,
    proposed_precursors: Sequence[str] = (),
    internal_flow_states: Sequence[str] = (),
    protocol_state: Stage2ProtocolState,
) -> Dict[str, Any]:
    """Blend ReFIT multi-step tree reward with open-system 1e-/2e- endpoint-only RL reward."""
    raw_tt = str(target_record.get("task_type") or Stage2TaskType.MULTI_STEP_TREE.value)
    try:
        task_type = Stage2TaskType(raw_tt)
    except ValueError:
        task_type = Stage2TaskType.MULTI_STEP_TREE

    if task_type is Stage2TaskType.MULTI_STEP_TREE:
        return {
            "total_reward": float(base_tree_reward),
            "endpoint_reward": None,
            "conservation_ok": None,
            "stereo_match": None,
            "topology_f1": None,
            "solved": bool(base_tree_closed),
            "task_type": task_type.value,
        }

    gt_reactants = str(target_record.get("reactants_smiles") or "").strip()
    if not gt_reactants or not proposed_precursors:
        return {
            "total_reward": float(base_tree_reward),
            "endpoint_reward": 0.0,
            "conservation_ok": True,
            "stereo_match": False,
            "topology_f1": 0.0,
            "solved": bool(base_tree_closed),
            "task_type": task_type.value,
        }

    # Respect per-record electron_mode (never downgrade UNIFIED_1E_2E) and explicit SET flag
    rec_mode_str = str(target_record.get("electron_mode") or protocol_state.electron_mode.value)
    eff_mode = (
        ElectronMode.UNIFIED_1E_2E
        if (rec_mode_str == ElectronMode.UNIFIED_1E_2E.value or protocol_state.electron_mode is ElectronMode.UNIFIED_1E_2E)
        else ElectronMode.POLAR_2E
    )
    allow_set = bool(target_record.get("allow_external_set", False))

    scorer = EndpointOutcomeReward(mode=eff_mode, allow_external_set=allow_set)
    res = scorer.score_precursor_set(
        predicted_precursors=proposed_precursors,
        target_reactants_smiles=gt_reactants,
        internal_flow_states=internal_flow_states,
    )
    lam = float(protocol_state.anchor_weight)
    blended = (1.0 - lam) * float(res.total_reward) + lam * float(base_tree_reward)
    solved = bool(res.conservation_ok and (res.topology_match or res.topology_f1 >= 0.85))
    return {
        "total_reward": round(blended, 4),
        "endpoint_reward": float(res.total_reward),
        "conservation_ok": bool(res.conservation_ok),
        "stereo_match": bool(res.stereo_match),
        "topology_f1": float(res.topology_f1),
        "solved": solved,
        "task_type": task_type.value,
    }
