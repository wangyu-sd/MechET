"""Unified Stage-2i post-training protocol for Retro-E-Plan.

Provides:
  - `UnifiedCurriculumPool`: multi-domain curriculum loader and wave-weighted sampler
  - `compute_unified_episode_reward`: unified 2e-/1e- + endpoint-only verifiable reward blender
  - `Stage2ProtocolState`: live hot-reloaded protocol state from `coevolution_sync_ack.json`
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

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
        if raw_mode in (ElectronMode.POLAR_2E.value, ElectronMode.UNIFIED_1E_2E.value):
            self.electron_mode = ElectronMode(raw_mode)
        if "anchor_weight" in ack and ack["anchor_weight"] is not None:
            self.anchor_weight = max(0.0, min(1.0, float(ack["anchor_weight"])))
        raw_weights = ack.get("domain_weights")
        if isinstance(raw_weights, Mapping) and raw_weights:
            clean = {str(k): max(0.0, float(v)) for k, v in raw_weights.items()}
            total = sum(clean.values())
            if total > 0:
                self.domain_weights = {k: v / total for k, v in clean.items()}


class UnifiedCurriculumPool:
    """Multi-domain Stage-2i target pool with dynamic wave-level reweighting."""

    def __init__(self, records_by_domain: Mapping[str, Sequence[Dict[str, Any]]]) -> None:
        self.pools: Dict[str, List[Dict[str, Any]]] = {
            dom: list(items) for dom, items in records_by_domain.items() if items
        }

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: Path,
        *,
        stock_smiles: Optional[set[str]] = None,
    ) -> "UnifiedCurriculumPool":
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tgt = _canon(str(row.get("target") or ""))
                if not tgt:
                    continue
                if stock_smiles and tgt in stock_smiles:
                    continue
                row["target"] = tgt
                dom = str(row.get("domain") or "multistep_tree")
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
        active_domains: List[str] = []
        active_weights: List[float] = []
        for dom in sorted(self.pools.keys()):
            w = float(domain_weights.get(dom, 0.0))
            if w > 0.0:
                active_domains.append(dom)
                active_weights.append(w)
        if not active_domains:
            active_domains = sorted(self.pools.keys())
            active_weights = [1.0] * len(active_domains)

        rng = random.Random(seed + round_idx * 7919)
        chosen_domains = rng.choices(active_domains, weights=active_weights, k=total_targets)
        return [rng.choice(self.pools[dom]) for dom in chosen_domains]


def compute_unified_episode_reward(
    *,
    target_record: Mapping[str, Any],
    base_tree_reward: float,
    proposed_precursors: Sequence[str],
    protocol_state: Stage2ProtocolState,
) -> Dict[str, Any]:
    """Blend ReFIT multi-step tree reward with unified 1e-/2e- endpoint-only RL reward.

    - For `multi_step_tree`: returns `base_tree_reward` unchanged.
    - For `elementary_1e_2e` / `endpoint_frontier`: evaluates the model's proposed
      disconnection against experimental ground-truth reactants/product using
      `EndpointOutcomeReward` (exact 1e-/2e- conservation × topology × chiral R/S),
      then smoothly blends with `base_tree_reward` via `protocol_state.anchor_weight`.
    """
    task_type_str = str(target_record.get("task_type") or Stage2TaskType.MULTI_STEP_TREE.value)
    if task_type_str == Stage2TaskType.MULTI_STEP_TREE.value:
        return {
            "total_reward": float(base_tree_reward),
            "endpoint_reward": None,
            "conservation_ok": None,
            "stereo_match": None,
            "task_type": task_type_str,
        }

    gt_reactants = str(target_record.get("reactants_smiles") or "").strip()
    gt_product = str(target_record.get("product_smiles") or target_record.get("target") or "").strip()
    pred_precursors_smi = ".".join(p.strip() for p in proposed_precursors if p and p.strip())

    # If no ground-truth reaction pair or no proposed precursors, fall back gracefully to anchored tree reward
    if not gt_reactants or not gt_product or not pred_precursors_smi:
        return {
            "total_reward": float(base_tree_reward),
            "endpoint_reward": 0.0,
            "conservation_ok": False,
            "stereo_match": False,
            "task_type": task_type_str,
        }

    # Evaluate retrosynthetic disconnection in forward direction: proposed_precursors -> target_product
    scorer = EndpointOutcomeReward(mode=protocol_state.electron_mode, allow_external_set=True)
    # Also check direct match against ground-truth reactants (retrosynthetic endpoint fidelity)
    res_retro = scorer.score(
        state_before=gt_product,
        state_after=pred_precursors_smi,
        target_major_product=gt_reactants.split(".")[0],
    )
    lam = float(protocol_state.anchor_weight)
    blended = (1.0 - lam) * float(res_retro.total_reward) + lam * float(base_tree_reward)
    return {
        "total_reward": round(blended, 4),
        "endpoint_reward": float(res_retro.total_reward),
        "conservation_ok": bool(res_retro.conservation_ok),
        "stereo_match": bool(res_retro.stereo_match),
        "task_type": task_type_str,
    }
