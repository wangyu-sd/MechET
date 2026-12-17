#!/usr/bin/env python3
"""4-GPU DDP Final Zero-Leakage Inter-Generational Evaluation for Fig 5.

Evaluates 4 generational checkpoints apples-to-apples on:
  1. Strictly InChIKey-14 zero-leakage heldout_frontier_test.jsonl (n = 1,228):
     - stage2h_v8_r72 (previous 2e- generation)
     - frontier_sft_best (SFT warmup baseline)
     - stage2i_v5_r64 (mid-RL co-evolved checkpoint)
     - stage2i_v5_r128 (final 128-round co-evolved checkpoint)
  2. All 99 unsolved FDA physics-boundary drugs (stage2h_v8_r72 vs stage2i_v5_r128):
     - Evaluates chemically valid, non-trivial, molecularly simplified, atom-plausible
       first-step disconnections (including 1e- radical, asymmetric, and biocatalytic steps).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist
from peft import PeftModel
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from transformers import AutoModelForCausalLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src")

from retro_e.chemistry.event_space import ElectronMode
from retro_e.rewards.endpoint_outcome import EndpointOutcomeReward
from retro_e.search.endpoint_rollout import rollout_endpoint_batch

BASE_MODEL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_compact_sft_v4_8h20_20261129_01/merged_best_bf16")
HELDOUT_JSONL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261216_v4_split/heldout_frontier_test.jsonl")
RL_CURR_JSONL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261216_v4_split/rl_train_curriculum_v4.jsonl")
OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/stage2i_v5_final_4domain_eval_20261217")

ARMS = [
    ("stage2h_v8_r72", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2h_sync_coevolution_v8_4h20_20261213_01/round-000072")),
    ("frontier_sft_best", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_retro_e_frontier_sft_warmup_4h20_20261216_01/best_lora")),
    ("stage2i_v5_r64", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_retro_e_stage2i_v5_4h20_20261216_01/round-000064")),
    ("stage2i_v5_r128", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_retro_e_stage2i_v5_4h20_20261216_01/round-000128")),
]


def _agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(items))
    return {
        "n": len(items),
        "exact_solve_pct": round(100.0 * sum(1 for x in items if x["solved"]) / n, 2),
        "topo_exact_pct": round(100.0 * sum(1 for x in items if x["topo_exact"]) / n, 2),
        "stereo_gap_pct": round(100.0 * sum(1 for x in items if x["topo_exact"] and not x["solved"]) / n, 2),
        "mean_f1": round(sum(x["f1"] for x in items) / n, 4),
        "mean_reward": round(sum(x["reward"] for x in items) / n, 4),
    }


def _audit_fda99_step(target_smi: str, precs: List[str]) -> Dict[str, Any]:
    tmol = Chem.MolFromSmiles(target_smi)
    if tmol is None or not precs:
        return {"valid": False, "simplified": False, "n_precs": 0, "has_radical": False, "preserves_chiral": False, "mass_ratio": 0.0}
    pmols = []
    for s in precs:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return {"valid": False, "simplified": False, "n_precs": len(precs), "has_radical": False, "preserves_chiral": False, "mass_ratio": 0.0}
        pmols.append(m)
    t_can = Chem.MolToSmiles(tmol, isomericSmiles=True, canonical=True)
    p_cans = [Chem.MolToSmiles(m, isomericSmiles=True, canonical=True) for m in pmols]
    if t_can in p_cans:
        return {"valid": True, "simplified": False, "n_precs": len(pmols), "has_radical": False, "preserves_chiral": False, "mass_ratio": 1.0}
    t_mw = Descriptors.MolWt(tmol)
    p_mws = [Descriptors.MolWt(m) for m in pmols]
    max_p_mw = max(p_mws)
    sum_p_mw = sum(p_mws)
    mass_ratio = sum_p_mw / max(1.0, t_mw)
    simplified = (max_p_mw < 0.98 * t_mw) and (0.75 <= mass_ratio <= 1.35)
    has_rad = any(sum(a.GetNumRadicalElectrons() for a in m.GetAtoms()) > 0 for m in pmols)
    t_ch = len(Chem.FindMolChiralCenters(tmol, includeUnassigned=False))
    p_ch = sum(len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) for m in pmols)
    return {
        "valid": True,
        "simplified": bool(simplified),
        "n_precs": len(pmols),
        "has_radical": bool(has_rad),
        "preserves_chiral": bool(t_ch > 0 and p_ch > 0),
        "mass_ratio": round(float(mass_ratio), 3),
    }


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL),
        torch_dtype=torch.bfloat16,
        device_map={"": local_rank},
        local_files_only=True,
    )
    base_model.eval()

    test_rows = [json.loads(l) for l in HELDOUT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    fda99_rows = [
        json.loads(l)
        for l in RL_CURR_JSONL.read_text(encoding="utf-8").splitlines()
        if l.strip() and '"fda_unsolved_physics_boundary"' in l
    ]
    my_test = test_rows[rank::world]
    my_fda99 = fda99_rows[rank::world]

    if rank == 0:
        print(f"[FinalEval] Loaded {len(test_rows)} heldout targets & {len(fda99_rows)} FDA-99 physics-boundary targets.", flush=True)

    all_summaries: Dict[str, Any] = {}
    fda99_summaries: Dict[str, Any] = {}

    for arm_idx, (arm_name, lora_path) in enumerate(ARMS):
        t_arm = time.time()
        if rank == 0:
            print(f"\n[FinalEval] === Evaluating {arm_name} ({lora_path}) ===", flush=True)
        if arm_idx == 0:
            model = PeftModel.from_pretrained(base_model, str(lora_path), adapter_name=arm_name, local_files_only=True)
        else:
            model.load_adapter(str(lora_path), adapter_name=arm_name, local_files_only=True)
        model.set_adapter(arm_name)
        model.eval()

        # 1. Heldout 1,228 strict InChIKey-14 zero-leakage eval
        eval_rollouts = rollout_endpoint_batch(
            model,
            tokenizer,
            my_test,
            group_size=1,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=256,
            rollout_chunk_size=32,
            device=device,
        )
        scorer = EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E)
        local_res = []
        for rec, _msgs, precs, _raw in eval_rollouts:
            scorer.allow_external_set = bool(rec.get("allow_external_set", False))
            r = scorer.score_precursor_set(
                predicted_precursors=precs,
                target_reactants_smiles=str(rec.get("reactants_smiles") or ""),
            )
            local_res.append({
                "task_id": str(rec.get("task_id") or ""),
                "domain": str(rec.get("domain") or "unknown"),
                "source": str(rec.get("source") or "unknown"),
                "target": str(rec.get("product_smiles") or rec.get("target") or ""),
                "gold": str(rec.get("reactants_smiles") or ""),
                "pred": ".".join(precs),
                "solved": bool(r.topology_match and r.stereo_match),
                "topo_exact": bool(r.topology_match),
                "stereo_exact": bool(r.stereo_match),
                "reward": round(float(r.total_reward), 4),
                "f1": round(float(r.topology_f1), 4),
            })

        gathered: List[List[Dict[str, Any]]] = [None for _ in range(world)]
        dist.all_gather_object(gathered, local_res)
        if rank == 0:
            flat = [x for sub in gathered for x in (sub or [])]
            by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for x in flat:
                by_dom[x["domain"]].append(x)
                by_src[x["source"]].append(x)
            arm_sum = {
                "overall": _agg(flat),
                "by_domain": {k: _agg(v) for k, v in sorted(by_dom.items())},
                "by_source": {k: _agg(v) for k, v in sorted(by_src.items())},
                "elapsed_seconds": round(time.time() - t_arm, 1),
            }
            all_summaries[arm_name] = arm_sum
            with (OUT_DIR / f"preds_{arm_name}.jsonl").open("w", encoding="utf-8") as fh:
                for x in flat:
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            print(f"[FinalEval] {arm_name} OVERALL: {arm_sum['overall']}", flush=True)
            print(f"[FinalEval] {arm_name} BY_DOMAIN: {json.dumps(arm_sum['by_domain'])}", flush=True)

        # 2. FDA-99 physics-boundary first-step disconnection audit (for stage2h_v8_r72 & stage2i_v5_r128)
        if arm_name in ("stage2h_v8_r72", "stage2i_v5_r128"):
            fda_rollouts = rollout_endpoint_batch(
                model,
                tokenizer,
                my_fda99,
                group_size=1,
                temperature=0.0,
                top_p=1.0,
                max_new_tokens=256,
                rollout_chunk_size=32,
                device=device,
            )
            local_fda = []
            for rec, _msgs, precs, _raw in fda_rollouts:
                t_smi = str(rec.get("target") or rec.get("product_smiles") or "")
                aud = _audit_fda99_step(t_smi, precs)
                aud["task_id"] = str(rec.get("task_id") or "")
                aud["target"] = t_smi
                aud["pred"] = ".".join(precs)
                aud["boundary_class"] = str(rec.get("boundary_class") or rec.get("category") or "unknown")
                local_fda.append(aud)
            g_fda: List[List[Dict[str, Any]]] = [None for _ in range(world)]
            dist.all_gather_object(g_fda, local_fda)
            if rank == 0:
                flat_f = [x for sub in g_fda for x in (sub or [])]
                n_f = max(1, len(flat_f))
                fda99_summaries[arm_name] = {
                    "n": len(flat_f),
                    "valid_pct": round(100.0 * sum(1 for x in flat_f if x["valid"]) / n_f, 2),
                    "simplified_step_pct": round(100.0 * sum(1 for x in flat_f if x["simplified"]) / n_f, 2),
                    "radical_step_pct": round(100.0 * sum(1 for x in flat_f if x["has_radical"]) / n_f, 2),
                    "chiral_preserved_pct": round(100.0 * sum(1 for x in flat_f if x["preserves_chiral"]) / n_f, 2),
                }
                with (OUT_DIR / f"fda99_{arm_name}.jsonl").open("w", encoding="utf-8") as fh:
                    for x in flat_f:
                        fh.write(json.dumps(x, ensure_ascii=False) + "\n")
                print(f"[FinalEval] {arm_name} FDA-99: {fda99_summaries[arm_name]}", flush=True)

        dist.barrier()

    if rank == 0:
        final_out = {
            "heldout_1228": all_summaries,
            "fda99_physics_boundary": fda99_summaries,
            "total_elapsed_seconds": round(time.time() - t0, 1),
        }
        (OUT_DIR / "final_4domain_summary.json").write_text(json.dumps(final_out, indent=2), encoding="utf-8")
        print("\n[FinalEval] ALL 4 ARMS + FDA-99 COMPLETE! Saved ->", OUT_DIR / "final_4domain_summary.json", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
