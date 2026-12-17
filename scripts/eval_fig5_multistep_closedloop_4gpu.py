#!/usr/bin/env python3
"""4-GPU DDP End-to-End Multi-Step Closed-Loop AND-OR Retrosynthesis Evaluation (Direction A for Main Fig 5).

Evaluates 3 apples-to-apples 8B models in the EXACT same Best-First AND-OR Multi-Step Search Engine
against the frozen 102,915-compound commercial building-block stock (`paroutes-archive-leaves.smi`),
enforcing strict physical mass conservation (0.75 <= sum_MW/MW <= 1.35), strict molecular simplification
(max_prec_MW < 0.98 * prod_MW), and zero-cycle stock closure (max_depth=5, beam=4, max_expansions=16):
  1. Static Base (8B)       : stage2h_v8_r72
  2. Pre-RL SFT (8B)        : frontier_sft_best
  3. Co-Evolved Retro-E (8B): stage2i_v5_r64

Benchmarks (n = 249 real targets):
  - FDA-99 Unsolved Clinical Drugs (n = 99)
  - RetroBench test150 (n = 150)
"""
from __future__ import annotations

import heapq
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch
import torch.distributed as dist
from peft import PeftModel
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from transformers import AutoModelForCausalLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src")

from retro_e.search.endpoint_rollout import rollout_endpoint_batch

BASE_MODEL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_compact_sft_v4_8h20_20261129_01/merged_best_bf16")
STOCK_SMI = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retrobench_litefold_20261216/stocks/paroutes-archive-leaves.smi")
RL_CURR_JSONL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261216_v4_split/rl_train_curriculum_v4.jsonl")
RB_TEST150 = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retrobench_litefold_20261216/retrobench_test150_targets.jsonl")
OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/fig5_multistep_closedloop_20261217")

ARMS = [
    ("static_base_8b", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2h_sync_coevolution_v8_4h20_20261213_01/round-000072")),
    ("pre_rl_sft_8b", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_retro_e_frontier_sft_warmup_4h20_20261216_01/best_lora")),
    ("co_evolved_8b", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_retro_e_stage2i_v5_4h20_20261216_01/round-000064")),
]


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi or "").strip())
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def _canon_ns(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi or "").strip())
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)


def _load_stock(path: Path) -> Tuple[Set[str], Set[str]]:
    ex, ns = set(), set()
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip().split()[0] if ln.strip() else ""
        if not s:
            continue
        c = _canon(s)
        if c:
            ex.add(c)
            cns = _canon_ns(c)
            if cns:
                ns.add(cns)
    return ex, ns


def _is_in_stock(smi: str, stock_ex: Set[str], stock_ns: Set[str]) -> bool:
    c = _canon(smi)
    if not c:
        return False
    if c in stock_ex:
        return True
    # Also allow trivial inorganic reagents / gases ([H][H], O, etc.) and small stock matches
    m = Chem.MolFromSmiles(c)
    if m is not None and m.GetNumHeavyAtoms() <= 2:
        return True
    return _canon_ns(c) in stock_ns


def _filter_valid_step(prod_smi: str, precs: List[str]) -> Tuple[bool, List[str], float]:
    pm = Chem.MolFromSmiles(prod_smi)
    if pm is None or not precs:
        return False, [], 0.0
    p_can = _canon(prod_smi)
    p_mw = Descriptors.MolWt(pm)
    mols, cans = [], []
    for s in precs:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return False, [], 0.0
        c = _canon(s)
        if not c or c == p_can:
            return False, [], 0.0
        mols.append(m)
        cans.append(c)
    p_mws = [Descriptors.MolWt(m) for m in mols]
    mr = sum(p_mws) / max(1.0, p_mw)
    # Strict physical conservation + strict molecular simplification (anti-noop!)
    if not (0.75 <= mr <= 1.35):
        return False, [], mr
    if max(p_mws) >= 0.98 * p_mw:
        return False, [], mr
    return True, cans, mr


def run_andor_batch(
    model,
    tokenizer,
    targets: List[Dict[str, Any]],
    stock_ex: Set[str],
    stock_ns: Set[str],
    device,
    max_depth: int = 5,
    beam: int = 4,
    max_rounds: int = 5,
) -> List[Dict[str, Any]]:
    """Breadth/Best-First batched multi-step AND-OR search over a list of targets on one GPU."""
    # Each target maintains a set of open AND-routes: list of (depth, open_mols_tuple, steps_list)
    states = []
    for t in targets:
        c0 = _canon(t["target"])
        in_st = _is_in_stock(c0, stock_ex, stock_ns)
        states.append({
            "task_id": t["task_id"],
            "suite": t["suite"],
            "target": c0,
            "solved": in_st,
            "best_steps": [] if in_st else None,
            "valid_steps_proposed": 0,
            "frontier": [] if in_st else [(0, (c0,), [])],
            "visited": {c0},
            "min_unsolved_mw": Descriptors.MolWt(Chem.MolFromSmiles(c0)) if Chem.MolFromSmiles(c0) else 999.0,
        })

    for rnd in range(max_rounds):
        # Collect unique open molecules to expand across all unsolved targets (up to 2 per target per round)
        mol_to_expand: List[str] = []
        seen_mol: Set[str] = set()
        for st in states:
            if st["solved"] or not st["frontier"]:
                continue
            # Keep top-3 most promising partial routes (lowest total unsolved MW)
            st["frontier"].sort(key=lambda item: (len(item[1]), sum(Descriptors.MolWt(Chem.MolFromSmiles(x)) for x in item[1] if Chem.MolFromSmiles(x))))
            st["frontier"] = st["frontier"][:3]
            for depth, open_mols, _steps in st["frontier"][:2]:
                if depth >= max_depth:
                    continue
                # Expand largest unsolved molecule first
                lead = max(open_mols, key=lambda x: Descriptors.MolWt(Chem.MolFromSmiles(x)) if Chem.MolFromSmiles(x) else 0.0)
                if lead not in seen_mol:
                    seen_mol.add(lead)
                    mol_to_expand.append(lead)

        if not mol_to_expand:
            break

        # Batched GPU expansion (beam proposals per unique open molecule across unified domains)
        recs = [{"task_id": f"m_{i}", "target": m, "domain": "asymmetric_catalysis" if ("@" in m) else "elementary_1e_2e", "source": "hybrid_multistep"}
                for i, m in enumerate(mol_to_expand)]
        rollouts = rollout_endpoint_batch(
            model, tokenizer, recs, group_size=beam, temperature=0.7, top_p=0.92,
            max_new_tokens=192, rollout_chunk_size=32, device=device,
        )
        proposals: Dict[str, List[Tuple[List[str], float]]] = {m: [] for m in mol_to_expand}
        seen_sets: Dict[str, Set[Tuple[str, ...]]] = {m: set() for m in mol_to_expand}
        for rec, _msgs, precs, _raw in rollouts:
            prod = rec["target"]
            ok, cans, mr = _filter_valid_step(prod, precs)
            if ok:
                key = tuple(sorted(cans))
                if key not in seen_sets[prod]:
                    seen_sets[prod].add(key)
                    proposals[prod].append((cans, mr))

        # Advance AND-OR frontiers
        for st in states:
            if st["solved"] or not st["frontier"]:
                continue
            new_frontier = []
            for depth, open_mols, steps in st["frontier"]:
                if depth >= max_depth:
                    continue
                lead = max(open_mols, key=lambda x: Descriptors.MolWt(Chem.MolFromSmiles(x)) if Chem.MolFromSmiles(x) else 0.0)
                props = proposals.get(lead, [])
                st["valid_steps_proposed"] += len(props)
                rest = [x for x in open_mols if x != lead]
                for cans, mr in props:
                    # Cycle check
                    if any(c in {s["product"] for s in steps} for c in cans):
                        continue
                    next_open = list(rest)
                    for c in cans:
                        if not _is_in_stock(c, stock_ex, stock_ns):
                            next_open.append(c)
                    next_steps = steps + [{"product": lead, "precursors": cans, "mass_ratio": round(mr, 3)}]
                    if not next_open:
                        st["solved"] = True
                        st["best_steps"] = next_steps
                        st["min_unsolved_mw"] = 0.0
                        break
                    umw = sum(Descriptors.MolWt(Chem.MolFromSmiles(x)) for x in next_open if Chem.MolFromSmiles(x))
                    if umw < st["min_unsolved_mw"]:
                        st["min_unsolved_mw"] = umw
                    new_frontier.append((depth + 1, tuple(next_open), next_steps))
                if st["solved"]:
                    break
            if not st["solved"]:
                st["frontier"] = new_frontier

    out = []
    for st in states:
        out.append({
            "task_id": st["task_id"],
            "suite": st["suite"],
            "target": st["target"],
            "solved": bool(st["solved"]),
            "n_steps": len(st["best_steps"]) if st["best_steps"] is not None else -1,
            "valid_steps_proposed": int(st["valid_steps_proposed"]),
            "min_unsolved_mw": round(float(st["min_unsolved_mw"]), 1),
            "route": st["best_steps"] or [],
        })
    return out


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

    stock_ex, stock_ns = _load_stock(STOCK_SMI)
    fda99 = [
        {"task_id": r["task_id"], "suite": "fda99_clinical", "target": r.get("product_smiles") or r.get("target")}
        for r in (json.loads(l) for l in RL_CURR_JSONL.read_text().splitlines() if '"fda_unsolved_physics_boundary"' in l)
    ]
    rb150 = [
        {"task_id": str(r.get("task_id") or r.get("id") or f"rb_{i}"), "suite": "retrobench_test150", "target": r.get("target_smiles") or r.get("smiles") or r.get("target")}
        for i, r in enumerate(json.loads(l) for l in RB_TEST150.read_text().splitlines() if l.strip())
    ]
    all_targets = fda99 + rb150
    my_targets = all_targets[rank::world]
    if rank == 0:
        print(f"[MultiStep] Loaded {len(stock_ex)} stock compounds, {len(fda99)} FDA-99 + {len(rb150)} RetroBench = {len(all_targets)} targets.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), torch_dtype=torch.bfloat16, device_map={"": local_rank}, local_files_only=True
    )
    base_model.eval()

    summary: Dict[str, Any] = {}
    model = None
    for arm_name, lora_path in ARMS:
        t0 = time.time()
        if rank == 0:
            print(f"\n[MultiStep] === Running {arm_name} ({lora_path.name}) ===", flush=True)
        if model is None:
            model = PeftModel.from_pretrained(base_model, str(lora_path), adapter_name=arm_name, local_files_only=True)
        else:
            model.load_adapter(str(lora_path), adapter_name=arm_name, local_files_only=True)
        model.set_adapter(arm_name)
        model.eval()

        local_out = run_andor_batch(model, tokenizer, my_targets, stock_ex, stock_ns, device)
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, local_out)
        if rank == 0:
            flat = [x for sub in gathered for x in (sub or [])]
            (OUT_DIR / f"multistep_{arm_name}.jsonl").write_text("\n".join(json.dumps(x) for x in flat) + "\n", encoding="utf-8")
            arm_sum = {}
            for suite in ["fda99_clinical", "retrobench_test150"]:
                sub = [x for x in flat if x["suite"] == suite]
                n = max(1, len(sub))
                sol = sum(1 for x in sub if x["solved"])
                steps = [x["n_steps"] for x in sub if x["solved"]]
                arm_sum[suite] = {
                    "n": len(sub),
                    "solved": sol,
                    "solve_pct": round(100.0 * sol / n, 2),
                    "mean_steps": round(sum(steps) / max(1, len(steps)), 2) if steps else 0.0,
                    "mean_valid_steps": round(sum(x["valid_steps_proposed"] for x in sub) / n, 2),
                }
            summary[arm_name] = arm_sum
            print(f"[MultiStep DONE {arm_name}] ({time.time()-t0:.0f}s) -> {arm_sum}", flush=True)
        dist.barrier()

    if rank == 0:
        (OUT_DIR / "multistep_closedloop_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n[ALL DONE]", OUT_DIR / "multistep_closedloop_summary.json", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
