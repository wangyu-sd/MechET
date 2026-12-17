#!/usr/bin/env python3
"""4-GPU DDP Evaluation for Main Fig 5:
  1. Chemistry-Specialist Baseline: RetroChimera (Top-1, Top-4, Top-8) on heldout_frontier_test.jsonl (n=1,228)
     via 4 local RetroChimera HTTP servers (ports 8999..9002).
  2. Test-Time Compute Scaling (Pass@1, Pass@2, Pass@4, Pass@8) on heldout_frontier_test.jsonl (n=1,228)
     for Pre-RL SFT (8B) vs Co-Evolved Retro-E (8B, r64), scored with the exact same
     EndpointOutcomeReward(ElectronMode.UNIFIED_1E_2E).

Usage:
  Part 1 (RetroChimera, single process querying 4 HTTP servers):
    python eval_fig5_passk_and_retrochimera_4gpu.py --mode retrochimera
  Part 2 (Pass@K, 4-GPU DDP torchrun):
    torchrun --nproc_per_node=4 eval_fig5_passk_and_retrochimera_4gpu.py --mode passk
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist
from peft import PeftModel
from rdkit import Chem, RDLogger
from transformers import AutoModelForCausalLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src")

from retro_e.chemistry.event_space import ElectronMode
from retro_e.rewards.endpoint_outcome import EndpointOutcomeReward
from retro_e.search.endpoint_rollout import rollout_endpoint_batch

BASE_MODEL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_compact_sft_v4_8h20_20261129_01/merged_best_bf16")
SFT_LORA = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_retro_e_frontier_sft_warmup_4h20_20261216_01/best_lora")
R64_LORA = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_retro_e_stage2i_v5_4h20_20261216_01/round-000064")
HELDOUT_JSONL = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261216_v4_split/heldout_frontier_test.jsonl")
OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/fig5_passk_and_retrochimera_20261217")


def _pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. (2021) Pass@k estimator."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _score_candidate(scorer: EndpointOutcomeReward, row: Dict[str, Any], cand_precs: List[str]) -> Dict[str, Any]:
    scorer.allow_external_set = bool(row.get("allow_external_set", False))
    res = scorer.score_precursor_set(
        predicted_precursors=cand_precs,
        target_reactants_smiles=str(row.get("reactants_smiles") or ""),
    )
    return {
        "solved": bool(res.topology_match and res.stereo_match),
        "topo_exact": bool(res.topology_match),
        "f1": float(res.topology_f1),
        "reward": float(res.total_reward),
        "precs": list(cand_precs),
    }


def _agg_passk(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(items))
    out: Dict[str, Any] = {"n": len(items)}
    for k in (1, 2, 4, 8):
        out[f"pass@{k}_pct"] = round(100.0 * sum(x[f"pass@{k}"] for x in items) / n, 2)
        out[f"topo_pass@{k}_pct"] = round(100.0 * sum(x[f"topo_pass@{k}"] for x in items) / n, 2)
        out[f"best_f1@{k}"] = round(sum(x[f"best_f1@{k}"] for x in items) / n, 4)
    out["top1_exact_pct"] = round(100.0 * sum(1 for x in items if x["top1_solved"]) / n, 2)
    out["top1_f1"] = round(sum(x["top1_f1"] for x in items) / n, 4)
    return out


def _summarize_passk(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_dom, by_src = defaultdict(list), defaultdict(list)
    for x in items:
        by_dom[x["domain"]].append(x)
        by_src[x["source"]].append(x)
    return {
        "overall": _agg_passk(items),
        "by_domain": {k: _agg_passk(v) for k, v in sorted(by_dom.items())},
        "by_source": {k: _agg_passk(v) for k, v in sorted(by_src.items())},
    }


def run_retrochimera(ports: List[int]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / "retrochimera_heldout1228.jsonl"
    out_sum = OUT_DIR / "retrochimera_summary.json"
    if out_sum.exists():
        print(f"[RetroChimera] Already exists: {out_sum}", flush=True)
        return

    t0 = time.time()
    rows = [json.loads(l) for l in HELDOUT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    scorer = EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E)

    # Query 4 RetroChimera servers in parallel chunks of 16
    chunks = []
    bs = 16
    for idx in range(0, len(rows), bs):
        port = ports[(idx // bs) % len(ports)]
        chunks.append((idx, port, rows[idx : idx + bs]))

    def _query_chunk(args):
        start_idx, port, batch = args
        prods = [str(r.get("target") or "").strip() for r in batch]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/propose",
            data=json.dumps({"products": prods, "top_k": 8}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            props = data.get("proposals") or [[] for _ in batch]
        except Exception as exc:
            print(f"[RetroChimera] chunk {start_idx} port {port} error: {exc}", flush=True)
            props = [[] for _ in batch]
        return start_idx, batch, props

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ports)) as ex:
        for start_idx, batch, props in ex.map(_query_chunk, chunks):
            for row, cands in zip(batch, props):
                target = str(row.get("target") or "").strip()
                scored = [_score_candidate(scorer, row, c) for c in (cands or [])[:8]]
                while len(scored) < 8:
                    scored.append({"solved": False, "topo_exact": False, "f1": 0.0, "reward": -1.0, "precs": []})

                rec: Dict[str, Any] = {
                    "task_id": row.get("task_id"),
                    "domain": row.get("domain"),
                    "source": row.get("source"),
                    "target": target,
                    "top1_solved": scored[0]["solved"],
                    "top1_topo": scored[0]["topo_exact"],
                    "top1_f1": scored[0]["f1"],
                    "top1_precs": scored[0]["precs"],
                    "n_valid_cands": sum(1 for c in (cands or [])[:8] if c),
                }
                for k in (1, 2, 4, 8):
                    sub = scored[:k]
                    rec[f"pass@{k}"] = 1.0 if any(x["solved"] for x in sub) else 0.0
                    rec[f"topo_pass@{k}"] = 1.0 if any(x["topo_exact"] for x in sub) else 0.0
                    rec[f"best_f1@{k}"] = max(x["f1"] for x in sub)
                results.append(rec)

    out_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in results) + "\n", encoding="utf-8")
    summary = _summarize_passk(results)
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[RetroChimera] DONE in {summary['elapsed_sec']}s: {json.dumps(summary['overall'])}", flush=True)


def run_passk_ddp() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    rows = [json.loads(l) for l in HELDOUT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    my_rows = rows[rank::world]
    scorer = EndpointOutcomeReward(mode=ElectronMode.UNIFIED_1E_2E)

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL), torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    base_model.eval()

    arms = [
        ("pre_rl_sft_8b", SFT_LORA),
        ("co_evolved_8b_r64", R64_LORA),
    ]

    all_summaries: Dict[str, Any] = {}
    rc_sum_path = OUT_DIR / "retrochimera_summary.json"
    if rc_sum_path.exists():
        all_summaries["retrochimera_specialist"] = json.loads(rc_sum_path.read_text(encoding="utf-8"))

    for arm_name, lora_path in arms:
        t0 = time.time()
        if rank == 0:
            print(f"\n[Pass@K] Evaluating {arm_name} ({lora_path.name}) on n={len(rows)} (group_size=8, T=0.70)...", flush=True)
        model = PeftModel.from_pretrained(base_model, str(lora_path), is_trainable=False)
        model.eval()

        # Run 8 stochastic samples per target in chunks of 32 targets (256 seqs per batch on H20)
        local_results: List[Dict[str, Any]] = []
        chunk_sz = 16
        for start in range(0, len(my_rows), chunk_sz):
            batch = my_rows[start : start + chunk_sz]
            # Greedy Pass@1 (deterministic anchor) -> list of len(batch) tuples: (rec, msgs, precs, raw)
            greedy_out = rollout_endpoint_batch(
                model, tokenizer, batch,
                group_size=1, temperature=0.0, top_p=1.0,
                max_new_tokens=128, rollout_chunk_size=32, device=device,
            )
            # 8 diverse stochastic samples for unbiased Pass@1/2/4/8 -> list of len(batch)*8 tuples
            stoch_out = rollout_endpoint_batch(
                model, tokenizer, batch,
                group_size=8, temperature=0.70, top_p=0.95,
                max_new_tokens=128, rollout_chunk_size=64, device=device,
            )
            for idx, row in enumerate(batch):
                target = str(row.get("target") or "").strip()
                g_precs = greedy_out[idx][2] or []
                g_sc = _score_candidate(scorer, row, g_precs)

                s_slice = stoch_out[idx * 8 : (idx + 1) * 8]
                s_scs = [_score_candidate(scorer, row, item[2] or []) for item in s_slice]
                n_s = len(s_scs)
                c_exact = sum(1 for x in s_scs if x["solved"])
                c_topo = sum(1 for x in s_scs if x["topo_exact"])

                rec: Dict[str, Any] = {
                    "task_id": row.get("task_id"),
                    "domain": row.get("domain"),
                    "source": row.get("source"),
                    "target": target,
                    "top1_solved": g_sc["solved"],
                    "top1_topo": g_sc["topo_exact"],
                    "top1_f1": g_sc["f1"],
                    "n_stoch": n_s,
                    "c_exact_stoch": c_exact,
                    "c_topo_stoch": c_topo,
                }
                # Unbiased Pass@K on the 8 stochastic samples
                for k in (1, 2, 4, 8):
                    rec[f"pass@{k}"] = _pass_at_k(n_s, c_exact, k)
                    rec[f"topo_pass@{k}"] = _pass_at_k(n_s, c_topo, k)
                    # Best-of-K F1 (including greedy at k=1, plus first k-1 stochastic)
                    pool = [g_sc] + s_scs[: max(0, k - 1)]
                    rec[f"best_f1@{k}"] = max(x["f1"] for x in pool)
                    rec[f"greedy_plus_pass@{k}"] = 1.0 if any(x["solved"] for x in pool) else 0.0
                local_results.append(rec)

            if rank == 0 and ((start // chunk_sz) % 5 == 0 or start + chunk_sz >= len(my_rows)):
                print(f"  [{arm_name}] rank0 {min(start + chunk_sz, len(my_rows))}/{len(my_rows)} ({time.time()-t0:.0f}s)", flush=True)

        # Unload adapter cleanly before next arm
        base_model = model.unload()
        torch.cuda.empty_cache()

        gathered: List[List[Dict[str, Any]]] = [None] * world  # type: ignore
        dist.all_gather_object(gathered, local_results)
        if rank == 0:
            flat = [x for sub in gathered for x in sub]
            (OUT_DIR / f"{arm_name}_passk_heldout1228.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in flat) + "\n", encoding="utf-8"
            )
            summ = _summarize_passk(flat)
            # Also record greedy-anchored Pass@1/2/4/8
            n_tot = max(1, len(flat))
            summ["overall"]["greedy_anchored"] = {
                f"pass@{k}_pct": round(100.0 * sum(x[f"greedy_plus_pass@{k}"] for x in flat) / n_tot, 2)
                for k in (1, 2, 4, 8)
            }
            summ["elapsed_sec"] = round(time.time() - t0, 1)
            all_summaries[arm_name] = summ
            print(f"[Pass@K] {arm_name} DONE in {summ['elapsed_sec']}s: {json.dumps(summ['overall'])}", flush=True)
        dist.barrier()

    if rank == 0:
        (OUT_DIR / "passk_and_retrochimera_summary.json").write_text(
            json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n[ALL DONE] Saved {OUT_DIR / 'passk_and_retrochimera_summary.json'}", flush=True)

    dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["retrochimera", "passk"], required=True)
    ap.add_argument("--ports", type=str, default="8999,9000,9001,9002")
    args = ap.parse_args()
    if args.mode == "retrochimera":
        run_retrochimera([int(p) for p in args.ports.split(",") if p.strip()])
    else:
        run_passk_ddp()


if __name__ == "__main__":
    main()
