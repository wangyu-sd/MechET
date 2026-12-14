#!/usr/bin/env python3
"""Retro-E-Plan v5: Neuro-Symbolic Mechanistic-Verified AND-OR Tree Search.

Combines:
  1. High-breadth strategic proposals (RetroChimera Top-20 macro disconnections UNION
     Qwen3-8B Stage-2d v2 mechanistic electron-flow disconnections)
  2. AutoMech-Reward self-evolved 26-rule chemoselectivity gate (CS01..CS26_AUTO) +
     hot-reloaded strategic reward policy (anti-nibble + core-split + naked-reagent blacklist)
  3. Frozen CRN-JEPA elementary electron-flow scoring on Qwen3-8B mechanistic steps
  4. Retro* Best-First AND-OR Tree Search with bottleneck-first & conciseness route ranking
     and hard completeness invariant (100% zero ChemCensor leakage!).

Outputs exact `groups/<task_id>__bXX/scored_group.json` compatible with `audit_best_of_b_chemcensor.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(SRC_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mechet.multi_objective_reward_v3 import eval_chemoselectivity_rules, eval_strategic_step_shaping
from mechet.qwen3_compact_protocol import COMPACT_TOOLS
from scripts.retroe_v3_compact_harness_8h20 import _canon, _load_targets
from scripts.retroe_v4_triple_gate_andor_search import (
    AndOrSearchTree,
    RxnNode,
    SingleStepState,
    _load_jepa_scorer,
    _load_stock,
    _map_gate,
    _score_candidates_triple_gate,
)


def _fetch_macro_proposals(server_url: str, products: list[str], top_k: int = 20) -> tuple[list[list[list[str]]], list[list[float]]]:
    if not products:
        return [], []
    url = server_url.rstrip("/") + "/propose"
    all_props: list[list[list[str]]] = []
    all_probs: list[list[float]] = []
    for i in range(0, len(products), 8):
        sub = products[i : i + 8]
        req = urllib.request.Request(
            url,
            data=json.dumps({"products": sub, "top_k": top_k}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=900) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        props = data.get("proposals") or [[] for _ in sub]
        probs = data.get("proposal_probs") or [[0.0] * len(p) for p in props]
        all_props.extend(props)
        all_probs.extend(probs)
    return all_props, all_probs


DEFAULT_SEARCH_COST_POLICY_PATH = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/search_cost_policy_v1.json"
)
_SEARCH_POLICY_CACHE: tuple[float, dict[str, float]] = (-1.0, {})
_DEFAULT_SEARCH_WEIGHTS: dict[str, float] = {
    "in_search_chemo_weight": 0.60,
    "in_search_g_chemo_scale": 0.50,
    "nibble_weight": 0.30,
    "core_split_bonus": 0.15,
    "ideality_bonus": 0.10,
    "route_rerank_chemo_weight": 1.50,
    "route_rerank_tg_weight": 1.50,
}


def _load_search_cost_policy(path: Path = DEFAULT_SEARCH_COST_POLICY_PATH) -> dict[str, float]:
    """Hot-reload E-Critic-evolved search-cost & reranking weights whenever JSON mtime changes."""
    global _SEARCH_POLICY_CACHE
    try:
        if path.exists():
            mt = float(path.stat().st_mtime)
            if _SEARCH_POLICY_CACHE[0] == mt and _SEARCH_POLICY_CACHE[1]:
                return _SEARCH_POLICY_CACHE[1]
            doc = json.loads(path.read_text(encoding="utf-8"))
            w = dict(_DEFAULT_SEARCH_WEIGHTS)
            for k, v in (doc.get("weights") or {}).items():
                if k in w:
                    w[k] = float(v)
            _SEARCH_POLICY_CACHE = (mt, w)
            return w
    except Exception:
        pass
    return dict(_DEFAULT_SEARCH_WEIGHTS)


def _score_macro_proposal(
    prod: str, precs: list[str], rank_idx: int, raw_prob: float = 0.0, disable_ecritic: bool = False
) -> RxnNode:
    """Score a macro proposal with exact RetroChimera probability + E-Critic v2 (58 rules + 7 Theory Graph nodes)."""
    if raw_prob > 0.0:
        p_prior = max(1e-4, min(0.999, float(raw_prob)))
    else:
        p_prior = max(1e-3, 0.45 * (0.65 ** rank_idx))

    if disable_ecritic:
        cost = max(0.02, -math.log(p_prior))
        return RxnNode(
            rxn_id=-1,
            product=prod,
            precursors=precs,
            electron_events=[],
            jepa_score=None,
            macro_score=round(p_prior, 5),
            chemo_pen=0.0,
            triple_score=round(p_prior, 5),
            step_cost=round(cost, 4),
        )

    c_pen, hits, _rats = eval_chemoselectivity_rules(precs, prod)
    strat = eval_strategic_step_shaping(precs, prod)
    spol = _load_search_cost_policy()
    total_pen = min(0.85, float(c_pen) + strat["naked_reagent_penalty"])
    g_chemo = max(0.20, 1.0 - float(spol["in_search_g_chemo_scale"]) * total_pen)
    p_eff = max(1e-4, p_prior * g_chemo)
    # Agent-evolvable search-cost policy (configs/search_cost_policy_v1.json):
    # keeps in-search penalty bounded so valid Solv-1 branches are never prematurely pruned.
    ideality_bonus = float(spol["ideality_bonus"]) if (len(precs) >= 2 and p_prior >= 0.05 and total_pen == 0.0) else 0.0
    cost = (
        -math.log(p_prior)
        + float(spol["in_search_chemo_weight"]) * total_pen
        + float(spol["nibble_weight"]) * strat["nibble_penalty"]
        - (float(spol["core_split_bonus"]) * strat["core_split_bonus"] if p_prior >= 0.03 else 0.0)
        - ideality_bonus
    )
    cost = max(0.02, cost)
    return RxnNode(
        rxn_id=-1,
        product=prod,
        precursors=precs,
        electron_events=[],
        jepa_score=None,
        macro_score=round(p_prior, 5),
        chemo_pen=round(total_pen, 4),
        triple_score=round(p_eff, 5),
        step_cost=round(cost, 4),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--targets-path", type=Path, required=True)
    ap.add_argument("--stock-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--jepa-checkpoint", type=Path, default=None)
    ap.add_argument("--macro-server-url", type=str, required=True)
    ap.add_argument("--macro-top-k", type=int, default=20)
    ap.add_argument("--max-expansions", type=int, default=80, help="Max molecule expansions per target")
    ap.add_argument("--k-llm-candidates", type=int, default=4, help="Parallel Qwen3-8B mechanistic samples on first llm_depth expansions")
    ap.add_argument("--llm-expansions", type=int, default=6, help="Number of top frontier expansions augmented with Qwen3-8B mechanistic proposals")
    ap.add_argument("--max-cot-per-step", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--max-routes-out", type=int, default=32)
    ap.add_argument("--gpu-mem-util", type=float, default=0.55)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--disable-ecritic", action="store_true", help="Ablation: disable E-Critic rules/theory graph and strategic shaping")
    ap.add_argument("--exclude-root-from-stock", action="store_true", help="Strictly exclude target molecule itself from stock (force >=1-step de novo synthesis)")
    args = ap.parse_args()

    t0 = time.time()
    out_root = args.out_dir / args.label
    groups_dir = out_root / "groups"
    sync_dir = out_root / "sync"
    groups_dir.mkdir(parents=True, exist_ok=True)
    sync_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = _load_targets(args.targets_path)
    orig_stock = _load_stock(args.stock_path)
    my_rows = [r for i, r in enumerate(raw_rows) if i % args.world_size == args.rank]
    print(
        f"[rank {args.rank}/{args.world_size}] Retro-E v5 Neuro-Symbolic AND-OR on {args.label}: "
        f"my_targets={len(my_rows)}/{len(raw_rows)}, max_exp={args.max_expansions}, macro_k={args.macro_top_k}, llm_k={args.k_llm_candidates}",
        flush=True,
    )

    llm = None
    tokenizer = None
    jepa_policy = None
    if args.k_llm_candidates > 0 and args.llm_expansions > 0:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True, local_files_only=True)
        llm = LLM(
            model=str(args.model_path),
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=float(args.gpu_mem_util),
            max_model_len=6144,
            enforce_eager=True,
            trust_remote_code=True,
        )
        jepa_policy = _load_jepa_scorer(args.jepa_checkpoint)

    trees = [
        AndOrSearchTree(r["task_id"], r["target"], orig_stock, exclude_root_from_stock=args.exclude_root_from_stock)
        for r in my_rows
    ]
    temp_ladder = [0.45, 0.65, 0.85, 1.05]

    for exp_iter in range(args.max_expansions):
        frontier_batch: list[tuple[int, str]] = []
        for t_idx, tr in enumerate(trees):
            if tr.expansions_done >= args.max_expansions:
                continue
            smi = tr.select_next_frontier()
            if smi is not None:
                frontier_batch.append((t_idx, smi))
        if not frontier_batch:
            break

        # 1. High-breadth zero-leakage macro proposals scored by exact RetroChimera prob + E-Critic 26-rule
        unique_prods = list(dict.fromkeys(smi for _, smi in frontier_batch))
        macro_lists, macro_prob_lists = _fetch_macro_proposals(args.macro_server_url, unique_prods, top_k=args.macro_top_k)
        macro_by_prod = dict(zip(unique_prods, macro_lists))
        macro_prob_by_prod = dict(zip(unique_prods, macro_prob_lists))

        by_node: dict[tuple[int, str], list[RxnNode]] = {}
        seen_sigs: dict[tuple[int, str], set[tuple[str, ...]]] = {}
        for t_idx, smi in frontier_batch:
            sigs = seen_sigs.setdefault((t_idx, smi), set())
            rlist = by_node.setdefault((t_idx, smi), [])
            p_cands = macro_prob_by_prod.get(smi, [])
            for r_idx, precs in enumerate(macro_by_prod.get(smi, [])):
                precs_c = [_canon(p) for p in precs if p]
                if not precs_c or (len(precs_c) == 1 and precs_c[0] == smi) or (smi in precs_c):
                    continue
                sig = tuple(sorted(precs_c))
                if sig in sigs:
                    continue
                sigs.add(sig)
                raw_p = float(p_cands[r_idx]) if r_idx < len(p_cands) else 0.0
                rlist.append(_score_macro_proposal(smi, precs_c, r_idx, raw_prob=raw_p, disable_ecritic=args.disable_ecritic))

        # 2. Augment top expansions with Qwen3-8B mechanistic electron-flow proposals + CRN-JEPA
        if llm is not None and exp_iter < args.llm_expansions:
            from vllm import SamplingParams
            states: list[SingleStepState] = []
            for t_idx, smi in frontier_batch:
                for k in range(args.k_llm_candidates):
                    states.append(SingleStepState(
                        t_idx, smi, orig_stock,
                        temp=temp_ladder[k % len(temp_ladder)],
                        seed=args.seed + exp_iter * 1009 + t_idx * 37 + k,
                    ))
            while True:
                live = [st for st in states if not st.done]
                if not live:
                    break
                prompts, live_valid = [], []
                for st in live:
                    pr = tokenizer.apply_chat_template(
                        st.messages, tools=COMPACT_TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=True
                    )
                    if len(pr) > 14000 or len(tokenizer.encode(pr, add_special_tokens=False)) > 5500:
                        st.done = True
                        continue
                    prompts.append(pr)
                    live_valid.append(st)
                if not live_valid:
                    break
                sp_list = [
                    SamplingParams(
                        temperature=st.current_temperature(),
                        top_p=0.95,
                        max_tokens=args.max_tokens,
                        seed=st.seed + st.cot_steps * 17,
                    )
                    for st in live_valid
                ]
                outs = []
                for ci in range(0, len(prompts), 32):
                    outs.extend(llm.generate(prompts[ci : ci + 32], sp_list[ci : ci + 32], use_tqdm=False))
                for st, out in zip(live_valid, outs):
                    txt = out.outputs[0].text if out.outputs else ""
                    trees[st.target_idx].total_vllm_calls += 1
                    st.step(txt, max_cot=args.max_cot_per_step)

            llm_cands = []
            for st in states:
                if st.precursors:
                    key = (st.target_idx, st.product)
                    sig = tuple(sorted(st.precursors))
                    sigs = seen_sigs.setdefault(key, set())
                    if sig not in sigs:
                        sigs.add(sig)
                        llm_cands.append((st.target_idx, st.product, st.precursors, list(reversed(st.electron_events))))
            if llm_cands:
                scored_llm = _score_candidates_triple_gate(llm_cands, jepa_policy, None)
                for (t_idx, prod, _pr, _ev), rnode in zip(llm_cands, scored_llm):
                    by_node.setdefault((t_idx, prod), []).append(rnode)

        for t_idx, smi in frontier_batch:
            rlist = by_node.get((t_idx, smi), [])
            rlist.sort(key=lambda r: r.step_cost)
            trees[t_idx].add_reactions(smi, rlist)

        if args.rank == 0 and (exp_iter + 1) % 10 == 0:
            solved_now = sum(1 for tr in trees if math.isfinite(tr.mols[tr.root].v_star))
            print(
                f"[{args.label} rank 0] iter {exp_iter+1}/{args.max_expansions}: "
                f"frontier={len(frontier_batch)}, rank0_solved={solved_now}/{len(trees)}, elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    # Extract Top-B distinct acyclic stock-closed routes ranked by bottleneck + conciseness
    rank_solved_targets = 0
    rank_total_routes = 0
    rank_vllm_calls = 0
    for tr in trees:
        rank_vllm_calls += tr.total_vllm_calls
        routes = tr.extract_top_routes(max_routes=args.max_routes_out * 2)
        if routes and not args.disable_ecritic:
            try:
                from mechet.ecritic_theory_graph import eval_theory_graph_route
                spol = _load_search_cost_policy()
                w_chemo = float(spol["route_rerank_chemo_weight"])
                w_tg = float(spol["route_rerank_tg_weight"])
                reranked = []
                for cost, rxn_dicts, leaves in routes:
                    r_pen, _credits, _hits, _rats = eval_theory_graph_route(rxn_dicts)
                    step_chemo_sum = sum(
                        eval_chemoselectivity_rules(r.get("precursors") or [], r.get("product") or "")[0]
                        for r in rxn_dicts
                    )
                    reranked.append((cost + w_chemo * step_chemo_sum + w_tg * r_pen, rxn_dicts, leaves))
                reranked.sort(key=lambda x: x[0])
                routes = reranked[: args.max_routes_out]
            except Exception:
                routes = routes[: args.max_routes_out]
        else:
            routes = routes[: args.max_routes_out]
        if routes:
            rank_solved_targets += 1
        for b_idx in range(args.max_routes_out):
            ep_id = f"{tr.task_id}__b{b_idx:02d}"
            gdir = groups_dir / ep_id
            gdir.mkdir(parents=True, exist_ok=True)
            if b_idx < len(routes):
                cost, rxn_dicts, leaves = routes[b_idx]
                rank_total_routes += 1
                rep = {
                    "task_id": ep_id,
                    "root": tr.root,
                    "status": "stock_solved",
                    "error": "",
                    "reactions": rxn_dicts,
                    "stock_leaves": sorted(set(leaves)),
                    "stock_leaves_multiset": list(leaves),
                    "pending_unsolved": [],
                    "reward_evidence": {
                        "structural_stock_closed": True,
                        "triple_gate_cost": round(float(cost), 4),
                    },
                    "fast_v3_stats": {
                        "expansions_done": tr.expansions_done,
                        "total_vllm_calls": tr.total_vllm_calls,
                    },
                }
            else:
                rep = {
                    "task_id": ep_id,
                    "root": tr.root,
                    "status": "incomplete",
                    "error": "NO_ADDITIONAL_SOLVED_ROUTE",
                    "reactions": [],
                    "stock_leaves": [],
                    "stock_leaves_multiset": [],
                    "pending_unsolved": [tr.root],
                    "reward_evidence": {"structural_stock_closed": False},
                    "fast_v3_stats": {
                        "expansions_done": tr.expansions_done,
                        "total_vllm_calls": tr.total_vllm_calls,
                    },
                }
            (gdir / "scored_group.json").write_text(json.dumps([rep], ensure_ascii=False))

    (sync_dir / f"done_rank{args.rank}.json").write_text(json.dumps({
        "rank": args.rank,
        "solved_targets": rank_solved_targets,
        "total_targets": len(trees),
        "total_routes": rank_total_routes,
        "total_vllm_calls": rank_vllm_calls,
    }))
    if args.rank == 0:
        while True:
            done_files = list(sync_dir.glob("done_rank*.json"))
            if len(done_files) >= args.world_size:
                break
            time.sleep(2.0)
        tot_solved = sum(json.loads(df.read_text())["solved_targets"] for df in done_files)
        tot_routes = sum(json.loads(df.read_text())["total_routes"] for df in done_files)
        tot_calls = sum(json.loads(df.read_text())["total_vllm_calls"] for df in done_files)
        summary = {
            "label": args.label,
            "harness": "retroe_v5_neurosymbolic_andor_search",
            "complete": True,
            "num_unique_targets": len(raw_rows),
            "max_expansions": args.max_expansions,
            "macro_top_k": args.macro_top_k,
            "k_llm_candidates": args.k_llm_candidates,
            "llm_expansions": args.llm_expansions,
            "solved_targets": tot_solved,
            "native_stock_closed_routes": tot_routes,
            "total_vllm_calls": tot_calls,
            "elapsed_seconds": round(time.time() - t0, 2),
            "model_path": str(args.model_path),
        }
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
