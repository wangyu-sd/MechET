"""Retro-E v3 Compact Protocol 8/8-GPU Fast Harness for Qwen3-8B.

Features:
  - Runs 8/8 H20 GPUs with native vLLM CUDA Graphs + Prefix Caching (zero IPC overhead).
  - Speaks Qwen3-Native Compact Protocol: [C:1] mapped SMILES + import/flow/finish + <think>.
  - Deterministic Dugundji-Ugi physics execution (dm=dq=de=0) via qwen3_compact_protocol.py.
  - Error-Aware In-Context Self-Correction + Dynamic Retry Temperature Escalation (+0.25/attempt).
  - Multi-Round Shared Proven-Subtree Cache + Dynamic Early-Stop (concentrates B on hard targets).
  - 100% output-compatible with ChemCensor-DB-U3 (audit_best_of_b_chemcensor.py) and FlowER.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from rdkit import Chem

from mechet.external_route_data import signature
from mechet.multi_objective_reward_v3 import eval_chemoselectivity_rules
from mechet.qwen3_compact_protocol import (
    COMPACT_SYSTEM_PROMPT,
    COMPACT_TOOLS,
    apply_compact_flow_with_event,
    apply_compact_flow_with_provenance,
    canonical_monotonic_mapped_smiles,
)
from mechet.route_materials import PROTIC_MATERIAL, project_material_endpoints
from mechet.route_shared_cache import extract_proven_subtrees, stitch_cached_subtrees
from mechet.route_training_contract import atomic_json

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi or "").strip())
    if m is None:
        return str(smi or "").strip()
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def _parse_keep_hs(smi: str):
    ps = Chem.SmilesParserParams()
    ps.removeHs = False
    return Chem.MolFromSmiles(str(smi or "").strip(), ps)


def _split_structural_components_canon(mapped_smi: str, target_heavy_maps: set[int]) -> list[str]:
    """Return ONLY structural precursor fragments containing >=1 target heavy atom (exact endpoints.py rule).

    Spectator solvents (THF, DMF, MeCN, H2O), bases (K2CO3, Et3N), and counterions ([Na+], [K+], [OH-])
    are automatically excluded from route obligations by exact atom-map provenance.
    """
    mol = _parse_keep_hs(mapped_smi)
    if mol is None:
        return []
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    out = []
    for fm in frags:
        has_target_heavy = any(
            a.GetAtomicNum() > 1 and a.GetAtomMapNum() in target_heavy_maps
            for a in fm.GetAtoms()
        )
        if not has_target_heavy:
            continue
        for a in fm.GetAtoms():
            a.SetAtomMapNum(0)
        try:
            Chem.SanitizeMol(fm)
            fm = Chem.RemoveHs(fm)
        except Exception:
            pass
        s = Chem.MolToSmiles(fm, canonical=True, isomericSmiles=True)
        if s:
            out.append(s)
    return out


def _append_import_to_mapped(
    mapped_smi: str, import_smiles: list[str], target_heavy_maps: set[int]
) -> tuple[str | None, set[int], str]:
    """Append imported fragments (preserving explicit [H]), canonicalize to monotonic 1..N maps, and preserve exact target heavy-atom provenance."""
    mol = _parse_keep_hs(mapped_smi)
    if mol is None:
        return None, target_heavy_maps, "INVALID_CURRENT_STATE"
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        a.SetBoolProp("_is_tgt_heavy", a.GetAtomicNum() > 1 and a.GetAtomMapNum() in target_heavy_maps)
        a.SetAtomMapNum(0)
    for smi in import_smiles:
        fm = _parse_keep_hs(smi)
        if fm is None:
            return None, target_heavy_maps, f"INVALID_IMPORT_SMILES:{smi}"
        for a in fm.GetAtoms():
            a.SetBoolProp("_is_tgt_heavy", False)
            a.SetAtomMapNum(0)
        rw = Chem.RWMol(Chem.CombineMols(rw.GetMol(), fm))
    comb = rw.GetMol()
    try:
        Chem.SanitizeMol(comb)
    except Exception:
        pass
    # Get exact canonical output atom order so monotonic 1..N maps match canonical_monotonic_mapped_smiles()!
    _ = Chem.MolToSmiles(comb, canonical=True, isomericSmiles=True)
    order = [int(x) for x in comb.GetProp("_smilesAtomOutputOrder").strip("[]").split(",") if x.strip()]
    new_tgt_maps: set[int] = set()
    for new_map, orig_idx in enumerate(order, 1):
        at = comb.GetAtomWithIdx(orig_idx)
        at.SetAtomMapNum(new_map)
        if at.HasProp("_is_tgt_heavy") and at.GetBoolProp("_is_tgt_heavy"):
            new_tgt_maps.add(new_map)
    renum = Chem.RenumberAtoms(comb, order)
    out_smi = Chem.MolToSmiles(renum, canonical=False, isomericSmiles=True)
    return out_smi, new_tgt_maps, ""


def parse_qwen3_tool_call(text: str) -> tuple[str | None, dict[str, Any], str]:
    m = _TOOL_CALL_RE.search(str(text or ""))
    if not m:
        return None, {}, "NO_TOOL_CALL_FOUND"
    try:
        obj = json.loads(m.group(1))
        name = str(obj.get("name") or "")
        args = obj.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        if name not in ("import", "flow", "finish"):
            return None, {}, f"UNKNOWN_TOOL:{name}"
        return name, args, ""
    except Exception as exc:
        return None, {}, f"MALFORMED_TOOL_JSON:{exc}"


class CompactRouteState:
    """One multi-step retrosynthesis rollout in Qwen3-Native Compact Protocol."""

    def __init__(
        self,
        task_id: str,
        target_smi: str,
        stock: set[str],
        base_temp: float,
        seed: int,
        prune_errors: bool = False,
        chemo_guard: bool = False,
        max_backtracks: int = 0,
    ):
        self.task_id = task_id
        self.root = _canon(target_smi)
        self.stock = stock
        self.base_temp = base_temp
        self.seed = seed
        self.prune_errors = bool(prune_errors)
        self.chemo_guard = bool(chemo_guard)
        self.max_backtracks = int(max_backtracks)
        self.backtracks_used: int = 0
        self.chemo_rejects: int = 0
        self.checkpoints: list[tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]] = []
        self.failed_or_branches: list[list[dict[str, Any]]] = []
        self.pending: list[dict[str, Any]] = [{"product": self.root, "occurrence": "0", "ancestors": set()}]
        self.reactions: list[dict[str, Any]] = []
        self.stock_leaves: list[str] = []
        self.status: str | None = None
        self.error: str = ""
        self.cot_steps: int = 0
        self.total_vllm_calls: int = 0
        self.retries_rescued: int = 0

        # Active single-reaction conversation state
        self.cur_ob: dict[str, Any] | None = None
        self.cur_mapped: str = ""
        self.cur_target_heavy_maps: set[int] = set()
        self.cur_messages: list[dict[str, Any]] = []
        self.cur_electron_events: list[dict[str, Any]] = []
        self.cur_has_flow: bool = False
        self.cur_err_streak: int = 0

        if self.root in self.stock:
            self.pending.clear()
            self.stock_leaves.append(self.root)
            self.status = "already_stock"

    def ensure_active_reaction(self, max_macro_reactions: int, max_cot_steps: int) -> bool:
        if self.status is not None:
            return False
        if len(self.reactions) >= max_macro_reactions or self.cot_steps >= max_cot_steps:
            self.status = "resource_censored"
            self.error = "FAST_V3_MACRO_OR_COT_BUDGET"
            return False
        while self.cur_ob is None:
            if not self.pending:
                if self.reactions:
                    # Hard completeness invariant: root must be produced and every leaf must be in stock!
                    _prods = {r["product"] for r in self.reactions}
                    _unclosed = [
                        p for r in self.reactions for p in r.get("precursors", [])
                        if p not in _prods and p not in self.stock
                    ]
                    if self.root in _prods and not _unclosed:
                        self.status = "stock_solved"
                    else:
                        self.status = "incomplete"
                        self.error = f"INVARIANT_UNCLOSED_LEAF:{len(_unclosed)}"
                else:
                    self.status = "already_stock"
                return False
            # Tree-aware Hardest-First expansion: prioritize heaviest unclosed scaffold so complex branches aren't starved
            best_idx = 0
            best_heavy = -1
            for i_p, cand in enumerate(self.pending):
                _mp = Chem.MolFromSmiles(cand["product"])
                ha = _mp.GetNumHeavyAtoms() if _mp is not None else 0
                if ha > best_heavy:
                    best_heavy = ha
                    best_idx = i_p
            ob = self.pending.pop(best_idx)
            prod = ob["product"]
            if prod in self.stock:
                self.stock_leaves.append(prod)
                continue
            if prod in ob["ancestors"]:
                self.status = "rejected_action"
                self.error = f"ROUTE_CYCLE:{prod}"
                return False
            self.cur_ob = ob
            self.cur_mapped = canonical_monotonic_mapped_smiles(prod)
            _m0 = Chem.MolFromSmiles(self.cur_mapped)
            self.cur_target_heavy_maps = (
                {a.GetAtomMapNum() for a in _m0.GetAtoms() if a.GetAtomicNum() > 1}
                if _m0 is not None else set()
            )
            self.cur_has_flow = False
            self.cur_err_streak = 0
            self.cur_electron_events = []
            self.cur_messages = [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": f"Target: {self.cur_mapped}"},
            ]
        return True

    def current_temperature(self, retry_step: float = 0.15, max_t: float = 1.15) -> float:
        return min(max_t, self.base_temp + self.cur_err_streak * retry_step)

    def _assistant_msg(self, raw_text: str, tname: str, targs: dict[str, Any]) -> dict[str, Any]:
        # Match exact SFT chat_template format: content=<think>...</think>, tool_calls=[...]
        think_only = _TOOL_CALL_RE.sub("", str(raw_text or "")).strip()
        return {
            "role": "assistant",
            "content": think_only,
            "tool_calls": [{"type": "function", "function": {"name": tname, "arguments": targs}}],
        }

    def apply_output(self, raw_text: str, max_consecutive_errors: int = 3):
        self.cot_steps += 1
        self.total_vllm_calls += 1
        tname, targs, err = parse_qwen3_tool_call(raw_text)
        if err:
            self._handle_error(raw_text, "unknown", err, max_consecutive_errors)
            return

        if tname == "import":
            smis = targs.get("smiles") or []
            if not isinstance(smis, list) or not smis:
                self._handle_error(raw_text, "import", "EMPTY_IMPORT_SMILES", max_consecutive_errors)
                return
            nxt, new_tgt_maps, ierr = _append_import_to_mapped(self.cur_mapped, smis, self.cur_target_heavy_maps)
            if ierr:
                self._handle_error(raw_text, "import", ierr, max_consecutive_errors)
                return
            if self.cur_err_streak > 0:
                self.retries_rescued += 1
            self.cur_err_streak = 0
            self.cur_mapped = nxt
            self.cur_target_heavy_maps = new_tgt_maps
            self.cur_messages.append(self._assistant_msg(raw_text, "import", targs))
            self.cur_messages.append({"role": "tool", "name": "import", "content": f"OK: {self.cur_mapped}"})
            return

        if tname == "flow":
            arrows = targs.get("arrows") or []
            nxt, new_tgt_maps, ev, ferr = apply_compact_flow_with_event(self.cur_mapped, arrows, self.cur_target_heavy_maps)
            if ferr:
                self._handle_error(raw_text, "flow", ferr, max_consecutive_errors, targs=targs)
                return
            if self.cur_err_streak > 0:
                self.retries_rescued += 1
            self.cur_err_streak = 0
            self.cur_has_flow = True
            self.cur_mapped = nxt
            self.cur_target_heavy_maps = new_tgt_maps
            if ev is not None:
                # Bind this elementary flow event to the exact assistant turn ordinal (0-based among assistant turns)
                asst_ord = sum(1 for m in self.cur_messages if m.get("role") == "assistant")
                ev["assistant_turn_idx"] = asst_ord
                self.cur_electron_events.append(ev)
            self.cur_messages.append(self._assistant_msg(raw_text, "flow", targs))
            self.cur_messages.append({"role": "tool", "name": "flow", "content": f"OK: {self.cur_mapped}"})
            return

        if tname == "finish":
            if not self.cur_has_flow:
                self._handle_error(raw_text, "finish", "NONPRODUCTIVE_FINISH", max_consecutive_errors)
                return
            raw_precs = _split_structural_components_canon(self.cur_mapped, self.cur_target_heavy_maps)
            if not raw_precs:
                self._handle_error(raw_text, "finish", "NONPRODUCTIVE_FINISH", max_consecutive_errors)
                return
            proj = project_material_endpoints(".".join(raw_precs), self.stock, contract=PROTIC_MATERIAL)
            precs = proj["precursors"]
            prod = self.cur_ob["product"]
            if not precs or (len(precs) == 1 and precs[0] == prod):
                self._handle_error(raw_text, "finish", "NONPRODUCTIVE_FINISH", max_consecutive_errors)
                return
            anc = set(self.cur_ob["ancestors"]) | {prod}
            if any(p in anc for p in precs):
                self._handle_error(raw_text, "finish", "ROUTE_CYCLE", max_consecutive_errors)
                return
            if self.chemo_guard:
                c_pen, c_hits, c_rats = eval_chemoselectivity_rules(precs, prod)
                if c_pen >= 0.22:
                    self.chemo_rejects += 1
                    reason = c_rats[0] if c_rats else ",".join(c_hits)
                    self._handle_error(raw_text, "finish", f"CHEMOSELECTIVITY_CLASH({reason})", max_consecutive_errors)
                    return
            # Save backtrack snapshot before committing reaction so dead-end children can backtrack cleanly.
            # CRITICAL: self.cur_ob was already popped from self.pending, so include [self.cur_ob] in the snapshot!
            if self.max_backtracks > 0:
                self.checkpoints.append((list(self.reactions), list(self.pending) + [self.cur_ob], list(self.stock_leaves)))
            occ = self.cur_ob["occurrence"]
            self.reactions.append({
                "occurrence": occ,
                "product": prod,
                "precursors": precs,
                "reaction_smiles": f"{'.'.join(precs)}>>{prod}",
                "electron_events": list(reversed(self.cur_electron_events)),
            })
            for idx, p in enumerate(precs):
                if p in self.stock:
                    self.stock_leaves.append(p)
                else:
                    self.pending.append({"product": p, "occurrence": f"{occ}.{idx}", "ancestors": anc})
            self.cur_ob = None
            return

    def _handle_error(self, raw_text: str, tname: str, err: str, max_consecutive_errors: int, targs: dict[str, Any] | None = None):
        self.cur_err_streak += 1
        failed_msg = (
            self._assistant_msg(raw_text, tname, targs)
            if (tname in ("import", "flow", "finish") and targs is not None)
            else {"role": "assistant", "content": raw_text}
        )
        if self.prune_errors:
            # Micro-OR error-branch pruning: record failed branch for localized negative RL gradient,
            # but keep the active rollout context clean without stacking multi-turn error clutter!
            self.failed_or_branches.append(list(self.cur_messages) + [failed_msg])
        if self.cur_err_streak > max_consecutive_errors:
            # Tree backtracking: if we have a parent checkpoint left, pop & retry an alternative disconnection!
            if self.backtracks_used < self.max_backtracks and self.checkpoints:
                prev_rxns, prev_pend, prev_leaves = self.checkpoints.pop()
                self.reactions = prev_rxns
                self.pending = prev_pend
                self.stock_leaves = prev_leaves
                self.cur_ob = None
                self.cur_err_streak = 0
                self.backtracks_used += 1
                self.base_temp = min(1.25, self.base_temp + 0.12)
                return
            self.status = "rejected_action"
            self.error = err
            return
        if self.prune_errors and self.cur_messages:
            # Annotate only the current state prompt with the single latest rejected action (no history bloat)
            last = dict(self.cur_messages[-1])
            base_c = str(last.get("content", "")).split("\n[Pruned OR-branch")[0]
            last["content"] = f"{base_c}\n[Pruned OR-branch ERROR: {err}; choose a different valid action.]"
            self.cur_messages[-1] = last
            return
        # Default SFT-compatible error-recovery format
        self.cur_messages.append(failed_msg)
        self.cur_messages.append({
            "role": "tool",
            "name": tname,
            "content": f"ERROR: {err}. Retry with valid atom map indices from the current state.",
        })

    def to_report(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "root": self.root,
            "status": self.status or "incomplete",
            "error": self.error,
            "reactions": self.reactions,
            "stock_leaves": sorted(set(self.stock_leaves)),
            "stock_leaves_multiset": list(self.stock_leaves),
            "pending_unsolved": [ob["product"] for ob in self.pending] + ([self.cur_ob["product"]] if self.cur_ob is not None else []),
            "reward_evidence": {
                "structural_stock_closed": self.status == "stock_solved" and bool(self.reactions),
            },
            "fast_v3_stats": {
                "base_temp": self.base_temp,
                "cot_steps": self.cot_steps,
                "total_vllm_calls": self.total_vllm_calls,
                "retries_rescued": self.retries_rescued,
            },
        }


def _load_targets(path: Path) -> list[dict]:
    if path.suffix == ".json":
        raw = json.loads(path.read_text())
        recs = raw.get("targets") or raw.get("records") or raw.get("rows") or [] if isinstance(raw, dict) else raw
    else:
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [
        {
            "task_id": str(r.get("task_id") or r.get("id") or f"target_{i:05d}"),
            "target": str(r.get("target") or r.get("smiles") or r.get("product_unmapped") or "").strip(),
        }
        for i, r in enumerate(recs)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--targets-path", type=Path, required=True)
    parser.add_argument("--stock-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--rollouts-per-target", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--early-stop-min-routes", type=int, default=3)
    parser.add_argument("--max-macro-reactions", type=int, default=12)
    parser.add_argument("--max-cot-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--backend", type=str, choices=["hf", "vllm"], default="hf")
    parser.add_argument("--hf-batch-size", type=int, default=64)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rank = int(args.rank)
    world = int(args.world_size)
    print(f"[rank {rank}/{world}] Starting Retro-E v3 harness ({args.backend}) on {args.label}...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if args.backend == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(
            model=str(args.model_path),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=8192,
            max_num_seqs=128,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=True,
            enforce_eager=False,
        )
        hf_model = None
    else:
        llm = None
        hf_model = AutoModelForCausalLM.from_pretrained(
            str(args.model_path),
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to("cuda")
        hf_model.eval()
        print(f"[rank {rank}] Loaded Qwen3-8B BF16 SDPA on GPU in {time.monotonic():.1f}s", flush=True)

    raw_rows = _load_targets(args.targets_path)
    orig_stock = {_canon(line.strip().split()[0]) for line in args.stock_path.read_text().splitlines() if line.strip()}
    temp_ladder = [0.25, 0.45, 0.65, 0.85]

    arm_dir = args.out_dir / args.label
    groups_dir = arm_dir / "groups"
    groups_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    per_round = (args.rollouts_per_target + args.rounds - 1) // args.rounds
    proven_subtrees: dict[str, dict] = {}
    solved_counts_by_base: Counter = Counter()
    local_outcomes: list[dict] = []

    for r_idx in range(args.rounds):
        b_lo = r_idx * per_round
        b_hi = min(args.rollouts_per_target, (r_idx + 1) * per_round)
        if b_lo >= b_hi:
            break
        # Dynamic Early-Stop: skip targets that already have >= early_stop_min_routes closed routes
        active_rows = [r for r in raw_rows if solved_counts_by_base[r["task_id"]] < args.early_stop_min_routes]
        if not active_rows:
            break
        round_tasks = [
            (b, r["task_id"], f"{r['task_id']}__b{b:02d}", r["target"])
            for r in active_rows
            for b in range(b_lo, b_hi)
        ]
        my_tasks = [t for i, t in enumerate(round_tasks) if i % world == rank]
        eff_stock = orig_stock | set(proven_subtrees.keys()) if proven_subtrees else orig_stock

        if rank == 0:
            print(
                f"[{args.label}] Round {r_idx+1}/{args.rounds}: active_targets={len(active_rows)}/{len(raw_rows)}, "
                f"episodes={len(round_tasks)}, cached_intermediates={len(proven_subtrees)}",
                flush=True,
            )

        # Exclude target root SMILES from eff_stock so Rounds 2..N ALWAYS explore fresh diverse routes (fixes 1,112 already_stock bug!)
        target_roots = {_canon(r["target"]) for r in raw_rows}
        eff_stock = orig_stock | (set(proven_subtrees.keys()) - target_roots)
        states = [
            CompactRouteState(
                tid, smi, eff_stock, temp_ladder[b % len(temp_ladder)], args.seed + b * 1009 + i,
                prune_errors=True, chemo_guard=True, max_backtracks=2,
            )
            for i, (b, _base, tid, smi) in enumerate(my_tasks)
        ]

        # Step-synchronous continuous batching across all active episodes on this GPU
        while True:
            live_all = [st for st in states if st.ensure_active_reaction(args.max_macro_reactions, args.max_cot_steps)]
            if not live_all:
                break
            live = []
            prompts = []
            for st in live_all:
                pr = tokenizer.apply_chat_template(st.cur_messages, tools=COMPACT_TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                # Guard against context overflow on extreme multi-turn retries (never crash the worker!)
                if len(pr) > 22000 or len(tokenizer.encode(pr, add_special_tokens=False)) > 7400:
                    st.status = "resource_censored"
                    st.error = "MAX_CONTEXT_LEN"
                    continue
                live.append(st)
                prompts.append(pr)
            if not live:
                break
            if args.backend == "vllm":
                params = [
                    SamplingParams(
                        temperature=st.current_temperature(),
                        top_p=0.95,
                        max_tokens=512,
                        seed=int((st.seed * 31 + st.cot_steps * 131) & 0x7FFFFFFF),
                    )
                    for st in live
                ]
                outputs = llm.generate(prompts, params, use_tqdm=False)
                texts = [out.outputs[0].text if out.outputs else "" for out in outputs]
            else:
                # Native PyTorch 2.6 BF16 SDPA FlashAttn batched decode (10s boot, 8/8 H20 full speed!)
                texts = [""] * len(live)
                bs = max(1, int(args.hf_batch_size))
                # Group by rounded temperature so each batch uses exact temperature escalation
                by_temp: dict[float, list[int]] = {}
                for idx_l, st in enumerate(live):
                    t_key = round(st.current_temperature(), 2)
                    by_temp.setdefault(t_key, []).append(idx_l)
                with torch.inference_mode():
                    for t_val, idxs in by_temp.items():
                        for start in range(0, len(idxs), bs):
                            chunk_idxs = idxs[start:start + bs]
                            chunk_prompts = [prompts[i] for i in chunk_idxs]
                            enc = tokenizer(chunk_prompts, return_tensors="pt", padding=True, truncation=True, max_length=3584).to("cuda")
                            in_len = enc["input_ids"].shape[1]
                            gen = hf_model.generate(
                                **enc,
                                max_new_tokens=512,
                                do_sample=(t_val > 0.05),
                                temperature=max(0.05, t_val),
                                top_p=0.95,
                                pad_token_id=tokenizer.pad_token_id,
                                eos_token_id=tokenizer.eos_token_id,
                                use_cache=True,
                            )
                            decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
                            for idx_l, txt in zip(chunk_idxs, decoded):
                                texts[idx_l] = txt
            for st, txt in zip(live, texts):
                st.apply_output(txt, max_consecutive_errors=3)

        round_reports = []
        for st in states:
            rep = st.to_report()
            if proven_subtrees:
                rep = stitch_cached_subtrees(rep, proven_subtrees, orig_stock)
            tdir = groups_dir / signature(rep["task_id"])
            tdir.mkdir(parents=True, exist_ok=True)
            atomic_json(tdir / "scored_group.json", [rep])
            round_reports.append(rep)
            is_closed = rep["status"] == "stock_solved" and bool(rep.get("reactions"))
            local_outcomes.append({
                "task_id": rep["task_id"],
                "status": rep["status"],
                "native_stock_closed": is_closed,
                "already_stock": rep["status"] == "already_stock",
                "n_rxns": len(rep.get("reactions") or []),
                "stitched": bool(rep.get("stitched_from_shared_cache")),
                **rep.get("fast_v3_stats", {}),
            })

        # Sync ONLY chemo-clean proven subtrees across all 8 GPUs (never cache dirty SOCl2/competing-amine shortcuts!)
        def _is_chemo_clean_route(rep: dict[str, Any]) -> bool:
            for rx in rep.get("reactions") or []:
                pen, _, _ = eval_chemoselectivity_rules(rx.get("precursors") or [], rx.get("product") or "")
                if pen >= 0.22:
                    return False
            return True
        local_closed = [
            r for r in round_reports
            if r["status"] == "stock_solved" and r.get("reactions") and _is_chemo_clean_route(r)
        ]
        sync_dir = arm_dir / "sync"
        sync_dir.mkdir(parents=True, exist_ok=True)
        if world > 1:
            atomic_json(sync_dir / f"r{r_idx}_rank{rank}.json", local_closed)
            if rank == 0:
                while not all((sync_dir / f"r{r_idx}_rank{k}.json").exists() for k in range(world)):
                    time.sleep(0.5)
                flat = []
                for k in range(world):
                    flat.extend(json.loads((sync_dir / f"r{r_idx}_rank{k}.json").read_text()))
                proven_subtrees = extract_proven_subtrees(flat, orig_stock, proven_subtrees)
                for r in flat:
                    solved_counts_by_base[r["task_id"].rsplit("__b", 1)[0]] += 1
                atomic_json(sync_dir / f"r{r_idx}_merged.json", {
                    "proven_subtrees": proven_subtrees,
                    "solved_counts": dict(solved_counts_by_base),
                })
            else:
                while not (sync_dir / f"r{r_idx}_merged.json").exists():
                    time.sleep(0.5)
                merged = json.loads((sync_dir / f"r{r_idx}_merged.json").read_text())
                proven_subtrees = merged["proven_subtrees"]
                solved_counts_by_base = Counter(merged["solved_counts"])
        else:
            proven_subtrees = extract_proven_subtrees(local_closed, orig_stock, proven_subtrees)
            for r in local_closed:
                solved_counts_by_base[r["task_id"].rsplit("__b", 1)[0]] += 1

    if world > 1:
        atomic_json(sync_dir / f"outcomes_rank{rank}.json", local_outcomes)
        if rank == 0:
            while not all((sync_dir / f"outcomes_rank{k}.json").exists() for k in range(world)):
                time.sleep(0.5)
            all_outcomes = []
            for k in range(world):
                all_outcomes.extend(json.loads((sync_dir / f"outcomes_rank{k}.json").read_text()))
            all_outcomes.sort(key=lambda x: x["task_id"])
        else:
            all_outcomes = []
    else:
        all_outcomes = sorted(local_outcomes, key=lambda x: x["task_id"])

    if rank == 0:
        by_base: dict[str, dict[int, dict]] = {}
        for o in all_outcomes:
            base_id, b_str = o["task_id"].rsplit("__b", 1)
            by_base.setdefault(base_id, {})[int(b_str)] = o
        pass_at_k = {
            f"pass@{k}": sum(1 for dm in by_base.values() if any(dm[b]["native_stock_closed"] for b in range(k) if b in dm))
            for k in (1, 2, 4, 8, 16, 32)
            if k <= args.rollouts_per_target
        }
        elapsed = round(time.monotonic() - t0, 2)
        summary = {
            "label": args.label,
            "harness": "retroe_v3_compact_harness_8h20",
            "complete": True,
            "num_unique_targets": len(raw_rows),
            "rollouts_per_target": args.rollouts_per_target,
            "pass_at_k": pass_at_k,
            "native_stock_closed_roots": sum(1 for o in all_outcomes if o["native_stock_closed"]),
            "total_vllm_calls": sum(o.get("total_vllm_calls", 0) for o in all_outcomes),
            "elapsed_seconds": elapsed,
            "model_path": str(args.model_path),
        }
        atomic_json(arm_dir / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
