#!/usr/bin/env python3
"""Retro-E-Plan v4: True Triple-Gate Guided AND-OR Tree Search (Retro* Best-First Search).

At every unexpanded intermediate molecule M, Qwen3-8B generates K parallel 1-step
mechanistic electron-flow disconnections (using the exact native SFT multi-turn
import/flow/finish protocol). Every unique candidate step is immediately scored
in-process on GPU by our Zero-Leakage Triple Gate:
  1. Frozen CRN-JEPA PR18 elementary electron-flow feasibility critic
  2. In-process RetroChimera Top-10 macro-reaction feasibility scorer
  3. 22-rule declarative first-principles chemoselectivity library

Infeasible or chemoselectivity-clashing steps are heavily penalized/pruned at
step-level before expanding their children. Bottom-up Retro* DP guides expansion
along the highest-feasibility branches, and Top-B distinct acyclic stock-closed
routes are extracted ranked by Triple-Gate feasibility into the exact
`groups/<task_id>__bXX/scored_group.json` layout expected by `audit_best_of_b_chemcensor.py`.
Zero ChemCensor leakage.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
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
from mechet.qwen3_compact_protocol import (
    COMPACT_SYSTEM_PROMPT,
    COMPACT_TOOLS,
    apply_compact_flow_with_event,
    canonical_monotonic_mapped_smiles,
)
from mechet.route_materials import PROTIC_MATERIAL, project_material_endpoints
from scripts.retroe_v3_compact_harness_8h20 import (
    _TOOL_CALL_RE,
    _append_import_to_mapped,
    _canon,
    _load_targets,
    _split_structural_components_canon,
    parse_qwen3_tool_call,
)


def _load_stock(path: Path) -> set[str]:
    out: set[str] = set()
    with open(path) as f:
        for line in f:
            s = line.strip().split()[0] if line.strip() else ""
            if s:
                out.add(_canon(s))
    return out


def _heavy_atoms(smi: str) -> int:
    m = Chem.MolFromSmiles(smi)
    return int(m.GetNumHeavyAtoms()) if m is not None else 20


def _map_gate(val: float | None, lo: float, hi: float, default: float = 0.5) -> float:
    if val is None or not math.isfinite(float(val)):
        return default
    v = float(val)
    if v <= lo:
        return 0.0
    if v >= hi:
        return 1.0
    return (v - lo) / (hi - lo)


class SingleStepState:
    """One parallel 1-step mechanistic disconnection rollout for a single molecule."""

    def __init__(self, target_idx: int, product: str, stock: set[str], temp: float, seed: int):
        self.target_idx = target_idx
        self.product = product
        self.stock = stock
        self.base_temp = float(temp)
        self.seed = int(seed)
        self.mapped = canonical_monotonic_mapped_smiles(product)
        _m0 = Chem.MolFromSmiles(self.mapped)
        self.target_heavy_maps = (
            {a.GetAtomMapNum() for a in _m0.GetAtoms() if a.GetAtomicNum() > 1}
            if _m0 is not None else set()
        )
        self.has_flow = False
        self.err_streak = 0
        self.cot_steps = 0
        self.electron_events: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Target: {self.mapped}"},
        ]
        self.done = False
        self.precursors: list[str] | None = None

    def current_temperature(self) -> float:
        return min(1.20, self.base_temp + self.err_streak * 0.12)

    def _assistant_msg(self, raw_text: str, tname: str, targs: dict[str, Any]) -> dict[str, Any]:
        think_only = _TOOL_CALL_RE.sub("", str(raw_text or "")).strip()
        return {
            "role": "assistant",
            "content": think_only,
            "tool_calls": [{"type": "function", "function": {"name": tname, "arguments": targs}}],
        }

    def _fail(self, raw_text: str, tname: str, err: str, max_err: int = 2):
        self.err_streak += 1
        if self.err_streak > max_err:
            self.done = True
            return
        self.messages.append({"role": "assistant", "content": raw_text})
        self.messages.append({
            "role": "tool",
            "name": tname,
            "content": f"ERROR: {err}. Retry with valid atom map indices from the current state.",
        })

    def step(self, raw_text: str, max_cot: int = 10):
        self.cot_steps += 1
        tname, targs, err = parse_qwen3_tool_call(raw_text)
        if err:
            self._fail(raw_text, "unknown", err)
            return
        if not isinstance(targs, dict):
            self._fail(raw_text, tname or "unknown", "NON_DICT_TOOL_ARGS")
            return
        if tname == "import":
            smis = targs.get("smiles") or []
            if not isinstance(smis, list) or not smis:
                self._fail(raw_text, "import", "EMPTY_IMPORT_SMILES")
                return
            nxt, new_maps, ierr = _append_import_to_mapped(self.mapped, smis, self.target_heavy_maps)
            if ierr:
                self._fail(raw_text, "import", ierr)
                return
            self.err_streak = 0
            self.mapped = nxt
            self.target_heavy_maps = new_maps
            self.messages.append(self._assistant_msg(raw_text, "import", targs))
            self.messages.append({"role": "tool", "name": "import", "content": f"OK: {self.mapped}"})
        elif tname == "flow":
            arrows = targs.get("arrows") or []
            nxt, new_maps, ev, ferr = apply_compact_flow_with_event(self.mapped, arrows, self.target_heavy_maps)
            if ferr:
                self._fail(raw_text, "flow", ferr)
                return
            self.err_streak = 0
            self.has_flow = True
            self.mapped = nxt
            self.target_heavy_maps = new_maps
            if ev is not None:
                self.electron_events.append(ev)
            self.messages.append(self._assistant_msg(raw_text, "flow", targs))
            self.messages.append({"role": "tool", "name": "flow", "content": f"OK: {self.mapped}"})
        elif tname == "finish":
            if not self.has_flow:
                self._fail(raw_text, "finish", "NONPRODUCTIVE_FINISH")
                return
            raw_precs = _split_structural_components_canon(self.mapped, self.target_heavy_maps)
            if not raw_precs:
                self._fail(raw_text, "finish", "NONPRODUCTIVE_FINISH")
                return
            proj = project_material_endpoints(".".join(raw_precs), self.stock, contract=PROTIC_MATERIAL)
            precs = [p for p in proj["precursors"] if p]
            if not precs or (len(precs) == 1 and precs[0] == self.product) or (self.product in precs):
                self._fail(raw_text, "finish", "NONPRODUCTIVE_FINISH")
                return
            self.precursors = precs
            self.done = True
            return
        else:
            self._fail(raw_text, str(tname), "UNKNOWN_TOOL")
            return
        if self.cot_steps >= max_cot:
            self.done = True


@dataclass
class RxnNode:
    rxn_id: int
    product: str
    precursors: list[str]
    electron_events: list[dict[str, Any]]
    jepa_score: float | None = None
    macro_score: float | None = None
    chemo_pen: float = 0.0
    triple_score: float = 0.5
    step_cost: float = 1.0
    use_count: int = 0  # diversity penalty during multi-route search


@dataclass
class MolNode:
    smi: str
    in_stock: bool
    heavy_atoms: int
    expanded: bool = False
    children: list[RxnNode] = field(default_factory=list)
    v_star: float = math.inf   # min solved cost to buyables
    v_opt: float = math.inf    # optimistic Retro* cost (using h_val for unexpanded)
    h_val: float = 0.0


class AndOrSearchTree:
    """Retro* Best-First AND-OR Tree for a single target molecule."""

    def __init__(self, task_id: str, root_smi: str, stock: set[str], exclude_root_from_stock: bool = False):
        self.task_id = task_id
        self.root = _canon(root_smi)
        self.stock = stock
        self.exclude_root_from_stock = bool(exclude_root_from_stock)
        self.mols: dict[str, MolNode] = {}
        self.rxns: list[RxnNode] = []
        self.expansions_done = 0
        self.total_vllm_calls = 0
        self._get_or_create_mol(self.root)

    def _get_or_create_mol(self, smi: str) -> MolNode:
        c = _canon(smi)
        if c not in self.mols:
            in_s = (c in self.stock) and not (self.exclude_root_from_stock and c == self.root)
            ha = _heavy_atoms(c)
            h = 0.0 if in_s else max(0.05, 0.035 * ha)
            self.mols[c] = MolNode(
                smi=c,
                in_stock=in_s,
                heavy_atoms=ha,
                expanded=in_s,
                v_star=0.0 if in_s else math.inf,
                v_opt=0.0 if in_s else h,
                h_val=h,
            )
        return self.mols[c]

    def add_reactions(self, product: str, scored_rxns: list[RxnNode]):
        m = self._get_or_create_mol(product)
        m.expanded = True
        existing_keys = {tuple(sorted(r.precursors)) for r in m.children}
        for r in scored_rxns:
            canon_precs = [self._get_or_create_mol(p).smi for p in r.precursors]
            r.precursors = canon_precs
            key = tuple(sorted(canon_precs))
            if key in existing_keys:
                continue
            existing_keys.add(key)
            r.rxn_id = len(self.rxns)
            self.rxns.append(r)
            m.children.append(r)
        self.expansions_done += 1
        self.recompute_dp()

    def recompute_dp(self, diversity_bonus: float = 0.0):
        """Bellman-Ford bottom-up DP for exact solved cost (v_star) and optimistic Retro* cost (v_opt)."""
        for m in self.mols.values():
            if m.in_stock:
                m.v_star = 0.0
                m.v_opt = 0.0
            else:
                m.v_star = math.inf
                m.v_opt = m.h_val if not m.expanded else math.inf

        for _ in range(12):
            changed = False
            for m in self.mols.values():
                if m.in_stock or not m.children:
                    continue
                best_s = m.v_star
                best_o = math.inf
                for r in m.children:
                    c_s = r.step_cost + sum((self.mols[p].v_star if p in self.mols else math.inf) for p in r.precursors)
                    if c_s < best_s:
                        best_s = c_s
                    div_pen = diversity_bonus * r.use_count
                    c_o = r.step_cost + div_pen + sum((self.mols[p].v_opt if p in self.mols else math.inf) for p in r.precursors)
                    if c_o < best_o:
                        best_o = c_o
                if best_s < m.v_star - 1e-9:
                    m.v_star = best_s
                    changed = True
                if best_o < m.v_opt - 1e-9:
                    m.v_opt = best_o
                    changed = True
            if not changed:
                break

    def select_next_frontier(self) -> str | None:
        """Select the most promising unexpanded molecule along the best optimistic AND-OR branch."""
        root_m = self.mols[self.root]
        if root_m.in_stock:
            return None
        if not root_m.expanded:
            return self.root

        # If root is already solved, slightly penalize already-used reactions so we also explore diverse clean routes
        div_bonus = 1.2 if math.isfinite(root_m.v_star) else 0.0
        if div_bonus > 0.0:
            # Mark reactions on the current cheapest solved tree so frontier shifts to alternative branches
            stack = [self.root]
            seen_m = set()
            while stack:
                s = stack.pop()
                if s in seen_m or self.mols[s].in_stock:
                    continue
                seen_m.add(s)
                valid_r = [r for r in self.mols[s].children if all(math.isfinite(self.mols[p].v_star) for p in r.precursors)]
                if valid_r:
                    best_s_r = min(valid_r, key=lambda r: r.step_cost + sum(self.mols[p].v_star for p in r.precursors))
                    best_s_r.use_count += 1
                    stack.extend(best_s_r.precursors)
        self.recompute_dp(diversity_bonus=div_bonus)

        visited: set[str] = set()
        cur = root_m
        while True:
            if not cur.expanded and not cur.in_stock:
                return cur.smi
            if cur.smi in visited or not cur.children:
                break
            visited.add(cur.smi)
            # Pick best child reaction that still has at least one unexpanded descendant (if possible)
            best_r = None
            best_score = math.inf
            for r in cur.children:
                if any(p in visited for p in r.precursors):
                    continue
                # Prefer reactions that have an unexpanded descendant
                has_unexp = any((not self.mols[p].in_stock) and (not self.mols[p].expanded or math.isfinite(self.mols[p].v_opt)) for p in r.precursors)
                if not has_unexp:
                    continue
                val = r.step_cost + div_bonus * r.use_count + sum(self.mols[p].v_opt for p in r.precursors)
                if val < best_score:
                    best_score = val
                    best_r = r
            if best_r is None:
                break
            # Among unsolved/unexpanded precursors of best_r, pick the one with highest h_val (Hardest-First!)
            cands = [self.mols[p] for p in best_r.precursors if not self.mols[p].in_stock and p not in visited]
            unexp_cands = [c for c in cands if not c.expanded]
            if unexp_cands:
                unexp_cands.sort(key=lambda x: (-x.heavy_atoms, x.v_opt))
                return unexp_cands[0].smi
            # Otherwise descend into the unsolved or lowest-v_opt non-stock precursor that can reach unexpanded nodes
            cands.sort(key=lambda x: (0 if not math.isfinite(x.v_star) else 1, -x.heavy_atoms))
            if not cands:
                break
            cur = cands[0]

        # Fallback: pick any reachable unexpanded molecule with lowest heuristic/depth
        unexp = [m for m in self.mols.values() if not m.expanded and not m.in_stock]
        if not unexp:
            return None
        unexp.sort(key=lambda m: (m.heavy_atoms, m.smi))
        return unexp[0].smi

    def extract_top_routes(self, max_routes: int = 32, max_rxns_per_route: int = 12) -> list[tuple[float, list[dict[str, Any]], list[str]]]:
        """Extract up to `max_routes` distinct acyclic stock-closed routes ranked by lowest Triple-Gate cost."""
        self.recompute_dp(diversity_bonus=0.0)
        root_m = self.mols[self.root]
        if root_m.in_stock or not math.isfinite(root_m.v_star):
            return []

        # Memoized K-best bottom-up route extraction per MolNode (acyclic) with wall-clock guard
        k_sub = min(12, max_routes)
        memo: dict[tuple[str, int], list[tuple[float, list[RxnNode]]]] = {}
        deadline = time.time() + 15.0

        def _k_best_mol(smi: str, ancestors: frozenset[str], depth: int) -> list[tuple[float, list[RxnNode]]]:
            m = self.mols[smi]
            if m.in_stock:
                return [(0.0, [])]
            if depth >= max_rxns_per_route or not math.isfinite(m.v_star) or time.time() > deadline:
                return []
            mkey = (smi, depth)
            if mkey in memo:
                # Filter cached routes that would introduce a cycle with current ancestors
                return [
                    (c, rl) for (c, rl) in memo[mkey]
                    if all(r.product not in ancestors and all(p not in ancestors for p in r.precursors) for r in rl)
                ]
            new_anc = ancestors | {smi}
            candidates: list[tuple[float, list[RxnNode]]] = []
            # Sort child reactions by optimistic solved cost
            valid_children = [
                r for r in m.children
                if all(p not in new_anc and math.isfinite(self.mols[p].v_star) for p in r.precursors)
            ]
            valid_children.sort(key=lambda r: r.step_cost + sum(self.mols[p].v_star for p in r.precursors))
            for r in valid_children[:8]:
                if time.time() > deadline:
                    break
                child_lists: list[list[tuple[float, list[RxnNode]]]] = []
                ok = True
                for p in r.precursors:
                    sub = _k_best_mol(p, new_anc, depth + 1)
                    if not sub:
                        ok = False
                        break
                    child_lists.append(sub[:4])
                if not ok:
                    continue
                # Combine child subtrees (Cartesian product pruned to top k_sub)
                combos: list[tuple[float, list[RxnNode]]] = [(r.step_cost, [r])]
                for cl in child_lists:
                    nxt_combos: list[tuple[float, list[RxnNode]]] = []
                    for c_cost, c_rxns in combos:
                        for s_cost, s_rxns in cl:
                            if len(c_rxns) + len(s_rxns) <= max_rxns_per_route:
                                nxt_combos.append((c_cost + s_cost, c_rxns + s_rxns))
                    nxt_combos.sort(key=lambda x: x[0])
                    combos = nxt_combos[:k_sub]
                candidates.extend(combos)
            candidates.sort(key=lambda x: x[0])
            # Deduplicate by sorted reaction SMILES signature
            out: list[tuple[float, list[RxnNode]]] = []
            seen: set[tuple[str, ...]] = set()
            for cost, rxn_list in candidates:
                sig = tuple(sorted(f"{'.'.join(sorted(x.precursors))}>>{x.product}" for x in rxn_list))
                if sig in seen:
                    continue
                seen.add(sig)
                out.append((cost, rxn_list))
                if len(out) >= (max_routes if depth == 0 else k_sub):
                    break
            if time.time() <= deadline:
                memo[mkey] = out
            return out

        raw_routes = _k_best_mol(self.root, frozenset(), 0)
        # Bottleneck-first + conciseness ranking so clean 2-4 step routes beat noisy 6-step routes!
        raw_routes.sort(key=lambda x: (max(r.step_cost for r in x[1]) * 1.5 + x[0] + 0.15 * len(x[1])) if x[1] else 1e9)
        verified: list[tuple[float, list[dict[str, Any]], list[str]]] = []
        for cost, rxn_list in raw_routes:
            if not rxn_list:
                continue
            # Assign tree occurrences & verify hard completeness invariant
            rxn_dicts: list[dict[str, Any]] = []
            prods = {r.product for r in rxn_list}
            if self.root not in prods:
                continue
            leaves: list[str] = []
            unclosed = False
            for idx, r in enumerate(rxn_list):
                for p in r.precursors:
                    if p not in prods:
                        if p in self.stock:
                            leaves.append(p)
                        else:
                            unclosed = True
                            break
                if unclosed:
                    break
                rxn_dicts.append({
                    "occurrence": f"0.{idx}" if idx > 0 else "0",
                    "product": r.product,
                    "precursors": list(r.precursors),
                    "reaction_smiles": f"{'.'.join(r.precursors)}>>{r.product}",
                    "electron_events": r.electron_events,
                    "triple_gate": {
                        "jepa": r.jepa_score,
                        "macro": r.macro_score,
                        "chemo_pen": r.chemo_pen,
                        "triple_score": r.triple_score,
                        "step_cost": r.step_cost,
                    },
                })
            if unclosed or not rxn_dicts:
                continue
            verified.append((cost, rxn_dicts, leaves))
            if len(verified) >= max_routes:
                break
        return verified


def _load_jepa_scorer(ckpt_path: Path | None):
    if ckpt_path is None or not ckpt_path.exists():
        return None
    import torch
    jepa_src = "/aaa/fionafyang/buddy1/whaleywang/CRN-JEPA-pr18/src"
    if jepa_src not in sys.path:
        sys.path.insert(0, jepa_src)
    from scripts.pr116_jepa_teacher import load_teacher
    model = load_teacher({"checkpoint": str(ckpt_path)})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = model.policy.to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    print(f"[TripleGate] CRN-JEPA loaded on {device} from {ckpt_path}", flush=True)
    return policy


def _score_candidates_triple_gate(
    cands: list[tuple[int, str, list[str], list[dict[str, Any]]]],
    jepa_policy,
    macro_scorer,
) -> list[RxnNode]:
    """Batch-score all candidate 1-step reactions with CRN-JEPA + RetroChimera + 22-Rule Chemoselectivity."""
    if not cands:
        return []
    n = len(cands)
    # 1. CRN-JEPA elementary electron-flow scoring (batched on GPU)
    jepa_scores: list[float | None] = [None] * n
    if jepa_policy is not None:
        from scripts.pr116_jepa_teacher import predict as jepa_predict
        queries = []
        owners = []
        for idx, (_t, _prod, _precs, evs) in enumerate(cands):
            for ev in evs:
                queries.append({"electron_events": [ev]})
                owners.append(idx)
        if queries:
            try:
                raw_sc = jepa_predict({"batch_size": 32, "threads": 2}, queries, policy=jepa_policy)
                grouped: dict[int, list[float]] = {}
                for idx, sc in zip(owners, raw_sc):
                    if sc is not None and math.isfinite(float(sc)) and float(sc) > 0.0:
                        grouped.setdefault(idx, []).append(float(sc))
                for idx, vals in grouped.items():
                    jepa_scores[idx] = math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))
            except Exception as exc:
                print(f"[TripleGate] JEPA batch warn: {exc}", flush=True)

    # 2. RetroChimera Top-10 macro-reaction feasibility scoring (in-process GPU, cached per product)
    macro_scores: list[float | None] = [None] * n
    if macro_scorer is not None:
        try:
            rxn_reqs = [{"product": prod, "precursors": precs} for (_t, prod, precs, _evs) in cands]
            m_sc = macro_scorer.score_reactions(rxn_reqs)
            for idx, v in enumerate(m_sc):
                macro_scores[idx] = float(v)
        except Exception as exc:
            print(f"[TripleGate] Macro batch warn: {exc}", flush=True)

    # 3. 22-Rule chemoselectivity gate + Triple-Gate cost fusion
    nodes: list[RxnNode] = []
    for idx, (_t, prod, precs, evs) in enumerate(cands):
        c_pen, _hits, _rats = eval_chemoselectivity_rules(precs, prod)
        strat = eval_strategic_step_shaping(precs, prod)
        c_pen = min(0.65, float(c_pen) + strat["naked_reagent_penalty"])
        g_chemo = max(0.0, 1.0 - float(c_pen))
        g_jepa = _map_gate(jepa_scores[idx], 0.35, 0.85, default=0.55)
        if macro_scorer is not None:
            g_macro = _map_gate(macro_scores[idx], 0.30, 0.80, default=0.50)
            # Geometric-weighted triple gate (bottleneck-sensitive!)
            triple = g_chemo * (0.45 * g_jepa + 0.55 * g_macro)
            hard_clash = (c_pen >= 0.22) or (g_macro < 0.15) or (g_jepa < 0.20)
        else:
            triple = g_chemo * g_jepa
            hard_clash = (c_pen >= 0.22) or (g_jepa < 0.20)
        # Apply hot-reloaded strategic shaping: penalize atom-nibbling, reward core-splitting!
        cost = -math.log(max(0.015, triple)) + (3.5 if hard_clash else 0.0) + 2.0 * strat["nibble_penalty"] - 1.5 * strat["core_split_bonus"]
        cost = max(0.02, cost)
        nodes.append(RxnNode(
            rxn_id=-1,
            product=prod,
            precursors=precs,
            electron_events=evs,
            jepa_score=jepa_scores[idx],
            macro_score=macro_scores[idx],
            chemo_pen=float(c_pen),
            triple_score=float(triple),
            step_cost=float(cost),
        ))
    return nodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--targets-path", type=Path, required=True)
    ap.add_argument("--stock-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--jepa-checkpoint", type=Path, default=None)
    ap.add_argument("--enable-macro-scorer", action="store_true")
    ap.add_argument("--macro-server-url", type=str, default="", help="Optional localhost HTTP RetroChimera server URL (avoids vLLM/scipy ABI clash)")
    ap.add_argument("--macro-top-k", type=int, default=10)
    ap.add_argument("--max-expansions", type=int, default=20, help="Max molecule node expansions per target")
    ap.add_argument("--k-candidates", type=int, default=8, help="Parallel 1-step mechanistic samples per expanded molecule")
    ap.add_argument("--max-cot-per-step", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--max-routes-out", type=int, default=32)
    ap.add_argument("--hard-prune-macro", type=float, default=0.0, help="If >0, hard-prune candidate steps with RetroChimera macro_score < threshold")
    ap.add_argument("--hard-prune-jepa", type=float, default=0.0, help="If >0, hard-prune candidate steps with CRN-JEPA score < threshold")
    ap.add_argument("--hard-prune-chemo", type=float, default=1.0, help="If <1, hard-prune candidate steps with chemo_pen >= threshold")
    ap.add_argument("--gpu-mem-util", type=float, default=0.70)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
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
        f"[rank {args.rank}/{args.world_size}] Retro-E v4 Triple-Gate AND-OR Search on {args.label}: "
        f"my_targets={len(my_rows)}/{len(raw_rows)}, max_exp={args.max_expansions}, K={args.k_candidates}",
        flush=True,
    )

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True, local_files_only=True)
    llm = LLM(
        model=str(args.model_path),
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=float(args.gpu_mem_util),
        max_model_len=6144,
        trust_remote_code=True,
    )

    jepa_policy = _load_jepa_scorer(args.jepa_checkpoint)
    macro_scorer = None
    if args.macro_server_url:
        import urllib.request

        class _HttpMacroScorer:
            def __init__(self, url: str):
                self.url = url.rstrip("/") + "/score"

            def score_reactions(self, reactions: list[dict[str, Any]]) -> list[float]:
                if not reactions:
                    return []
                req = urllib.request.Request(
                    self.url,
                    data=json.dumps({"reactions": reactions}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return [float(x) for x in data["scores"]]

        macro_scorer = _HttpMacroScorer(args.macro_server_url)
        print(f"[rank {args.rank}] Connected to RetroChimera HTTP scorer at {args.macro_server_url}", flush=True)
    elif args.enable_macro_scorer:
        try:
            from mechet.macro_feasibility_v1 import RetroChimeraMacroScorer
            macro_scorer = RetroChimeraMacroScorer(device="cuda", top_k=args.macro_top_k)
        except Exception as exc:
            print(f"[rank {args.rank}] WARN: RetroChimeraMacroScorer unavailable ({exc}); running JEPA+22-Rule gate.", flush=True)

    trees = [AndOrSearchTree(r["task_id"], r["target"], orig_stock) for r in my_rows]
    temp_ladder = [0.35, 0.50, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15]

    for exp_iter in range(args.max_expansions):
        # 1. Pick next best-first frontier molecule for every active tree on this GPU
        frontier_batch: list[tuple[int, str]] = []
        for t_idx, tr in enumerate(trees):
            if tr.expansions_done >= args.max_expansions:
                continue
            smi = tr.select_next_frontier()
            if smi is not None:
                frontier_batch.append((t_idx, smi))
        if not frontier_batch:
            break

        # 2. Spawn K parallel 1-step mechanistic states per frontier molecule
        states: list[SingleStepState] = []
        for t_idx, smi in frontier_batch:
            for k in range(args.k_candidates):
                states.append(SingleStepState(
                    t_idx, smi, orig_stock,
                    temp=temp_ladder[k % len(temp_ladder)],
                    seed=args.seed + exp_iter * 1009 + t_idx * 37 + k,
                ))

        # 3. Step-synchronous continuous batching for all 1-step reactions
        while True:
            live = [st for st in states if not st.done]
            if not live:
                break
            prompts = []
            live_valid = []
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
            outs = llm.generate(prompts, sp_list, use_tqdm=False)
            for st, out in zip(live_valid, outs):
                txt = out.outputs[0].text if out.outputs else ""
                trees[st.target_idx].total_vllm_calls += 1
                st.step(txt, max_cot=args.max_cot_per_step)

        # 4. Collect unique valid 1-step reactions per (target_idx, product) and score with Triple Gate
        raw_cands: list[tuple[int, str, list[str], list[dict[str, Any]]]] = []
        seen_per_node: dict[tuple[int, str], set[tuple[str, ...]]] = {}
        for st in states:
            if st.precursors:
                key = (st.target_idx, st.product)
                psig = tuple(sorted(st.precursors))
                s_set = seen_per_node.setdefault(key, set())
                if psig not in s_set:
                    s_set.add(psig)
                    raw_cands.append((st.target_idx, st.product, st.precursors, list(reversed(st.electron_events))))

        scored_nodes = _score_candidates_triple_gate(raw_cands, jepa_policy, macro_scorer)
        by_node: dict[tuple[int, str], list[RxnNode]] = {}
        for (t_idx, prod, _precs, _evs), rnode in zip(raw_cands, scored_nodes):
            # Hard step-level bottleneck pruning: discard clearly infeasible / chemoselectivity-clashing steps
            if args.hard_prune_chemo < 1.0 and rnode.chemo_pen >= args.hard_prune_chemo:
                continue
            if args.hard_prune_jepa > 0.0 and rnode.jepa_score is not None and rnode.jepa_score < args.hard_prune_jepa:
                continue
            if args.hard_prune_macro > 0.0 and rnode.macro_score is not None and rnode.macro_score < args.hard_prune_macro:
                continue
            by_node.setdefault((t_idx, prod), []).append(rnode)

        for t_idx, smi in frontier_batch:
            rlist = by_node.get((t_idx, smi), [])
            rlist.sort(key=lambda r: r.step_cost)
            trees[t_idx].add_reactions(smi, rlist)

        if args.rank == 0 and (exp_iter + 1) % 4 == 0:
            solved_now = sum(1 for tr in trees if math.isfinite(tr.mols[tr.root].v_star))
            print(
                f"[{args.label} rank 0] iter {exp_iter+1}/{args.max_expansions}: "
                f"frontier={len(frontier_batch)}, new_rxns={len(scored_nodes)}, "
                f"rank0_solved={solved_now}/{len(trees)}, elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    # 5. Extract Top-B ranked solved routes per target and write scored_group.json
    rank_solved_targets = 0
    rank_total_routes = 0
    rank_vllm_calls = 0
    for tr in trees:
        rank_vllm_calls += tr.total_vllm_calls
        routes = tr.extract_top_routes(max_routes=args.max_routes_out)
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

    # Sync across ranks & write summary.json on rank 0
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
        tot_solved = 0
        tot_routes = 0
        tot_calls = 0
        for df in done_files:
            d = json.loads(df.read_text())
            tot_solved += d["solved_targets"]
            tot_routes += d["total_routes"]
            tot_calls += d["total_vllm_calls"]
        summary = {
            "label": args.label,
            "harness": "retroe_v4_triple_gate_andor_search",
            "complete": True,
            "num_unique_targets": len(raw_rows),
            "max_expansions": args.max_expansions,
            "k_candidates": args.k_candidates,
            "max_routes_out": args.max_routes_out,
            "solved_targets": tot_solved,
            "native_stock_closed_routes": tot_routes,
            "total_vllm_calls": tot_calls,
            "elapsed_seconds": round(time.time() - t0, 2),
            "model_path": str(args.model_path),
            "jepa_enabled": jepa_policy is not None,
            "macro_enabled": macro_scorer is not None,
        }
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
