#!/usr/bin/env python3
"""Unified Compositional Reward AST & Co-Evolution State Runtime.

Single mtime-watched loader for `configs/coevolution_state.json`, executing:
  - Step-level mechanistic critics & constructive step bonuses
  - Route-level Compositional Reward AST (IF_REGIME / GATE / SOFTMIN / MIN / MAX / WEIGHTED_SUM / CLAMP / LEAF)
  - Bounded RL reward shaping weights & inference search-cost policy weights
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from .sandbox import (
    chiral_centers,
    compile_sandboxed,
    fsp3,
    mol_wt,
    parse_mol,
    ring_count,
    warhead_tags,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_STATE_PATH = ROOT_DIR / "configs" / "coevolution_state.json"

_CACHE_PATH: str = ""
_CACHE_MTIME: float = -1.0
_CACHE_COMPILED: dict[str, Any] = {}


def load_coevolution_state(state_path: Path | None = None) -> dict[str, Any]:
    """Load and compile unified coevolution_state.json with zero-cost mtime caching."""
    global _CACHE_PATH, _CACHE_MTIME, _CACHE_COMPILED
    p = Path(state_path) if state_path is not None else DEFAULT_STATE_PATH
    p_str = str(p)
    if not p.exists():
        return {"step_nodes": [], "route_map": {}, "reward_ast": None, "reward_policy": {}, "search_policy": {}}
    try:
        mt = os.path.getmtime(p)
    except OSError:
        return _CACHE_COMPILED if p_str == _CACHE_PATH else {}
    if p_str == _CACHE_PATH and mt == _CACHE_MTIME:
        return _CACHE_COMPILED

    doc = json.loads(p.read_text(encoding="utf-8"))
    step_nodes: list[dict[str, Any]] = []
    route_map: dict[str, dict[str, Any]] = {}

    for node in doc.get("step_critics") or []:
        if str(node.get("status", "active")) != "active":
            continue
        fn, _ = compile_sandboxed(str(node.get("code") or ""), "step")
        if fn is not None:
            step_nodes.append({"id": str(node["id"]), "weight": float(node.get("weight", 1.0)), "fn": fn})

    for node in doc.get("route_leaves") or []:
        if str(node.get("status", "active")) != "active":
            continue
        fn, _ = compile_sandboxed(str(node.get("code") or ""), "route")
        if fn is not None:
            nid = str(node["id"])
            route_map[nid] = {"id": nid, "weight": float(node.get("weight", 1.0)), "fn": fn}

    compiled = {
        "step_nodes": step_nodes,
        "route_map": route_map,
        "reward_ast": doc.get("reward_ast"),
        "reward_policy": dict(doc.get("reward_policy") or {}),
        "search_policy": dict(doc.get("search_policy") or {}),
    }
    _CACHE_PATH = p_str
    _CACHE_MTIME = mt
    _CACHE_COMPILED = compiled
    return compiled


def _check_regime(regime: str, root_mol: Any) -> bool:
    r = str(regime or "").lower()
    if r == "has_warhead":
        return bool(warhead_tags(root_mol))
    if r == "polycyclic_ge4":
        return ring_count(root_mol) >= 4
    if r == "high_fsp3":
        return fsp3(root_mol) >= 0.45
    if r == "chiral_ge2":
        return chiral_centers(root_mol) >= 2
    if r == "large_mw":
        return mol_wt(root_mol) >= 420.0
    return False


def _cmp(val: float, op: str, thresh: float) -> bool:
    if op == ">=":
        return val >= thresh
    if op == ">":
        return val > thresh
    if op == "<=":
        return val <= thresh
    if op == "<":
        return val < thresh
    return val >= thresh


def eval_reward_ast(
    ast_node: dict[str, Any],
    route_map: dict[str, dict[str, Any]],
    parsed_rxns: list[dict[str, Any]],
    root_mol: Any,
    leaf_mols: list[Any],
    leaf_cache: dict[str, float],
    trace: list[str],
    depth: int = 0,
) -> float:
    """Recursively evaluate a Compositional Reward AST node with memoized leaf programs."""
    if not isinstance(ast_node, dict) or depth > 12:
        return 0.0
    op = str(ast_node.get("op") or "").upper()

    if op == "CONST":
        return float(ast_node.get("value", 0.0))

    if op == "LEAF":
        nid = str(ast_node.get("node_id") or "")
        if nid not in leaf_cache:
            rec = route_map.get(nid)
            val = 0.0
            if rec is not None:
                try:
                    res = rec["fn"](parsed_rxns, root_mol, leaf_mols)
                    val = float(res[0]) if isinstance(res, tuple) and len(res) >= 1 else float(res)
                    val = max(-0.25, min(0.18, val)) * float(rec.get("weight", 1.0))
                except Exception:
                    val = 0.0
            leaf_cache[nid] = val
            if abs(val) > 1e-6:
                trace.append(f"LEAF:{nid}={val:+.3f}")
        return leaf_cache[nid]

    if op == "CLAMP":
        lo = float(ast_node.get("lo", -0.30))
        hi = float(ast_node.get("hi", 0.25))
        v = eval_reward_ast(ast_node.get("child") or {}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        return max(lo, min(hi, v))

    if op == "WEIGHTED_SUM":
        total = 0.0
        for item in ast_node.get("children") or []:
            if isinstance(item, dict) and "ast" in item:
                total += float(item.get("weight", 1.0)) * eval_reward_ast(item["ast"], route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
            elif isinstance(item, dict):
                total += eval_reward_ast(item, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        return total

    if op in ("MIN", "MAX"):
        vals = [eval_reward_ast(ch, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1) for ch in (ast_node.get("children") or [])]
        return (min(vals) if op == "MIN" else max(vals)) if vals else 0.0

    if op == "SOFTMIN":
        beta = max(0.5, float(ast_node.get("beta", 6.0)))
        vals = [eval_reward_ast(ch, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1) for ch in (ast_node.get("children") or [])]
        if not vals:
            return 0.0
        m = min(vals)
        ws = [math.exp(-beta * (v - m)) for v in vals]
        return sum(v * w for v, w in zip(vals, ws)) / max(1e-12, sum(ws))

    if op == "GATE":
        cond = ast_node.get("cond") or {}
        c_val = eval_reward_ast({"op": "LEAF", "node_id": str(cond.get("node_id") or "")}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        if _cmp(c_val, str(cond.get("op", ">=")), float(cond.get("thresh", -0.02))):
            trace.append(f"GATE_PASS:{cond.get('node_id')}")
            return eval_reward_ast(ast_node.get("then") or {"op": "CONST", "value": 0.0}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        trace.append(f"GATE_BLOCK:{cond.get('node_id')}")
        return eval_reward_ast(ast_node.get("else") or {"op": "CONST", "value": 0.0}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)

    if op == "IF_REGIME":
        reg = str(ast_node.get("regime") or "")
        if _check_regime(reg, root_mol):
            trace.append(f"REGIME:{reg}=T")
            return eval_reward_ast(ast_node.get("then") or {"op": "CONST", "value": 0.0}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)
        trace.append(f"REGIME:{reg}=F")
        return eval_reward_ast(ast_node.get("else") or {"op": "CONST", "value": 0.0}, route_map, parsed_rxns, root_mol, leaf_mols, leaf_cache, trace, depth + 1)

    return 0.0


def eval_coevolution_step(precursors: list[str], product: str, state_path: Path | None = None) -> tuple[float, float, list[str]]:
    """Evaluate all active step-level mechanistic critics & constructive step bonuses."""
    st = load_coevolution_state(state_path)
    nodes = st.get("step_nodes") or []
    if not nodes:
        return 0.0, 0.0, []
    pm = parse_mol(product)
    pms = [m for m in (parse_mol(s) for s in precursors) if m is not None]
    if pm is None or not pms:
        return 0.0, 0.0, []
    bonus, pen, hits = 0.0, 0.0, []
    for n in nodes:
        try:
            res = n["fn"](pms, pm)
            delta = float(res[0]) if isinstance(res, tuple) and len(res) >= 1 else float(res)
            delta = max(-0.45, min(0.18, delta)) * float(n.get("weight", 1.0))
            if delta > 1e-6:
                bonus += delta
                hits.append(f"+{n['id']}")
            elif delta < -1e-6:
                pen += abs(delta)
                hits.append(f"-{n['id']}")
        except Exception:
            continue
    return min(0.22, bonus), min(0.55, pen), hits


def eval_coevolution_route(rxns: list[dict[str, Any]], root_smi: str, leaf_smis: list[str], state_path: Path | None = None) -> tuple[float, list[str]]:
    """Evaluate the Compositional Reward AST over a full synthesis DAG."""
    st = load_coevolution_state(state_path)
    ast_root = st.get("reward_ast")
    if not isinstance(ast_root, dict) or not rxns:
        return 0.0, []
    root_mol = parse_mol(root_smi)
    if root_mol is None:
        return 0.0, []
    leaf_mols = [m for m in (parse_mol(s) for s in leaf_smis) if m is not None]
    parsed_rxns = []
    for r in rxns:
        pm = parse_mol(str(r.get("product") or ""))
        psmis = [str(s) for s in (r.get("precursors") or []) if s]
        pms = [m for m in (parse_mol(s) for s in psmis) if m is not None]
        if pm is not None and pms:
            parsed_rxns.append({"product_mol": pm, "precursor_mols": pms, "product_smi": str(r.get("product") or ""), "precursor_smis": psmis})
    if not parsed_rxns:
        return 0.0, []
    trace: list[str] = []
    val = eval_reward_ast(ast_root, st.get("route_map") or {}, parsed_rxns, root_mol, leaf_mols, {}, trace)
    return max(-0.30, min(0.25, float(val))), trace
