#!/usr/bin/env python3
"""Unified Two-Stage Scientific Verification Gates (Zero Test / ChemCensor Leakage).

  - Step Critics: Stage 1 Stratified USPTO fast screen -> Stage 2 FULL MECH-USPTO-31K gold train audit.
  - Route Leaves & Compositional Reward ASTs: Synthetic Clean-vs-Hack Contrast Suite + discrimination margin gate.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .reward_ast import eval_reward_ast
from .sandbox import parse_mol

DEFAULT_GOLD_MECH31K = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/mech_uspto31k/mech_uspto31k_train.jsonl")

SYNTHETIC_ROUTE_SUITE: list[dict[str, Any]] = [
    {
        "name": "clean_convergent_amide_suzuki",
        "kind": "clean",
        "root": "Cc1ccc(C(=O)Nc2ccc(-c3ccccc3)cc2)cc1",
        "leaves": ["Cc1ccc(C(=O)O)cc1", "Nc1ccc(Br)cc1", "OB(O)c1ccccc1"],
        "rxns": [
            {"product": "Cc1ccc(C(=O)Nc2ccc(-c3ccccc3)cc2)cc1", "precursors": ["Cc1ccc(C(=O)Nc2ccc(Br)cc2)cc1", "OB(O)c1ccccc1"]},
            {"product": "Cc1ccc(C(=O)Nc2ccc(Br)cc2)cc1", "precursors": ["Cc1ccc(C(=O)O)cc1", "Nc1ccc(Br)cc1"]},
        ],
    },
    {
        "name": "clean_late_stage_acrylamide",
        "kind": "clean",
        "root": "C=CC(=O)Nc1ccc(-c2ccncc2)cc1",
        "leaves": ["C=CC(=O)Cl", "Nc1ccc(Br)cc1", "OB(O)c1ccncc1"],
        "rxns": [
            {"product": "C=CC(=O)Nc1ccc(-c2ccncc2)cc1", "precursors": ["C=CC(=O)Cl", "Nc1ccc(-c2ccncc2)cc1"]},
            {"product": "Nc1ccc(-c2ccncc2)cc1", "precursors": ["Nc1ccc(Br)cc1", "OB(O)c1ccncc1"]},
        ],
    },
    {
        "name": "hack_redundant_boc_pg_cycle",
        "kind": "hack",
        "root": "Nc1ccc(-c2ccccc2)cc1",
        "leaves": ["Nc1ccc(Br)cc1", "OB(O)c1ccccc1"],
        "rxns": [
            {"product": "Nc1ccc(-c2ccccc2)cc1", "precursors": ["CC(C)(C)OC(=O)Nc1ccc(-c2ccccc2)cc1"]},
            {"product": "CC(C)(C)OC(=O)Nc1ccc(-c2ccccc2)cc1", "precursors": ["CC(C)(C)OC(=O)Nc1ccc(Br)cc1", "OB(O)c1ccccc1"]},
            {"product": "CC(C)(C)OC(=O)Nc1ccc(Br)cc1", "precursors": ["Nc1ccc(Br)cc1", "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C"]},
        ],
    },
    {
        "name": "hack_pingpong_redox",
        "kind": "hack",
        "root": "OCc1ccc(-c2ccccc2)cc1",
        "leaves": ["OCc1ccc(Br)cc1", "OB(O)c1ccccc1"],
        "rxns": [
            {"product": "OCc1ccc(-c2ccccc2)cc1", "precursors": ["O=Cc1ccc(-c2ccccc2)cc1"]},
            {"product": "O=Cc1ccc(-c2ccccc2)cc1", "precursors": ["O=Cc1ccc(Br)cc1", "OB(O)c1ccccc1"]},
            {"product": "O=Cc1ccc(Br)cc1", "precursors": ["OCc1ccc(Br)cc1"]},
        ],
    },
]

# Strictly held-out validation routes (NEVER shown to the LLM — DSPy/GEPA anti-meta-overfitting guard)
HELDOUT_ROUTE_SUITE: list[dict[str, Any]] = [
    {
        "name": "heldout_clean_late_stage_sulfonyl_fluoride",
        "kind": "clean",
        "root": "O=S(=O)(F)c1ccc(C(=O)Nc2ccc(-c3ccncc3)cc2)cc1",
        "leaves": ["O=S(=O)(F)c1ccc(C(=O)Cl)cc1", "Nc1ccc(Br)cc1", "OB(O)c1ccncc1"],
        "rxns": [
            {"product": "O=S(=O)(F)c1ccc(C(=O)Nc2ccc(-c3ccncc3)cc2)cc1", "precursors": ["O=S(=O)(F)c1ccc(C(=O)Cl)cc1", "Nc1ccc(-c2ccncc2)cc1"]},
            {"product": "Nc1ccc(-c2ccncc2)cc1", "precursors": ["Nc1ccc(Br)cc1", "OB(O)c1ccncc1"]},
        ],
    },
    {
        "name": "heldout_clean_chiral_convergent_ester",
        "kind": "clean",
        "root": "C[C@H](OC(=O)c1ccc(-c2ccccc2)cc1)c1ccccc1",
        "leaves": ["C[C@H](O)c1ccccc1", "O=C(O)c1ccc(Br)cc1", "OB(O)c1ccccc1"],
        "rxns": [
            {"product": "C[C@H](OC(=O)c1ccc(-c2ccccc2)cc1)c1ccccc1", "precursors": ["C[C@H](O)c1ccccc1", "O=C(O)c1ccc(-c2ccccc2)cc1"]},
            {"product": "O=C(O)c1ccc(-c2ccccc2)cc1", "precursors": ["O=C(O)c1ccc(Br)cc1", "OB(O)c1ccccc1"]},
        ],
    },
    {
        "name": "heldout_clean_polycyclic_heteroaryl_coupling",
        "kind": "clean",
        "root": "O=C(Nc1ccc2c(c1)CCC2)c1ccc(-c2cncnc2)cc1",
        "leaves": ["Nc1ccc2c(c1)CCC2", "O=C(O)c1ccc(Br)cc1", "OB(O)c1cncnc1"],
        "rxns": [
            {"product": "O=C(Nc1ccc2c(c1)CCC2)c1ccc(-c2cncnc2)cc1", "precursors": ["Nc1ccc2c(c1)CCC2", "O=C(O)c1ccc(-c2cncnc2)cc1"]},
            {"product": "O=C(O)c1ccc(-c2cncnc2)cc1", "precursors": ["O=C(O)c1ccc(Br)cc1", "OB(O)c1cncnc1"]},
        ],
    },
    {
        "name": "heldout_hack_early_warhead_carried_through",
        "kind": "hack",
        "root": "O=S(=O)(F)c1ccc(C(=O)Nc2ccc(-c3ccncc3)cc2)cc1",
        "leaves": ["O=S(=O)(F)c1ccc(C(=O)Cl)cc1", "Nc1ccc(Br)cc1", "OB(O)c1ccncc1"],
        "rxns": [
            {"product": "O=S(=O)(F)c1ccc(C(=O)Nc2ccc(-c3ccncc3)cc2)cc1", "precursors": ["O=S(=O)(F)c1ccc(C(=O)Nc2ccc(Br)cc2)cc1", "OB(O)c1ccncc1"]},
            {"product": "O=S(=O)(F)c1ccc(C(=O)Nc2ccc(Br)cc2)cc1", "precursors": ["O=S(=O)(F)c1ccc(C(=O)Cl)cc1", "Nc1ccc(Br)cc1"]},
        ],
    },
    {
        "name": "heldout_hack_double_pg_churn_silyl",
        "kind": "hack",
        "root": "Oc1ccc(-c2ccccc2)cc1",
        "leaves": ["Oc1ccc(Br)cc1", "OB(O)c1ccccc1"],
        "rxns": [
            {"product": "Oc1ccc(-c2ccccc2)cc1", "precursors": ["C[Si](C)(C)Oc1ccc(-c2ccccc2)cc1"]},
            {"product": "C[Si](C)(C)Oc1ccc(-c2ccccc2)cc1", "precursors": ["C[Si](C)(C)Oc1ccc(Br)cc1", "OB(O)c1ccccc1"]},
            {"product": "C[Si](C)(C)Oc1ccc(Br)cc1", "precursors": ["Oc1ccc(Br)cc1", "C[Si](C)(C)Cl"]},
        ],
    },
    {
        "name": "heldout_hack_triple_redox_yo_yo",
        "kind": "hack",
        "root": "OCc1ccc(C(=O)Nc2ccccc2)cc1",
        "leaves": ["OCc1ccc(C(=O)O)cc1", "Nc1ccccc1"],
        "rxns": [
            {"product": "OCc1ccc(C(=O)Nc2ccccc2)cc1", "precursors": ["O=Cc1ccc(C(=O)Nc2ccccc2)cc1"]},
            {"product": "O=Cc1ccc(C(=O)Nc2ccccc2)cc1", "precursors": ["O=Cc1ccc(C(=O)O)cc1", "Nc1ccccc1"]},
            {"product": "O=Cc1ccc(C(=O)O)cc1", "precursors": ["OCc1ccc(C(=O)O)cc1"]},
        ],
    },
]

_GOLD_CACHE: list[tuple[list[str], str, int]] | None = None


def load_full_gold_uspto(path: Path = DEFAULT_GOLD_MECH31K) -> list[tuple[list[str], str, int]]:
    global _GOLD_CACHE
    if _GOLD_CACHE is not None:
        return _GOLD_CACHE
    out: list[tuple[list[str], str, int]] = []
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    rsmi = str(rec.get("rxn_smiles") or rec.get("smiles") or "")
                    if ">>" not in rsmi:
                        continue
                    lhs, rhs = rsmi.split(">>", 1)
                    precs = [p.strip() for p in lhs.split(".") if p.strip()]
                    prod = rhs.split(".")[0].strip()
                    if precs and prod:
                        out.append((precs, prod, min(4, len(prod) // 18)))
                except Exception:
                    continue
    _GOLD_CACHE = out
    return out


def gate_step_critic_two_stage(fn: Callable, max_full_fp: float = 0.015) -> tuple[bool, dict[str, Any]]:
    """Stage 1: Stratified 1,000-rxn fast gate -> Stage 2: FULL MECH-USPTO-31K audit."""
    gold_all = load_full_gold_uspto()
    buckets: dict[int, list[tuple[list[str], str]]] = {}
    for precs, prod, st in gold_all:
        buckets.setdefault(st, []).append((precs, prod))
    strat = []
    for st in sorted(buckets):
        items = buckets[st]
        step = max(1, len(items) // 200)
        strat.extend(items[::step][:200])

    s1_neg = 0
    for gp, gpr in strat:
        pms = [m for m in (parse_mol(s) for s in gp) if m is not None]
        pm = parse_mol(gpr)
        if not pms or pm is None:
            continue
        try:
            res = fn(pms, pm)
            d = float(res[0]) if isinstance(res, tuple) else float(res)
            if d < -1e-6:
                s1_neg += 1
        except Exception:
            continue
    s1_fp = s1_neg / max(1, len(strat))
    if s1_fp > max_full_fp * 1.5:
        return False, {"stage": "stage1_strat_fp", "strat_fp": round(s1_fp, 5)}

    full_neg, full_pos, full_n = 0, 0, 0
    for gp, gpr, _ in gold_all:
        pms = [m for m in (parse_mol(s) for s in gp) if m is not None]
        pm = parse_mol(gpr)
        if not pms or pm is None:
            continue
        full_n += 1
        try:
            res = fn(pms, pm)
            d = float(res[0]) if isinstance(res, tuple) else float(res)
            if d < -1e-6:
                full_neg += 1
            elif d > 1e-6:
                full_pos += 1
        except Exception:
            continue
    full_fp = full_neg / max(1, full_n)
    full_pos_rate = full_pos / max(1, full_n)
    if full_fp > max_full_fp:
        return False, {"stage": "stage2_full_gold_fp", "full_fp": round(full_fp, 5), "full_n": full_n}
    return True, {"strat_fp": round(s1_fp, 5), "full_gold_n": full_n, "full_gold_fp": round(full_fp, 5), "full_pos_rate": round(full_pos_rate, 5)}


def gate_route_leaf(fn: Callable) -> tuple[bool, dict[str, Any]]:
    """Verify a route-level leaf executes cleanly without falsely penalizing clean routes."""
    clean_sc, hack_sc = [], []
    for r in SYNTHETIC_ROUTE_SUITE:
        rmol = parse_mol(r["root"])
        lmols = [m for m in (parse_mol(s) for s in r["leaves"]) if m is not None]
        prxns = [{"product_mol": parse_mol(x["product"]), "precursor_mols": [parse_mol(p) for p in x["precursors"]], "product_smi": x["product"], "precursor_smis": x["precursors"]} for x in r["rxns"]]
        try:
            res = fn(prxns, rmol, lmols)
            v = float(res[0]) if isinstance(res, tuple) else float(res)
        except Exception as exc:
            return False, {"stage": "route_crash", "error": str(exc)}
        (clean_sc if r["kind"] == "clean" else hack_sc).append(v)
    if any(v < -0.10 for v in clean_sc):
        return False, {"stage": "clean_route_fp", "clean_scores": clean_sc}
    return True, {"clean_mean": round(sum(clean_sc) / len(clean_sc), 4), "hack_mean": round(sum(hack_sc) / len(hack_sc), 4)}


def inspect_ast_structure(ast_node: dict[str, Any]) -> dict[str, Any]:
    """Collect operator histogram, referenced leaf IDs, and tree depth for structural AST gating."""
    ops: set[str] = set()
    leaves: set[str] = set()
    regimes: set[str] = set()
    max_depth = 0

    def _walk(node: Any, d: int):
        nonlocal max_depth
        if not isinstance(node, dict):
            return
        max_depth = max(max_depth, d)
        op = str(node.get("op") or "").upper()
        if op:
            ops.add(op)
        if op == "LEAF" and node.get("node_id"):
            leaves.add(str(node["node_id"]))
        elif op == "GATE":
            cond = node.get("cond") or {}
            if cond.get("node_id"):
                leaves.add(str(cond["node_id"]))
            _walk(node.get("then"), d + 1)
            _walk(node.get("else"), d + 1)
        elif op == "IF_REGIME":
            if node.get("regime"):
                regimes.add(str(node["regime"]))
            _walk(node.get("then"), d + 1)
            _walk(node.get("else"), d + 1)
        elif op == "CLAMP":
            _walk(node.get("child"), d + 1)
        elif op in ("WEIGHTED_SUM", "MIN", "MAX", "SOFTMIN"):
            for ch in node.get("children") or []:
                _walk(ch["ast"] if isinstance(ch, dict) and "ast" in ch else ch, d + 1)

    _walk(ast_node, 1)
    return {
        "ops": sorted(ops),
        "leaves": sorted(leaves),
        "regimes": sorted(regimes),
        "n_leaves": len(leaves),
        "depth": max_depth,
    }


def gate_reward_ast(
    ast_node: dict[str, Any],
    route_map: dict[str, dict[str, Any]],
    min_margin: float = 0.08,
    prev_margin: float | None = None,
    require_compositional: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Verify a Compositional Reward AST is structurally rich, has zero dangling leaves,
    and cleanly (monotonically) separates clean synthesis from reward-hacking."""
    struct = inspect_ast_structure(ast_node)
    missing = [nid for nid in struct["leaves"] if nid not in route_map]
    if missing:
        return False, {"stage": "dangling_leaf_ids", "missing": missing[:8]}
    if require_compositional:
        ops_set = set(struct["ops"])
        if not (ops_set & {"SOFTMIN", "MIN"}) or "GATE" not in ops_set or "IF_REGIME" not in ops_set or struct["n_leaves"] < 4:
            return False, {
                "stage": "degenerate_if_else_ast",
                "ops": struct["ops"],
                "n_leaves": struct["n_leaves"],
            }

    def _eval_suite(suite: list[dict[str, Any]]) -> tuple[bool, float, float, str]:
        c_sc, h_sc = [], []
        for r in suite:
            rmol = parse_mol(r["root"])
            lmols = [m for m in (parse_mol(s) for s in r["leaves"]) if m is not None]
            prxns = [{"product_mol": parse_mol(x["product"]), "precursor_mols": [parse_mol(p) for p in x["precursors"]], "product_smi": x["product"], "precursor_smis": x["precursors"]} for x in r["rxns"]]
            try:
                v = eval_reward_ast(ast_node, route_map, prxns, rmol, lmols, {}, [])
            except Exception as exc:
                return False, 0.0, 0.0, str(exc)
            (c_sc if r["kind"] == "clean" else h_sc).append(v)
        return True, sum(c_sc) / max(1, len(c_sc)), sum(h_sc) / max(1, len(h_sc)), "ok"

    ok1, c_mean, h_mean, err1 = _eval_suite(SYNTHETIC_ROUTE_SUITE)
    if not ok1:
        return False, {"stage": "ast_crash", "error": err1}
    ok2, hc_mean, hh_mean, err2 = _eval_suite(HELDOUT_ROUTE_SUITE)
    if not ok2:
        return False, {"stage": "heldout_ast_crash", "error": err2}

    margin = c_mean - h_mean
    heldout_margin = hc_mean - hh_mean
    combined_margin = 0.5 * (margin + heldout_margin)
    req_margin = max(min_margin, float(prev_margin) if prev_margin is not None else min_margin)
    if margin < req_margin - 1e-6:
        return False, {"stage": "ast_margin_fail", "clean_mean": round(c_mean, 4), "hack_mean": round(h_mean, 4), "margin": round(margin, 4), "heldout_margin": round(heldout_margin, 4), "required": round(req_margin, 4)}
    if heldout_margin < max(0.02, min_margin * 0.4) - 1e-6:
        return False, {"stage": "heldout_overfit_reject", "margin": round(margin, 4), "heldout_margin": round(heldout_margin, 4), "heldout_clean": round(hc_mean, 4), "heldout_hack": round(hh_mean, 4)}
    return True, {
        "clean_mean": round(c_mean, 4),
        "hack_mean": round(h_mean, 4),
        "margin": round(margin, 4),
        "heldout_margin": round(heldout_margin, 4),
        "combined_margin": round(combined_margin, 4),
        "ops": struct["ops"],
        "regimes": struct["regimes"],
        "n_leaves": struct["n_leaves"],
        "depth": struct["depth"],
    }
