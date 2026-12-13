#!/usr/bin/env python3
"""Frontier Self-Evolution Primitives for Retro-E-Plan Co-Evolution Agent.

Integrates four battle-tested 2025-2026 self-evolving agent paradigms into a unified,
pure-Python, zero-leakage engine:
  1. MAP-Elites x Pareto-Frontier AST Archive (OpenEvolve / GEPA):
     Maintains a 2D Quality-Diversity archive of Compositional Reward ASTs indexed by
     (complexity_bin, dominant_regime) with 4D Pareto fitness vectors and crossover sampling.
  2. DGM Stepping-Stone Selection (Darwin Godel Machine):
     Samples under-explored phylogenetic branches & chemical clades weighted by
     fitness / (1 + children_count + clade_saturation).
  3. Live Counterfactual TextGrad Node Attribution:
     Replays active step critics against recent live suspect reactions to expose
     (a) zombie critics, (b) over-triggering critics, and (c) uncovered blind-spot suspects.
  4. Meta-Evolutionary Operator Bandit:
     Tracks empirical success rates of evolutionary operators across waves to guide
     adaptive strategy selection.
"""
from __future__ import annotations

import math
from typing import Any

from .sandbox import compile_sandboxed


def _ast_node_count(node: Any) -> int:
    if not isinstance(node, dict):
        return 0
    total = 1
    for k in ("child", "then", "else", "cond"):
        if k in node:
            total += _ast_node_count(node[k])
    for ch in node.get("children") or []:
        total += _ast_node_count(ch)
    return total


def _ast_dominant_regime(node: Any) -> str:
    txt = str(node or "").lower()
    for reg in ("has_warhead", "polycyclic_ge4", "chiral_ge2", "high_fsp3", "large_mw"):
        if reg in txt:
            return reg
    return "general"


def _complexity_bin(n_nodes: int) -> str:
    if n_nodes <= 5:
        return "compact"
    if n_nodes <= 12:
        return "medium"
    return "rich"


def _pareto_dominates(a: list[float], b: list[float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def update_map_elites_pareto_archive(
    doc: dict[str, Any],
    ast_node: dict[str, Any],
    version: int,
    margin: float,
    mutation_op: str = "SEED",
    rationale: str = "",
) -> dict[str, Any]:
    """Insert an AST into the MAP-Elites 2D niche grid and recompute the Pareto frontier."""
    archive = dict(doc.get("ast_archive") or {"cells": {}, "pareto_versions": []})
    cells = dict(archive.get("cells") or {})

    n_nodes = _ast_node_count(ast_node)
    cbin = _complexity_bin(n_nodes)
    regime = _ast_dominant_regime(ast_node)
    cell_key = f"{cbin}::{regime}"

    parsimony = round(1.0 / (1.0 + 0.05 * max(0, n_nodes - 1)), 4)
    regime_spec = 1.0 if regime != "general" else 0.35
    fitness_vec = [round(float(margin), 4), parsimony, regime_spec]

    entry = {
        "version": int(version),
        "cell": cell_key,
        "complexity_bin": cbin,
        "n_nodes": n_nodes,
        "dominant_regime": regime,
        "margin": round(float(margin), 4),
        "parsimony": parsimony,
        "fitness_vec": fitness_vec,
        "mutation_op": str(mutation_op),
        "rationale": str(rationale)[:180],
        "reward_ast": ast_node,
    }

    prev = cells.get(cell_key)
    # Keep elite per niche cell if strictly better margin or Pareto-dominates
    if prev is None or float(margin) >= float(prev.get("margin", -9.0)) or _pareto_dominates(fitness_vec, prev.get("fitness_vec", [-9, 0, 0])):
        cells[cell_key] = entry

    # Recompute non-dominated Pareto front across all niche elites
    all_entries = list(cells.values())
    pareto_vers = []
    for e in all_entries:
        fv = e.get("fitness_vec", [0.0, 0.0, 0.0])
        if not any(
            o["version"] != e["version"] and _pareto_dominates(o.get("fitness_vec", [0.0, 0.0, 0.0]), fv)
            for o in all_entries
        ):
            pareto_vers.append(int(e["version"]))

    archive["cells"] = cells
    archive["pareto_versions"] = sorted(set(pareto_vers))
    doc["ast_archive"] = archive
    return archive


def seed_archive_from_history(doc: dict[str, Any]) -> dict[str, Any]:
    """Backfill MAP-Elites archive from existing ast_history if empty."""
    arch = doc.get("ast_archive") or {}
    if arch.get("cells"):
        return arch
    for h in doc.get("ast_history") or []:
        if isinstance(h.get("reward_ast"), dict) and h["reward_ast"].get("op"):
            update_map_elites_pareto_archive(
                doc,
                h["reward_ast"],
                version=int(h.get("version", 1)),
                margin=float(h.get("margin", 0.10) or 0.10),
                mutation_op=str(h.get("mutation", "HISTORY")),
                rationale=str(h.get("rationale", "")),
            )
    if isinstance(doc.get("reward_ast"), dict) and doc["reward_ast"].get("op"):
        update_map_elites_pareto_archive(
            doc,
            doc["reward_ast"],
            version=int(doc.get("ast_version", 1)),
            margin=0.12,
            mutation_op="ACTIVE_HEAD",
            rationale="Current active AST head",
        )
    return doc.get("ast_archive") or {"cells": {}, "pareto_versions": []}


def sample_pareto_crossover_parents(doc: dict[str, Any], k: int = 3) -> list[dict[str, Any]]:
    """Sample diverse Pareto-frontier AST elites for structural crossover (OpenEvolve/GEPA)."""
    arch = seed_archive_from_history(doc)
    cells = arch.get("cells") or {}
    pareto_set = set(arch.get("pareto_versions") or [])
    elites = [e for e in cells.values() if int(e.get("version", -1)) in pareto_set]
    if not elites:
        elites = list(cells.values())
    elites.sort(key=lambda e: (float(e.get("margin", 0.0)), float(e.get("parsimony", 0.0))), reverse=True)
    # Pick diverse complexity bins / regimes
    chosen, seen_cells = [], set()
    for e in elites:
        if e["cell"] not in seen_cells:
            chosen.append({
                "version": e["version"],
                "cell": e["cell"],
                "margin": e["margin"],
                "n_nodes": e["n_nodes"],
                "mutation_op": e["mutation_op"],
                "reward_ast": e["reward_ast"],
            })
            seen_cells.add(e["cell"])
        if len(chosen) >= k:
            break
    return chosen


def select_dgm_stepping_stones(
    nodes: list[dict[str, Any]],
    k: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Darwin Godel Machine stepping-stone selection balancing fitness & clade novelty."""
    active = [n for n in nodes if str(n.get("status", "active")) == "active"]
    children_cnt: dict[str, int] = {}
    clade_cnt: dict[str, int] = {}
    for n in active:
        pid = str(n.get("parent_id") or "")
        if pid:
            children_cnt[pid] = children_cnt.get(pid, 0) + 1
        cl = str(n.get("clade") or "other")
        clade_cnt[cl] = clade_cnt.get(cl, 0) + 1

    scored = []
    for n in active:
        nid = str(n.get("id", ""))
        cl = str(n.get("clade") or "other")
        fit = n.get("fitness") or {}
        base_fit = float(fit.get("recall", fit.get("margin", 0.5)) or 0.5)
        w = float(n.get("weight", 1.0))
        c_deg = children_cnt.get(nid, 0)
        cl_sat = clade_cnt.get(cl, 1)
        # DGM novelty-weighted stepping-stone score
        priority = (max(0.15, base_fit) * max(0.2, w)) / (1.0 + 0.8 * c_deg + 0.15 * math.sqrt(cl_sat))
        scored.append((priority, {
            "id": nid,
            "clade": cl,
            "w": w,
            "children": c_deg,
            "dgm_priority": round(priority, 3),
            "axiom": str(n.get("axiom", ""))[:95],
        }))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:k]], clade_cnt


def compute_counterfactual_textgrad_attribution(
    step_critics: list[dict[str, Any]],
    suspects: list[dict[str, Any]],
    max_suspects: int = 40,
) -> dict[str, Any]:
    """Live TextGrad-style node-level attribution by replaying active step critics on live suspects.
    Returns:
      - top_firing_critics: critics firing most often on live suspects
      - zombie_candidates: active critics with 0 hits on recent suspects (pruning candidates)
      - blind_spot_suspects: live suspects that ZERO active critics caught (synthesis targets!)
    """
    active = [n for n in step_critics if str(n.get("status", "active")) == "active"]
    sample = suspects[-max_suspects:]
    if not active or not sample:
        return {"n_active_compiled": 0, "n_suspects_replayed": len(sample), "top_firing_critics": [], "zombie_candidates": [], "blind_spot_suspects": sample[:4]}

    compiled = []
    for n in active:
        code = str(n.get("code") or "")
        if "verify_step" not in code:
            continue
        fn, _ = compile_sandboxed(code, "step")
        if fn is not None:
            compiled.append((n, fn))

    hit_counts: dict[str, int] = {str(n["id"]): 0 for n, _ in compiled}
    blind_spots: list[dict[str, Any]] = []

    for s in sample:
        prod = str(s.get("product") or "")
        precs = list(s.get("precursors") or [])
        if not prod or not precs:
            continue
        caught = False
        for n, fn in compiled:
            try:
                res = fn(precs, prod)
                pen = float(res[0]) if isinstance(res, (tuple, list)) else float(res)
                if pen > 1e-3:
                    hit_counts[str(n["id"])] += 1
                    caught = True
            except Exception:
                continue
        if not caught:
            blind_spots.append({
                "round": s.get("round"),
                "product": prod[:90],
                "precursors": [p[:60] for p in precs[:3]],
                "step_jepa": s.get("step_jepa"),
                "step_macro": s.get("step_macro"),
            })

    ranked = sorted(hit_counts.items(), key=lambda x: x[1], reverse=True)
    top_firing = [{"id": cid, "hits": cnt} for cid, cnt in ranked[:10] if cnt > 0]
    zombies = [cid for cid, cnt in ranked if cnt == 0][:12]
    return {
        "n_active_compiled": len(compiled),
        "n_suspects_replayed": len(sample),
        "top_firing_critics": top_firing,
        "zombie_candidates": zombies,
        "blind_spot_count": len(blind_spots),
        "blind_spot_suspects": blind_spots[:5],
    }


ISLAND_SPECS: tuple[tuple[str, str], ...] = (
    ("parsimony_island", "Optimize compact, low-overhead, high-margin ASTs with minimal bloat."),
    ("selectivity_island", "Optimize late-stage warhead & chemoselectivity-gated ASTs."),
    ("topology_island", "Optimize convergent, polycyclic, stereoselective, and redox-economy ASTs."),
)


def _ensure_islands(doc: dict[str, Any]) -> dict[str, Any]:
    arch = seed_archive_from_history(doc)
    islands = dict(arch.get("islands") or {})
    base_cells = dict(arch.get("cells") or {})
    for iname, goal in ISLAND_SPECS:
        if iname not in islands:
            islands[iname] = {"goal": goal, "cells": dict(base_cells), "pareto_versions": list(arch.get("pareto_versions") or [])}
    arch["islands"] = islands
    arch.setdefault("migration_log", [])
    doc["ast_archive"] = arch
    return arch


def select_active_island(doc: dict[str, Any], wave_index: int) -> tuple[str, str, list[dict[str, Any]]]:
    """Round-robin select active Island population and sample its Pareto crossover parents."""
    arch = _ensure_islands(doc)
    iname, goal = ISLAND_SPECS[int(wave_index) % len(ISLAND_SPECS)]
    isl = arch["islands"][iname]
    cells = isl.get("cells") or {}
    elites = sorted(cells.values(), key=lambda e: (float(e.get("margin", 0.0)), float(e.get("parsimony", 0.0))), reverse=True)
    parents = []
    for e in elites[:3]:
        parents.append({
            "version": e["version"],
            "cell": e["cell"],
            "margin": e["margin"],
            "n_nodes": e["n_nodes"],
            "mutation_op": e["mutation_op"],
            "reward_ast": e["reward_ast"],
        })
    return iname, goal, parents


def insert_into_island(
    doc: dict[str, Any],
    island_name: str,
    ast_node: dict[str, Any],
    version: int,
    margin: float,
    mutation_op: str = "MUTATE",
    rationale: str = "",
) -> dict[str, Any]:
    """Insert an AST into both the global MAP-Elites archive and the target Island."""
    arch = update_map_elites_pareto_archive(doc, ast_node, version, margin, mutation_op, rationale)
    arch = _ensure_islands(doc)
    isl = arch["islands"].setdefault(island_name, {"goal": "", "cells": {}, "pareto_versions": []})
    n_nodes = _ast_node_count(ast_node)
    cbin = _complexity_bin(n_nodes)
    regime = _ast_dominant_regime(ast_node)
    ck = f"{cbin}::{regime}"
    entry = arch["cells"].get(ck)
    if entry is not None:
        prev = isl["cells"].get(ck)
        if prev is None or float(entry["margin"]) >= float(prev.get("margin", -9.0)):
            isl["cells"][ck] = dict(entry)
    isl["pareto_versions"] = sorted({int(e["version"]) for e in isl["cells"].values()})
    return arch


def run_island_ring_migration(doc: dict[str, Any], cur_round: int) -> list[dict[str, Any]]:
    """OpenEvolve-style ring migration: copy top elite from Island i -> Island (i+1)%3."""
    arch = _ensure_islands(doc)
    names = [x[0] for x in ISLAND_SPECS]
    migrations = []
    top_by_isl = {}
    for nm in names:
        vals = list((arch["islands"][nm].get("cells") or {}).values())
        if vals:
            vals.sort(key=lambda e: float(e.get("margin", -9.0)), reverse=True)
            top_by_isl[nm] = vals[0]
    for i, src_nm in enumerate(names):
        dst_nm = names[(i + 1) % len(names)]
        elite = top_by_isl.get(src_nm)
        if elite is None:
            continue
        ck = elite["cell"]
        dst_cells = arch["islands"][dst_nm].setdefault("cells", {})
        prev = dst_cells.get(ck)
        if prev is None or float(elite["margin"]) > float(prev.get("margin", -9.0)):
            dst_cells[ck] = dict(elite)
            migrations.append({"round": cur_round, "from": src_nm, "to": dst_nm, "version": elite["version"], "cell": ck, "margin": elite["margin"]})
    if migrations:
        arch.setdefault("migration_log", []).extend(migrations)
    return migrations


def update_meta_operator_bandit(
    doc: dict[str, Any],
    applied_ops: list[str],
    reward_signal: float,
) -> dict[str, Any]:
    """Meta-evolutionary UCB1 operator bandit tracking which evolutionary ops work best."""
    bandit = dict(doc.get("meta_operator_bandit") or {})
    default_ops = ("ROUTE_ELEVATION", "DE_NOVO", "CROSSOVER", "FALSIFIER_SPECIALIZE", "DARWINIAN_PRUNE", "AST_CROSSOVER", "SIMPLIFY_AST")
    for op in default_ops:
        bandit.setdefault(op, {"trials": 0, "mean_gain": 0.0})

    for op in applied_ops:
        key = str(op).upper()
        st = dict(bandit.get(key) or {"trials": 0, "mean_gain": 0.0})
        t = int(st["trials"]) + 1
        old_m = float(st["mean_gain"])
        st["trials"] = t
        st["mean_gain"] = round(old_m + (float(reward_signal) - old_m) / t, 4)
        bandit[key] = st

    total_t = sum(int(v.get("trials", 0)) for v in bandit.values()) + 1
    for k, v in bandit.items():
        t = max(1, int(v.get("trials", 0)))
        v["ucb_priority"] = round(float(v.get("mean_gain", 0.0)) + 0.35 * math.sqrt(math.log(total_t + 1.0) / t), 3)
    doc["meta_operator_bandit"] = bandit
    return bandit
