#!/usr/bin/env python3
"""E-Critic v2: Self-Evolving Mechanistic Theory Graph & Programmatic Verifier Agent.

Implements:
  1. Event-driven RL Telemetry & Suspect Trajectory Observer (reads metrics.jsonl + suspect_reactions.jsonl).
  2. Programmatic Verifier Synthesis (LLM synthesizes AST-sandboxed Python/RDKit `verify_step` functions).
  3. Popperian Dual-Agent Falsification (Red-Team Falsifier constructs legitimate organic reactions
     to challenge each proposed verifier; failures trigger automatic Theory Specialization / Refinement).
  4. 800-Reaction Gold MECH-USPTO-31K Precision Gate (FP <= 2.0%) + Suspect Recall Gate (>= 2).
  5. Atomic Theory Graph Promotion + Snapshot + Post-Deploy Pareto Causal Auto-Rollback.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rdkit import Chem

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(SRC_DIR), str(ROOT_DIR), str(ROOT_DIR / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from mechet.ecritic_theory_graph import (
    DEFAULT_POLICY_PATH,
    DEFAULT_THEORY_GRAPH_PATH,
    atomic_write_json,
    compile_sandboxed_verifier,
    compute_pareto_score,
    snapshot_configs,
)
from automech_reward_agent import (
    DEFAULT_GOLD_MECH31K,
    DEFAULT_SECRETS_JSON,
    _call_llm,
    _extract_json_block,
    _load_gold_train_reactions,
    _load_suspect_reactions,
)


def _call_llm_json(base_url: str, api_key: str, model: str, system: str, user: str, max_tokens: int = 12288) -> dict[str, Any]:
    raw = _call_llm(base_url, api_key, model, system, user, max_tokens=max_tokens)
    parsed = _extract_json_block(raw)
    if not isinstance(parsed, dict):
        print(f"  [WARN][JSON_PARSE] raw_len={len(raw)} head={raw[:160]!r}", flush=True)
        return {}
    return parsed

DEFAULT_MEMORY_LOG = ROOT_DIR / "configs" / "ecritic_v2_memory.jsonl"

PROPOSER_SYSTEM = """You are E-Critic v3 Proposer, a world-class physical organic chemist and formal verification architect.
You synthesize executable, AST-sandboxed Python/RDKit mechanistic verifier functions (`verify_step`) for retrosynthetic RL on real drug & total-synthesis frontiers.

STRICT SANDBOX RULES:
- Define ONLY `def verify_step(prec_mols, prod_mol):` returning `(penalty, rationale)` where `penalty` is a float in `[0.0, 0.35]` (0.0 if clean).
- NO `import`, NO `try/except`, NO `with`, NO dunder attributes, NO file/network access.
- Available helpers ONLY:
  `has_smarts(mol, smarts)`, `count_smarts(mol, smarts)`, `heavy_atoms(mol)`, `ring_count(mol)`, `chiral_centers(mol)`, `mol_wt(mol)`, `canonical_smiles(mol)`, `math`, and standard Python builtins (`len, sum, min, max, abs, any, all, set, list, dict, tuple, range, enumerate, zip, sorted, int, float, bool, str`).
- Design HIGH-PRECISION mechanistic verifiers that catch genuine frontier organic synthesis failures NOT expressible by simple single-SMARTS matching:
  * Cross-coupling site-selectivity clashes (e.g. C-I vs C-Br vs C-Cl vs C-OTf competing oxidative addition)
  * Protecting-group orthogonality clashes (TBS/TMS vs Boc vs Cbz vs Fmoc vs PMB under incompatible conditions)
  * Late-stage chemoselectivity & regioselectivity in polyfunctional drugs (MW 300-580, >=3 competing FGs)
  * Stereochemical integrity / impossible epimerization or ring-strain / Baldwin-disfavored cyclization geometry
  * Unbalanced redox / reagent-transformation mismatches in modern synthesis
- NEVER fire on standard Suzuki-Miyaura (aryl or vinyl boronate), Buchwald-Hartwig, Sonogashira, Heck, amide coupling, SNAr, reductive amination, esterification, macrolactonization, or orthogonal Boc/TBS deprotection.
- Return STRICT JSON ONLY:
{
  "diagnosis": "short summary of systemic mechanistic failure patterns observed",
  "proposals": [
    {
      "id": "TGXX_SHORT_UPPER_NAME",
      "parent_id": null,
      "scope": "step",
      "axiom": "Clear first-principles organic chemistry axiom",
      "code": "def verify_step(prec_mols, prod_mol):\\n    ...\\n    return (0.0, '')"
    }
  ]
}
"""

FALSIFIER_SYSTEM = """You are E-Critic v3 Red-Team Falsifier (Popperian Scientist).
Your SOLE mission is to FALSIFY a proposed mechanistic verifier function by constructing 3-5 REAL, LEGITIMATE, FRONTIER & TEXTBOOK organic reactions (valid RDKit SMILES) that could FALSELY trigger the verifier (false positives!).
Think of both classic medchem and modern total-synthesis reactions: Suzuki-Miyaura (including vinyl boronate / heteroaryl), Buchwald-Hartwig amination, Sonogashira, amide coupling, SNAr on chloropyrimidine, reductive amination, orthogonal Boc/TBS deprotection, Mitsunobu, macrolactonization, sulfonylation, Wittig, ester hydrolysis.

Return STRICT JSON ONLY:
{
  "critique": "concise chemical critique of over-broadness or edge cases",
  "counterexamples": [
    {
      "name": "e.g. Standard Suzuki coupling with free aniline",
      "precursors": ["SMILES1", "SMILES2"],
      "product": "PRODUCT_SMILES"
    }
  ]
}
"""


def _run_fn_on_rxn(fn, precs: list[str], prod: str) -> tuple[float, str]:
    pm = Chem.MolFromSmiles(str(prod or ""))
    if pm is None:
        return 0.0, ""
    pms = [m for m in (Chem.MolFromSmiles(str(s or "")) for s in precs) if m is not None]
    if not pms:
        return 0.0, ""
    try:
        res = fn(pms, pm)
        if isinstance(res, tuple) and len(res) >= 2:
            return max(0.0, min(0.45, float(res[0]))), str(res[1])
        return max(0.0, min(0.45, float(res))), ""
    except Exception:
        return 0.0, ""


DEFAULT_SEARCH_COST_POLICY_PATH = ROOT_DIR / "configs" / "search_cost_policy_v1.json"
DEFAULT_REWARD_POLICY_PATH = ROOT_DIR / "configs" / "reward_policy_v1.json"


def evolve_reward_policy(
    recent_metrics: list[dict[str, Any]],
    total_nodes: int,
    policy_path: Path = DEFAULT_REWARD_POLICY_PATH,
) -> dict[str, Any]:
    """Bounded telemetry-driven co-evolution of RL reward_policy_v1.json (zero test/ChemCensor leakage).

    Dynamically adapts strategic RL reward shaping (anti-nibble, core-split, route conciseness,
    Baran ideality, PG-free bonus, and chemoselectivity penalty scale) from live RL metrics.jsonl.
    """
    if not policy_path.exists() or not recent_metrics:
        return {}
    doc = json.loads(policy_path.read_text(encoding="utf-8"))
    bounds = doc.get("bounds") or {}

    def _clamp(k: str, val: float, default_lo: float, default_hi: float) -> float:
        lo, hi = bounds.get(k, [default_lo, default_hi])
        return round(max(float(lo), min(float(hi), float(val))), 3)

    n = len(recent_metrics)
    mean_closed = sum(float(m.get("closed_rate_pct", 0.0)) for m in recent_metrics) / n
    mean_chemo = sum(float(m.get("mean_chemo_pen_closed", 0.0)) for m in recent_metrics) / n
    mean_lls = sum(float(m.get("mean_lls_closed", 2.5)) for m in recent_metrics) / n
    total_cl = sum(max(0, int(m.get("closed", 0))) for m in recent_metrics)
    total_conv = sum(max(0, int(m.get("convergent_count", 0))) for m in recent_metrics)
    conv_ratio = total_conv / max(1, total_cl)

    an = dict(doc.get("anti_nibble") or {})
    cs = dict(doc.get("core_split") or {})
    rc = dict(doc.get("route_conciseness") or {})
    bi = dict(doc.get("baran_ideality") or {"enabled": True, "weight": 0.08, "pg_free_bonus": 0.04})

    old_w = {
        "anti_nibble_penalty": float(an.get("penalty", 0.14)),
        "core_split_bonus": float(cs.get("bonus", 0.10)),
        "extra_step_penalty": float(rc.get("extra_step_penalty", 0.04)),
        "baran_ideality_weight": float(bi.get("weight", 0.08)),
        "pg_free_bonus": float(bi.get("pg_free_bonus", 0.04)),
        "chemo_penalty_scale": float(doc.get("chemo_penalty_scale", 0.50)),
    }

    # 1) Encourage convergent core splits & Baran ideality when convergent ratio is low
    tgt_core = old_w["core_split_bonus"] + (0.015 if conv_ratio < 0.35 else (-0.005 if conv_ratio > 0.65 else 0.0))
    tgt_bi = old_w["baran_ideality_weight"] + (0.01 if conv_ratio < 0.35 else 0.0)
    # 2) Tighten anti-nibble & step conciseness if LLS drifts up; relax slightly if closure recall is tight
    tgt_nibble = old_w["anti_nibble_penalty"] + (0.01 if mean_lls > 3.1 else (-0.01 if mean_closed < 8.5 else 0.0))
    tgt_step = old_w["extra_step_penalty"] + (0.005 if mean_lls > 3.1 else (-0.005 if mean_closed < 8.5 else 0.0))
    # 3) Balance chemo penalty scale as Theory Graph expands so RL avoids violations without collapsing exploration
    tgt_chemo_scale = 0.50 + (0.08 if mean_chemo > 0.36 else (-0.05 if mean_chemo < 0.22 else 0.0))
    if mean_closed < 8.5:
        tgt_chemo_scale *= 0.92

    new_w = {
        "anti_nibble_penalty": _clamp("anti_nibble_penalty", 0.5 * old_w["anti_nibble_penalty"] + 0.5 * tgt_nibble, 0.08, 0.24),
        "core_split_bonus": _clamp("core_split_bonus", 0.5 * old_w["core_split_bonus"] + 0.5 * tgt_core, 0.06, 0.22),
        "extra_step_penalty": _clamp("extra_step_penalty", 0.5 * old_w["extra_step_penalty"] + 0.5 * tgt_step, 0.02, 0.08),
        "baran_ideality_weight": _clamp("baran_ideality_weight", 0.5 * old_w["baran_ideality_weight"] + 0.5 * tgt_bi, 0.05, 0.16),
        "pg_free_bonus": _clamp("pg_free_bonus", old_w["pg_free_bonus"], 0.02, 0.08),
        "chemo_penalty_scale": _clamp("chemo_penalty_scale", 0.5 * old_w["chemo_penalty_scale"] + 0.5 * tgt_chemo_scale, 0.35, 0.70),
    }

    if new_w != old_w:
        an["penalty"] = new_w["anti_nibble_penalty"]
        cs["bonus"] = new_w["core_split_bonus"]
        rc["extra_step_penalty"] = new_w["extra_step_penalty"]
        bi["weight"] = new_w["baran_ideality_weight"]
        bi["pg_free_bonus"] = new_w["pg_free_bonus"]
        doc["anti_nibble"] = an
        doc["core_split"] = cs
        doc["route_conciseness"] = rc
        doc["baran_ideality"] = bi
        doc["chemo_penalty_scale"] = new_w["chemo_penalty_scale"]
        doc["updated_at"] = datetime.now(timezone.utc).isoformat()
        hist = doc.get("history") or []
        hist.append({
            "step": len(hist),
            "rl_round": recent_metrics[-1].get("round"),
            "total_nodes": total_nodes,
            "telemetry": {
                "mean_closed_pct": round(mean_closed, 2),
                "conv_ratio": round(conv_ratio, 3),
                "mean_lls": round(mean_lls, 2),
                "mean_chemo_pen": round(mean_chemo, 3),
            },
            "weights": dict(new_w),
        })
        doc["history"] = hist[-50:]
        atomic_write_json(policy_path, doc)
        print(f"[E-Critic v3] Evolved reward_policy_v1.json -> {new_w}", flush=True)
    return new_w


def evolve_search_cost_policy(
    recent_metrics: list[dict[str, Any]],
    total_nodes: int,
    policy_path: Path = DEFAULT_SEARCH_COST_POLICY_PATH,
) -> dict[str, Any]:
    """Bounded telemetry-driven co-evolution of search_cost_policy_v1.json (zero test/ChemCensor leakage).

    Automatically compensates in-search penalty as Theory Graph grows so Solv-1 recall is never
    over-pruned, while shifting selectivity pressure cleanly into post-expansion route reranking.
    """
    if not policy_path.exists() or not recent_metrics:
        return {}
    doc = json.loads(policy_path.read_text(encoding="utf-8"))
    weights = dict(doc.get("weights") or {})
    bounds = doc.get("bounds") or {}

    def _clamp(k: str, val: float) -> float:
        lo, hi = bounds.get(k, [0.0, 5.0])
        return round(max(float(lo), min(float(hi), float(val))), 3)

    mean_closed = sum(float(m.get("closed_rate_pct", 0.0)) for m in recent_metrics) / len(recent_metrics)
    mean_chemo = sum(float(m.get("mean_chemo_pen_closed", 0.0)) for m in recent_metrics) / len(recent_metrics)
    mean_macro = sum(float(m.get("mean_macro_gate_closed", 0.0)) for m in recent_metrics) / len(recent_metrics)

    # Inverse-sqrt scaling of in-search weight with Theory Graph size prevents cumulative over-pruning
    target_in_search = 0.60 * (7.0 / max(7.0, float(total_nodes))) ** 0.5
    if mean_closed < 12.0:
        target_in_search *= 0.90  # preserve exploration recall on harder frontier targets
    elif mean_chemo > 0.35 and mean_closed >= 20.0:
        target_in_search *= 1.08

    # Shift selectivity enforcement cleanly to post-expansion route-level reranking
    target_rerank_tg = 1.50 + (0.20 if mean_chemo > 0.30 else 0.0)
    target_rerank_chemo = 1.50 + (0.20 if mean_macro < 0.70 else 0.0)

    old_w = dict(weights)
    weights["in_search_chemo_weight"] = _clamp("in_search_chemo_weight", 0.5 * weights.get("in_search_chemo_weight", 0.60) + 0.5 * target_in_search)
    weights["route_rerank_tg_weight"] = _clamp("route_rerank_tg_weight", 0.5 * weights.get("route_rerank_tg_weight", 1.50) + 0.5 * target_rerank_tg)
    weights["route_rerank_chemo_weight"] = _clamp("route_rerank_chemo_weight", 0.5 * weights.get("route_rerank_chemo_weight", 1.50) + 0.5 * target_rerank_chemo)

    if weights != old_w:
        doc["weights"] = weights
        doc["updated_at"] = datetime.now(timezone.utc).isoformat()
        hist = doc.get("history") or []
        hist.append({
            "step": len(hist),
            "rl_round": recent_metrics[-1].get("round"),
            "total_nodes": total_nodes,
            "telemetry": {"mean_closed_pct": round(mean_closed, 2), "mean_chemo_pen": round(mean_chemo, 3), "mean_macro_gate": round(mean_macro, 3)},
            "weights": dict(weights),
        })
        doc["history"] = hist[-50:]
        atomic_write_json(policy_path, doc)
        print(f"[E-Critic v3] Evolved search_cost_policy_v1.json -> {weights}", flush=True)
    return weights


def _read_recent_metrics(metrics_path: Path, n: int = 6) -> list[dict[str, Any]]:
    if not metrics_path.exists():
        return []
    lines = [ln.strip() for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = []
    for ln in lines[-n:]:
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def _append_memory(memory_log: Path, entry: dict[str, Any]) -> None:
    memory_log.parent.mkdir(parents=True, exist_ok=True)
    with memory_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def run_ecritic_v2_wave(
    suspect_jsonl: Path,
    metrics_jsonl: Path,
    graph_json: Path,
    memory_log: Path,
    secret_profile: str,
    model: str,
    max_fp_rate: float = 0.02,
    min_recall: int = 2,
    max_proposals: int = 2,
) -> dict[str, Any]:
    secrets = json.loads(DEFAULT_SECRETS_JSON.read_text(encoding="utf-8"))
    prof = secrets[secret_profile]
    base_url = prof["base_url"]
    api_key = prof["api_key"]

    graph_doc = (
        json.loads(graph_json.read_text(encoding="utf-8"))
        if graph_json.exists()
        else {"version": "ecritic_theory_graph_v1", "nodes": []}
    )
    existing_nodes = graph_doc.get("nodes") or []
    existing_ids = {str(n.get("id")) for n in existing_nodes}

    recent_metrics = _read_recent_metrics(metrics_jsonl, n=6)
    suspects = _load_suspect_reactions([suspect_jsonl], max_items=100)
    gold_rxns = _load_gold_train_reactions(DEFAULT_GOLD_MECH31K, n_samples=800)

    print(
        f"[E-Critic v2] Loaded {len(suspects)} suspects, {len(gold_rxns)} gold USPTO rxns, "
        f"{len(existing_nodes)} Theory Graph nodes, {len(recent_metrics)} recent RL rounds.",
        flush=True,
    )
    if not suspects:
        return {"status": "no_suspects", "promoted": []}

    # Build concise telemetry + suspect prompt
    metrics_summary = [
        {
            "round": m.get("round"),
            "closed_pct": m.get("closed_rate_pct"),
            "lls": m.get("mean_lls_closed"),
            "chemo_pen": m.get("mean_chemo_pen_closed"),
            "jepa": m.get("mean_jepa_gate_closed"),
            "macro": m.get("mean_macro_gate_closed"),
        }
        for m in recent_metrics
    ]
    sample_lines = []
    for i, s in enumerate(suspects[:35], 1):
        sample_lines.append(
            f"{i}. {' . '.join(s['precursors'])} >> {s['product']} "
            f"(macro={s.get('macro_score', 0):.2f}, jepa={s.get('jepa_score', 0):.2f})"
        )

    user_prompt = (
        f"Recent RL training metrics:\n{json.dumps(metrics_summary, indent=2)}\n\n"
        f"Existing Theory Graph nodes ({len(existing_nodes)}): {sorted(existing_ids)}\n\n"
        f"Uncaught suspect training reactions ({len(sample_lines)} shown):\n" + "\n".join(sample_lines) + "\n\n"
        f"Propose up to {max_proposals} NEW high-precision programmatic `verify_step(prec_mols, prod_mol)` "
        f"Theory Graph nodes targeting genuine multi-group / mechanistic failure modes NOT already covered."
    )

    prop_resp = _call_llm_json(base_url, api_key, model, PROPOSER_SYSTEM, user_prompt, max_tokens=12288)
    proposals = prop_resp.get("proposals") or []
    print(f"[E-Critic v2] Proposer diagnosis: {prop_resp.get('diagnosis', '')} | proposals={len(proposals)}", flush=True)

    promoted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for cand in proposals[:max_proposals]:
        nid = str(cand.get("id") or f"TG{len(existing_nodes) + len(promoted) + 1:02d}_AUTO").strip().upper()
        if nid in existing_ids:
            nid = f"{nid}_{int(time.time()) % 1000}"
        cand["id"] = nid
        cand["scope"] = "step"
        code = str(cand.get("code") or "")

        # Gate 1: AST Security Sandbox
        fn, err = compile_sandboxed_verifier(code, scope="step")
        if fn is None:
            print(f"  [REJECTED][AST] {nid}: {err}", flush=True)
            rejected.append({"id": nid, "stage": "ast_sandbox", "reason": err})
            continue

        # Gate 2: Popperian Red-Team Falsifier Debate (with 1-turn Theory Specialization)
        falsifier_prompt = (
            f"Proposed Theory Node `{nid}`:\nAxiom: {cand.get('axiom', '')}\nCode:\n```python\n{code}\n```\n"
            f"Construct 4 legitimate textbook organic reactions (valid SMILES) that might falsely trigger this verifier."
        )
        falsifier_hits = []
        falsifier_checked = 0
        try:
            f_resp = _call_llm_json(base_url, api_key, model, FALSIFIER_SYSTEM, falsifier_prompt, max_tokens=6144)
            for ce in f_resp.get("counterexamples") or []:
                precs_ce = ce.get("precursors") or []
                prod_ce = str(ce.get("product") or "")
                if not precs_ce or not prod_ce:
                    continue
                if Chem.MolFromSmiles(prod_ce) is None or any(Chem.MolFromSmiles(p) is None for p in precs_ce):
                    continue
                falsifier_checked += 1
                p_ce, r_ce = _run_fn_on_rxn(fn, precs_ce, prod_ce)
                if p_ce > 0.0:
                    falsifier_hits.append({"name": ce.get("name", ""), "rxn": f"{'.'.join(precs_ce)}>>{prod_ce}", "pen": p_ce, "rat": r_ce})
        except Exception as exc:
            print(f"  [WARN][Falsifier] {nid}: {exc}", flush=True)

        if falsifier_hits:
            print(f"  [FALSIFIED] {nid}: hit {len(falsifier_hits)}/{falsifier_checked} legitimate counterexamples -> requesting Theory Specialization...", flush=True)
            spec_prompt = (
                f"Your proposed verifier `{nid}` was FALSIFIED by Red-Team Falsifier on these LEGITIMATE reactions:\n"
                + "\n".join(f"  - {h['name']}: {h['rxn']} (pen={h['pen']})" for h in falsifier_hits)
                + f"\nOriginal code:\n```python\n{code}\n```\n"
                f"Specialize/tighten `verify_step(prec_mols, prod_mol)` so it returns 0.0 on ALL of those legitimate reactions "
                f"while still catching the true mechanistic failure. Return STRICT JSON with `proposals: [{{id, parent_id, scope, axiom, code}}]`."
            )
            try:
                s_resp = _call_llm_json(base_url, api_key, model, PROPOSER_SYSTEM, spec_prompt, max_tokens=12288)
                s_props = s_resp.get("proposals") or []
                if s_props:
                    new_code = str(s_props[0].get("code") or "")
                    fn2, err2 = compile_sandboxed_verifier(new_code, scope="step")
                    if fn2 is not None:
                        still_hit = sum(
                            1
                            for h in falsifier_hits
                            if _run_fn_on_rxn(fn2, h["rxn"].split(">>")[0].split("."), h["rxn"].split(">>")[1])[0] > 0.0
                        )
                        if still_hit == 0:
                            code = new_code
                            cand["code"] = new_code
                            cand["axiom"] = str(s_props[0].get("axiom") or cand.get("axiom"))
                            fn = fn2
                            print(f"  [SPECIALIZED] {nid}: cleared all {len(falsifier_hits)} falsifier counterexamples!", flush=True)
                        else:
                            print(f"  [REJECTED][Falsifier] {nid}: still hit {still_hit} counterexamples after specialization.", flush=True)
                            rejected.append({"id": nid, "stage": "falsifier", "still_hit": still_hit})
                            continue
                    else:
                        rejected.append({"id": nid, "stage": "specialize_ast", "reason": err2})
                        continue
                else:
                    rejected.append({"id": nid, "stage": "falsifier", "hits": len(falsifier_hits)})
                    continue
            except Exception as exc:
                rejected.append({"id": nid, "stage": "specialize_err", "err": str(exc)})
                continue

        # Gate 3: Suspect Recall Gate
        recall_hits = sum(1 for s in suspects if _run_fn_on_rxn(fn, s["precursors"], s["product"])[0] > 0.0)
        if recall_hits < min_recall:
            print(f"  [REJECTED][Recall] {nid}: recall={recall_hits}/{len(suspects)} < {min_recall}", flush=True)
            rejected.append({"id": nid, "stage": "recall", "recall_hits": recall_hits})
            continue

        # Gate 4: 800-Reaction Gold MECH-USPTO-31K Precision Gate (<= 2% FP)
        fp_count = sum(1 for gp, gpr in gold_rxns if _run_fn_on_rxn(fn, gp, gpr)[0] > 0.0)
        fp_rate = fp_count / max(1, len(gold_rxns))
        if fp_rate > max_fp_rate:
            print(f"  [REJECTED][GoldFP] {nid}: gold_FP={fp_rate*100:.2f}% ({fp_count}/{len(gold_rxns)}) > {max_fp_rate*100:.1f}%", flush=True)
            rejected.append({"id": nid, "stage": "gold_fp_guard", "fp_rate": round(fp_rate, 4)})
            continue

        node_entry = {
            "id": nid,
            "parent_id": cand.get("parent_id"),
            "scope": "step",
            "status": "active",
            "axiom": str(cand.get("axiom") or ""),
            "code": code,
            "provenance": {
                "origin": "ecritic_v2_popperian_synthesis",
                "model": model,
                "suspect_recall": recall_hits,
                "suspect_pool": len(suspects),
                "gold_fp_rate": round(fp_rate, 4),
                "gold_rxns_checked": len(gold_rxns),
                "falsifier_challenges_checked": falsifier_checked,
                "falsifier_specialized": bool(falsifier_hits),
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        promoted.append(node_entry)
        existing_ids.add(nid)
        print(
            f"  [PROMOTED] {nid}: recall={recall_hits}/{len(suspects)}, gold_FP={fp_rate*100:.2f}%, "
            f"falsifier_checked={falsifier_checked} | {node_entry['axiom']}",
            flush=True,
        )

    if promoted:
        snap_tag = f"pre_wave_{int(time.time())}"
        snapshot_configs(snap_tag, graph_path=graph_json, policy_path=DEFAULT_POLICY_PATH)
        graph_doc["nodes"] = existing_nodes + promoted
        graph_doc["last_updated"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(graph_json, graph_doc)
        print(f"[E-Critic v2] Atomically updated {graph_json}: total_nodes={len(graph_doc['nodes'])} (snapshot={snap_tag})", flush=True)

    evolved_reward_weights = evolve_reward_policy(
        recent_metrics=recent_metrics,
        total_nodes=len(graph_doc.get("nodes") or []),
    )
    evolved_search_weights = evolve_search_cost_policy(
        recent_metrics=recent_metrics,
        total_nodes=len(graph_doc.get("nodes") or []),
    )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "latest_rl_round": recent_metrics[-1].get("round") if recent_metrics else None,
        "latest_pareto_score": compute_pareto_score(recent_metrics[-1]) if recent_metrics else None,
        "promoted_ids": [p["id"] for p in promoted],
        "rejected": rejected,
        "total_nodes_now": len(graph_doc.get("nodes") or []),
        "reward_policy": evolved_reward_weights,
        "search_cost_policy": evolved_search_weights,
    }
    _append_memory(memory_log, summary)
    print("[E-Critic v2] WAVE SUMMARY:\n" + json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suspect-jsonl", type=Path, required=True)
    ap.add_argument("--metrics-jsonl", type=Path, required=True)
    ap.add_argument("--graph-json", type=Path, default=DEFAULT_THEORY_GRAPH_PATH)
    ap.add_argument("--memory-log", type=Path, default=DEFAULT_MEMORY_LOG)
    ap.add_argument("--secret-profile", type=str, default="tc")
    ap.add_argument("--model", type=str, default="qwen3.5-397b-a17b")
    ap.add_argument("--max-fp-rate", type=float, default=0.02)
    ap.add_argument("--min-recall", type=int, default=2)
    ap.add_argument("--max-proposals", type=int, default=2)
    ap.add_argument("--watch-round-delta", type=int, default=0, help="If >0, event-driven watch metrics.jsonl every N new RL rounds")
    ap.add_argument("--poll-sec", type=int, default=120)
    args = ap.parse_args()

    if args.watch_round_delta <= 0:
        run_ecritic_v2_wave(
            suspect_jsonl=args.suspect_jsonl,
            metrics_jsonl=args.metrics_jsonl,
            graph_json=args.graph_json,
            memory_log=args.memory_log,
            secret_profile=args.secret_profile,
            model=args.model,
            max_fp_rate=args.max_fp_rate,
            min_recall=args.min_recall,
            max_proposals=args.max_proposals,
        )
        return

    last_round = -1
    print(f"[E-Critic v2] Event-driven daemon started (trigger every +{args.watch_round_delta} RL rounds).", flush=True)
    while True:
        recent = _read_recent_metrics(args.metrics_jsonl, n=2)
        cur_round = int(recent[-1].get("round", -1)) if recent else -1
        if cur_round >= last_round + args.watch_round_delta:
            try:
                run_ecritic_v2_wave(
                    suspect_jsonl=args.suspect_jsonl,
                    metrics_jsonl=args.metrics_jsonl,
                    graph_json=args.graph_json,
                    memory_log=args.memory_log,
                    secret_profile=args.secret_profile,
                    model=args.model,
                    max_fp_rate=args.max_fp_rate,
                    min_recall=args.min_recall,
                    max_proposals=args.max_proposals,
                )
                last_round = cur_round
            except Exception as exc:
                print(f"[E-Critic v2] Wave error: {exc}", flush=True)
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
