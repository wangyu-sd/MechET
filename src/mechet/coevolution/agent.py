#!/usr/bin/env python3
"""Unified Transactional Co-Evolution Agent (`python -m mechet.coevolution.agent`).

Replaces the legacy dual-daemon setup with ONE clean, cohesive agent that in each RL wave:
  1. Reads zero-leakage RL telemetry (`metrics.jsonl` + `suspect_reactions.jsonl`).
  2. Evolves Step Critics (Two-Stage Stratified -> Full MECH-USPTO-31K gate),
     Route Leaves, and Compositional Reward AST mutations (`WRAP_WITH_GATE` / `BRANCH_REGIME` /
     `SPLICE_NEW_LEAF` / `REPLACE_SUBTREE`).
  3. Updates bounded `reward_policy` & `search_policy` weights.
  4. Atomically commits `configs/coevolution_state.json` (and mirrors active fields to legacy
     paths while in-flight RL runs finish, guaranteeing zero training downtime).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .archive import (
    compute_counterfactual_textgrad_attribution,
    insert_into_island,
    run_island_ring_migration,
    sample_pareto_crossover_parents,
    select_active_island,
    select_dgm_stepping_stones,
    update_map_elites_pareto_archive,
    update_meta_operator_bandit,
)
from .gates import gate_reward_ast, gate_route_leaf, gate_step_critic_two_stage
from .reward_ast import DEFAULT_STATE_PATH, ROOT_DIR
from .sandbox import apply_code_diff, atomic_write_json, compile_sandboxed, verify_code_in_subprocess

DEFAULT_SECRETS_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/secrets/api_keys.json")
LEGACY_TG_PATH = ROOT_DIR / "configs" / "ecritic_theory_graph_v1.json"
LEGACY_AR_PATH = ROOT_DIR / "configs" / "autoreward_tree_v4.json"
LEGACY_RP_PATH = ROOT_DIR / "configs" / "reward_policy_v1.json"
LEGACY_SP_PATH = ROOT_DIR / "configs" / "search_cost_policy_v1.json"

SYSTEM_PROMPT = """You are the autonomous Retro-E-Plan Darwinian Co-Evolution Scientist & RL Control Agent.
You directly govern BOTH (A) the RL training control plane and (B) Darwinian evolution of the
Compositional Reward AST, Step Critics, and Route Leaves.

On every wave you receive:
  - Full live RL telemetry (closed_rate_pct, mean_reward, grad_norm, rollout_seconds, jepa_seconds, opsd_terms, chemo_pen, macro_gate)
  - Episodic Control Memory (your previous interventions and their observed delta_closed / delta_reward / delta_grad)
  - Current training_control and rollback_cooldown_remaining
  - Current Compositional Reward AST + recent ast_history versions
  - Active Step Critics & Active Route Leaves (with ids, clades, weights, axioms)
  - Recent suspect reactions

Your responsibilities (use scientific reasoning, NOT blind rule stacking):
  1. `training_control`: Directly choose `decision` (`CONTINUE` | `ROLLBACK_AND_RELAX` | `CONVERGED_STOP`)
     and continuous control parameters (`kl_beta` in [0.01, 0.08], `entropy_alpha` in [0.002, 0.02],
     `lr` in [2e-7, 3e-6], `failed_or_weight` in [0.0, 0.30], `chemo_penalty_scale` in [0.15, 0.65],
     `refresh_kl_ref`: bool). If closure or reward is degrading, diagnose why and relax/prune/rollback;
     respect `rollback_cooldown_remaining`.
     ANTI-STAGNATION DIRECTIVE: If `lr <= 3.0e-7` and `kl_beta >= 0.06` while `grad_norm < 5.5` and
     recent average closure is stagnant (< 12%) over >= 2 waves, the policy is OVER-CONSTRAINED / FROZEN
     near the KL anchor! Do NOT stay pinned at tiny `lr` and max `kl_beta`; actively UNLOCK learning by
     raising `lr` to [6e-7, 1.2e-6], lowering `kl_beta` to [0.02, 0.04], raising `entropy_alpha` to
     [0.008, 0.014], and setting `refresh_kl_ref=true` when advancing to a better basin.
  2. `darwinian_pruning`: True Darwinian selection! Deactivate redundant or overly harsh/false-positive
     step critics (`deactivate_step_critics`, up to 4) or route leaves (`deactivate_route_leaves`, up to 2),
     or reweight nodes (`reweight_nodes`, weight in [0.1, 2.0]) to prevent critic bloat.
  3. `proposals`: Propose 0 to 2 new executable Python/RDKit programs (`scope="route"` or `scope="step"`),
     each linked to an existing `parent_id`. Propose 0 when policy is under stress and needs pruning/stabilization.
  4. `ast_mutation`: Evolve, crossover, simplify, or roll back the Compositional Reward AST using ops:
     CLAMP, WEIGHTED_SUM, MIN, MAX, SOFTMIN, GATE, IF_REGIME (has_warhead | polycyclic_ge4 | high_fsp3 | chiral_ge2 | large_mw), LEAF, CONST.
     Supported `mutation_op`: NONE | AST_CROSSOVER | WRAP_WITH_GATE | BRANCH_REGIME | SPLICE_NEW_LEAF | REPLACE_SUBTREE | SIMPLIFY_AST | ROLLBACK_AST (set `rollback_version` int).
     Use the provided MAP-Elites Pareto Crossover Parents, DGM Stepping Stones, Counterfactual TextGrad Node Attribution (top_firing / zombies / blind_spot_suspects), and Meta-Operator UCB1 Bandit to make targeted, high-signal evolutionary moves.

Sandbox helpers (NO imports, NO try/except, NO dunders):
  has_smarts, count_smarts, heavy_atoms, ring_count, chiral_centers, mol_wt,
  canonical_smiles, pg_tags, warhead_tags, oxidation_proxy, fsp3, parse_mol, math.

Return STRICT JSON ONLY:
{
  "reflection": "deep causal diagnosis of chemistry quality, critic bloat, and RL stability",
  "training_control": {
    "decision": "CONTINUE|ROLLBACK_AND_RELAX|CONVERGED_STOP",
    "regime_label": "short descriptive label",
    "kl_beta": 0.04,
    "entropy_alpha": 0.008,
    "lr": 1.0e-6,
    "failed_or_weight": 0.15,
    "chemo_penalty_scale": 0.35,
    "refresh_kl_ref": false,
    "rationale": "why these exact values"
  },
  "darwinian_pruning": {
    "deactivate_step_critics": [{"id": "EXISTING_STEP_ID", "reason": "..."}],
    "deactivate_route_leaves": [{"id": "EXISTING_ROUTE_ID", "reason": "..."}],
    "reweight_nodes": [{"id": "EXISTING_ID", "weight": 0.6, "reason": "..."}]
  },
  "proposals": [
    {
      "id": "AR_RXX_NAME",
      "parent_id": "EXISTING_ID",
      "clade": "redox_economy|protecting_group_economy|chemoselectivity_strategy|skeleton_topology|stereochemistry|substitution_activation",
      "mutation_type": "ROUTE_ELEVATION|DE_NOVO|CROSSOVER|FALSIFIER_SPECIALIZE",
      "scope": "route|step",
      "axiom": "first-principles organic chemistry axiom",
      "code": "def score_route(route_rxns, root_mol, leaf_mols):\\n    ...\\n    return (0.0, '')",
      "code_diff": [{"search": "optional exact snippet from parent_id code", "replace": "replacement"}]
    }
  ],
  "ast_mutation": {
    "mutation_op": "NONE|WRAP_WITH_GATE|BRANCH_REGIME|SPLICE_NEW_LEAF|REPLACE_SUBTREE|SIMPLIFY_AST|ROLLBACK_AST",
    "rollback_version": null,
    "rationale": "...",
    "reward_ast": null
  }
}
"""


def clamp_llm_control(
    llm_ctrl: dict[str, Any],
    current_ctrl: dict[str, Any],
    doc: dict[str, Any],
    cur_round: int,
    last_rollback_round: int,
    rollback_cooldown_rounds: int = 8,
) -> tuple[str, str, dict[str, Any], bool]:
    """Thin numeric actuator clamp + rollback cooldown (NO hardcoded regime override of LLM)."""
    rp = dict(doc.get("reward_policy") or {})
    cur_chemo = float(rp.get("chemo_penalty_scale", 0.35))

    def _f(key: str, default: float, lo: float, hi: float) -> float:
        try:
            v = float(llm_ctrl.get(key, default))
        except Exception:
            v = default
        return max(lo, min(hi, v))

    next_ctrl = {
        "kl_beta": round(_f("kl_beta", float(current_ctrl.get("kl_beta", 0.04)), 0.01, 0.08), 4),
        "entropy_alpha": round(_f("entropy_alpha", float(current_ctrl.get("entropy_alpha", 0.008)), 0.002, 0.02), 5),
        "lr": round(_f("lr", float(current_ctrl.get("lr", 1.0e-6)), 2.0e-7, 3.0e-6), 9),
        "failed_or_weight": round(_f("failed_or_weight", float(current_ctrl.get("failed_or_weight", 0.15)), 0.0, 0.30), 3),
        "refresh_kl_ref": bool(llm_ctrl.get("refresh_kl_ref", False)),
    }
    next_chemo = round(_f("chemo_penalty_scale", cur_chemo, 0.15, 0.65), 3)
    rp["chemo_penalty_scale"] = next_chemo
    doc["reward_policy"] = rp

    raw_dec = str(llm_ctrl.get("decision") or "CONTINUE").upper().strip()
    if raw_dec not in ("CONTINUE", "ROLLBACK_AND_RELAX", "CONVERGED_STOP"):
        raw_dec = "CONTINUE"

    cooldown_blocked = False
    if raw_dec == "ROLLBACK_AND_RELAX" and last_rollback_round > 0 and (cur_round - last_rollback_round) < rollback_cooldown_rounds:
        raw_dec = "CONTINUE"
        cooldown_blocked = True

    regime = str(llm_ctrl.get("regime_label") or ("COOLDOWN_CONTINUE" if cooldown_blocked else "LLM_GOVERNED"))[:48]
    return raw_dec, regime, next_ctrl, cooldown_blocked


def _load_episodic_memory(control_log_path: Path | None, recent_metrics: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Read last 4 control waves + last rollback round for closed-loop episodic memory."""
    if control_log_path is None or not control_log_path.exists():
        return [], 0
    rows = []
    last_rb = 0
    for ln in control_log_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
            rows.append(r)
            if str(r.get("decision", "")).upper() == "ROLLBACK_AND_RELAX":
                last_rb = max(last_rb, int(r.get("round", 0)))
        except Exception:
            pass
    cur_closed = (sum(float(m.get("closed_rate_pct", 0.0)) for m in recent_metrics[-4:]) / max(1, len(recent_metrics[-4:]))) if recent_metrics else 0.0
    cur_grad = (sum(float(m.get("grad_norm", 0.0)) for m in recent_metrics[-4:]) / max(1, len(recent_metrics[-4:]))) if recent_metrics else 0.0
    mem = []
    for r in rows[-4:]:
        prev_closed = r.get("obs_avg_closed_pct")
        prev_grad = r.get("obs_avg_grad_norm")
        mem.append({
            "round": r.get("round"),
            "decision": r.get("decision"),
            "regime": r.get("regime"),
            "training_control": r.get("training_control"),
            "chemo_penalty_scale": r.get("chemo_penalty_scale"),
            "pruned_critics": r.get("darwinian_deactivated"),
            "promoted": r.get("promoted"),
            "applied_ops": r.get("applied_ops"),
            "ast_version": r.get("ast_version"),
            "obs_avg_closed_pct": prev_closed,
            "delta_closed_to_now": round(cur_closed - float(prev_closed), 2) if prev_closed is not None else None,
            "delta_grad_to_now": round(cur_grad - float(prev_grad), 2) if prev_grad is not None else None,
        })
    return mem, last_rb


def compute_homeostasis_control(
    recent_metrics: list[dict[str, Any]],
    current_ctrl: dict[str, Any],
    doc: dict[str, Any],
    llm_action: str = "HOLD",
) -> tuple[str, str, dict[str, Any], bool]:
    """Offline-only emergency fallback used ONLY by trainer if host LLM daemon times out."""
    ctrl = {
        "kl_beta": float(current_ctrl.get("kl_beta", 0.04)),
        "entropy_alpha": float(current_ctrl.get("entropy_alpha", 0.008)),
        "lr": float(current_ctrl.get("lr", 1.0e-6)),
        "failed_or_weight": float(current_ctrl.get("failed_or_weight", 0.15)),
        "refresh_kl_ref": False,
    }
    if not recent_metrics:
        return "CONTINUE", "OFFLINE_WARMUP", ctrl, True
    win = recent_metrics[-4:]
    n = len(win)
    avg_closed = sum(float(m.get("closed_rate_pct", 0.0)) for m in win) / n
    avg_rew = sum(float(m.get("mean_reward", 0.0)) for m in win) / n
    avg_grad = sum(float(m.get("grad_norm", 0.0)) for m in win) / n
    if avg_closed < 4.0 or avg_rew < -0.18:
        ctrl["lr"] = round(max(2.5e-7, ctrl["lr"] * 0.65), 9)
        ctrl["entropy_alpha"] = round(max(0.003, min(0.006, ctrl["entropy_alpha"] * 0.6)), 5)
        ctrl["failed_or_weight"] = 0.0
        ctrl["refresh_kl_ref"] = True
        return "ROLLBACK_AND_RELAX", "OFFLINE_EMERGENCY_ROLLBACK", ctrl, False
    if avg_grad > 4.5:
        ctrl["refresh_kl_ref"] = True
    return "CONTINUE", "OFFLINE_HOLD", ctrl, True


def migrate_legacy_to_unified_state(state_path: Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
    """Consolidate the 4 legacy JSON configs into one clean `configs/coevolution_state.json`."""
    tg = json.loads(LEGACY_TG_PATH.read_text(encoding="utf-8")) if LEGACY_TG_PATH.exists() else {"nodes": []}
    ar = json.loads(LEGACY_AR_PATH.read_text(encoding="utf-8")) if LEGACY_AR_PATH.exists() else {"nodes": []}
    rp = json.loads(LEGACY_RP_PATH.read_text(encoding="utf-8")) if LEGACY_RP_PATH.exists() else {}
    sp = json.loads(LEGACY_SP_PATH.read_text(encoding="utf-8")) if LEGACY_SP_PATH.exists() else {}

    step_critics = list(tg.get("nodes") or [])
    for n in ar.get("nodes") or []:
        if n.get("scope") == "step" and not any(x.get("id") == n.get("id") for x in step_critics):
            step_critics.append(n)
    route_leaves = [n for n in (ar.get("nodes") or []) if n.get("scope") == "route"]

    doc = {
        "version": "coevolution_state_v1",
        "owner": "Retro-E-Plan Unified Co-Evolution Agent",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "ast_version": int(ar.get("ast_version", 1)),
        "reward_ast": ar.get("reward_ast"),
        "ast_history": list(ar.get("ast_history") or []),
        "step_critics": step_critics,
        "route_leaves": route_leaves,
        "pruned_branches": list(ar.get("pruned_branches") or []),
        "reward_policy": rp,
        "search_policy": sp,
    }
    atomic_write_json(state_path, doc)
    return doc


def _mirror_to_legacy(doc: dict[str, Any]) -> None:
    """Mirror updated unified state to legacy JSONs so in-flight Stage-2g hot-reloads seamlessly."""
    if LEGACY_AR_PATH.exists():
        ar = json.loads(LEGACY_AR_PATH.read_text(encoding="utf-8"))
        ar["reward_ast"] = doc.get("reward_ast")
        ar["ast_version"] = doc.get("ast_version", 1)
        ar["ast_history"] = doc.get("ast_history") or []
        ar["pruned_branches"] = doc.get("pruned_branches") or []
        # Sync Darwinian pruning/reweighting of step_critics into non-route nodes + updated route_leaves
        step_by_id = {str(n.get("id")): n for n in (doc.get("step_critics") or [])}
        non_route = []
        for n in (ar.get("nodes") or []):
            if n.get("scope") != "route":
                upd = step_by_id.get(str(n.get("id")))
                if upd is not None:
                    n = dict(n)
                    n["status"] = upd.get("status", n.get("status", "active"))
                    if "weight" in upd:
                        n["weight"] = upd["weight"]
                non_route.append(n)
        ar["nodes"] = non_route + list(doc.get("route_leaves") or [])
        ar["last_updated"] = doc["updated_at"]
        atomic_write_json(LEGACY_AR_PATH, ar)
    if LEGACY_TG_PATH.exists():
        tg = json.loads(LEGACY_TG_PATH.read_text(encoding="utf-8"))
        tg["nodes"] = [n for n in (doc.get("step_critics") or []) if n.get("scope") != "step" or "verify_step" in str(n.get("code", ""))]
        tg["last_updated"] = doc["updated_at"]
        atomic_write_json(LEGACY_TG_PATH, tg)
    if doc.get("reward_policy"):
        atomic_write_json(LEGACY_RP_PATH, doc["reward_policy"])
    if doc.get("search_policy"):
        atomic_write_json(LEGACY_SP_PATH, doc["search_policy"])


def _call_llm(base_url: str, api_key: str, model: str, user_prompt: str) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        "temperature": 0.3,
        "max_tokens": 10240,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=200) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = str(data["choices"][0]["message"].get("content") or "").strip()
    s, e = txt.find("{"), txt.rfind("}")
    return json.loads(txt[s : e + 1]) if (s >= 0 and e > s) else {}


def _update_policies_bounded(doc: dict[str, Any], recent_metrics: list[dict[str, Any]]) -> None:
    """Bounded zero-leakage telemetry calibration of reward_policy & search_policy."""
    if not recent_metrics:
        return
    n = len(recent_metrics)
    mean_closed = sum(float(m.get("closed_rate_pct", 0.0)) for m in recent_metrics) / n
    mean_chemo = sum(float(m.get("mean_chemo_pen_closed", 0.0)) for m in recent_metrics) / n
    mean_macro = sum(float(m.get("mean_macro_gate_closed", 0.0)) for m in recent_metrics) / n
    total_nodes = len(doc.get("step_critics") or [])

    sp = doc.get("search_policy") or {}
    w = dict(sp.get("weights") or {})
    if w:
        tgt_in = 0.60 * (7.0 / max(7.0, float(total_nodes))) ** 0.5
        if mean_closed < 12.0:
            tgt_in *= 0.90
        w["in_search_chemo_weight"] = round(max(0.15, min(2.0, 0.5 * w.get("in_search_chemo_weight", 0.4) + 0.5 * tgt_in)), 3)
        w["route_rerank_tg_weight"] = round(max(0.5, min(4.0, 0.5 * w.get("route_rerank_tg_weight", 1.7) + 0.5 * (1.5 + (0.2 if mean_chemo > 0.30 else 0.0)))), 3)
        w["route_rerank_chemo_weight"] = round(max(0.5, min(4.0, 0.5 * w.get("route_rerank_chemo_weight", 1.6) + 0.5 * (1.5 + (0.2 if mean_macro < 0.70 else 0.0)))), 3)
        sp["weights"] = w
        sp["updated_at"] = datetime.now(timezone.utc).isoformat()
        doc["search_policy"] = sp


def apply_darwinian_pruning(
    doc: dict[str, Any],
    pruning_spec: dict[str, Any],
    min_active_steps: int = 12,
    min_active_routes: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute true Darwinian selection: deactivate redundant/harsh critics or reweight active nodes."""
    deactivated: list[dict[str, Any]] = []
    reweighted: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    step_nodes = doc.get("step_critics") or []
    active_step_cnt = sum(1 for n in step_nodes if str(n.get("status", "active")) == "active")
    for item in (pruning_spec.get("deactivate_step_critics") or [])[:4]:
        if active_step_cnt <= min_active_steps:
            break
        tid = str(item.get("id") if isinstance(item, dict) else item).strip()
        reason = str(item.get("reason", "darwinian_pruned")) if isinstance(item, dict) else "darwinian_pruned"
        for n in step_nodes:
            if str(n.get("id")) == tid and str(n.get("status", "active")) == "active":
                n["status"] = "pruned_darwinian"
                n["pruned_at"] = now_iso
                n["prune_reason"] = reason[:200]
                active_step_cnt -= 1
                deactivated.append({"id": tid, "scope": "step", "reason": reason[:200], "ts": now_iso})
                break

    route_nodes = doc.get("route_leaves") or []
    active_route_cnt = sum(1 for n in route_nodes if str(n.get("status", "active")) == "active")
    for item in (pruning_spec.get("deactivate_route_leaves") or [])[:2]:
        if active_route_cnt <= min_active_routes:
            break
        tid = str(item.get("id") if isinstance(item, dict) else item).strip()
        reason = str(item.get("reason", "darwinian_pruned")) if isinstance(item, dict) else "darwinian_pruned"
        for n in route_nodes:
            if str(n.get("id")) == tid and str(n.get("status", "active")) == "active":
                n["status"] = "pruned_darwinian"
                n["pruned_at"] = now_iso
                n["prune_reason"] = reason[:200]
                active_route_cnt -= 1
                deactivated.append({"id": tid, "scope": "route", "reason": reason[:200], "ts": now_iso})
                break

    for item in (pruning_spec.get("reweight_nodes") or [])[:4]:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("id") or "").strip()
        try:
            new_w = round(max(0.1, min(2.0, float(item.get("weight", 1.0)))), 3)
        except Exception:
            continue
        for n in step_nodes + route_nodes:
            if str(n.get("id")) == tid and str(n.get("status", "active")) == "active":
                old_w = float(n.get("weight", 1.0))
                n["weight"] = new_w
                reweighted.append({"id": tid, "old_weight": old_w, "new_weight": new_w, "reason": str(item.get("reason", ""))[:160]})
                break

    return deactivated, reweighted


def run_wave(
    metrics_jsonl: Path,
    suspect_jsonl: Path,
    state_path: Path = DEFAULT_STATE_PATH,
    secret_profile: str = "tc",
    model: str = "minimax-m4-external",
    challenger_model: str = "qwen3.5-397b-a17b",
    max_full_fp: float = 0.015,
    current_ctrl: dict[str, Any] | None = None,
    control_log_path: Path | None = None,
    req_round: int = 0,
) -> dict[str, Any]:
    if not state_path.exists():
        migrate_legacy_to_unified_state(state_path)
    doc = json.loads(state_path.read_text(encoding="utf-8"))
    secrets = json.loads(DEFAULT_SECRETS_JSON.read_text(encoding="utf-8"))
    prof = secrets[secret_profile]

    recent = [json.loads(ln) for ln in metrics_jsonl.read_text(encoding="utf-8").splitlines()[-6:] if ln.strip()] if metrics_jsonl.exists() else []
    suspects = [json.loads(ln) for ln in suspect_jsonl.read_text(encoding="utf-8").splitlines()[-10:] if ln.strip()] if suspect_jsonl.exists() else []
    cur_round = int(req_round or (recent[-1].get("round", 0) if recent else 0))

    episodic_mem, last_rb_round = _load_episodic_memory(control_log_path, recent)
    cooldown_rem = max(0, 8 - (cur_round - last_rb_round)) if last_rb_round > 0 else 0
    wave_idx = max(0, cur_round // 4)

    # Frontier Signals: 3-Island MAP-Elites Pareto Archive, DGM Stepping Stones, Live TextGrad Attribution, Meta-Bandit
    if episodic_mem:
        last_m = episodic_mem[-1]
        prev_ops = list(last_m.get("applied_ops") or [])
        dc = last_m.get("delta_closed_to_now")
        if prev_ops and dc is not None:
            update_meta_operator_bandit(doc, prev_ops, reward_signal=max(-1.0, min(1.0, float(dc) / 10.0)))
    meta_bandit = update_meta_operator_bandit(doc, [], reward_signal=0.0)
    active_island, island_goal, pareto_parents = select_active_island(doc, wave_idx)
    dgm_routes, route_clades = select_dgm_stepping_stones(doc.get("route_leaves") or [], k=14)
    dgm_steps, step_clades = select_dgm_stepping_stones(doc.get("step_critics") or [], k=18)
    textgrad_attr = compute_counterfactual_textgrad_attribution(doc.get("step_critics") or [], suspects, max_suspects=40)

    ast_hist_summary = [
        {"v": h.get("version"), "op": h.get("mutation"), "margin": h.get("margin"), "heldout": h.get("heldout_margin"), "rationale": str(h.get("rationale", ""))[:80]}
        for h in (doc.get("ast_history") or [])[-5:]
    ]

    tel_keys = (
        "round", "closed_rate_pct", "mean_reward", "grad_norm", "rollout_seconds",
        "jepa_seconds", "opsd_terms", "convergent_count", "mean_lls_closed",
        "mean_chemo_pen_closed", "mean_macro_gate_closed",
    )
    user_prompt = (
        f"CURRENT ROUND: {cur_round} | ACTIVE ISLAND: {active_island} ({island_goal}) | ROLLBACK COOLDOWN: {cooldown_rem} rounds\n\n"
        f"RL TELEMETRY (LAST 6 ROUNDS):\n{json.dumps([{k: m.get(k) for k in tel_keys} for m in recent], indent=2)}\n\n"
        f"CURRENT TRAINING CONTROL & REWARD POLICY:\n{json.dumps({**(current_ctrl or {}), 'chemo_penalty_scale': (doc.get('reward_policy') or {}).get('chemo_penalty_scale', 0.35)}, indent=2)}\n\n"
        f"EPISODIC CONTROL MEMORY (PREVIOUS WAVES & CAUSAL DELTAS):\n{json.dumps(episodic_mem, indent=2)}\n\n"
        f"META-EVOLUTION OPERATOR BANDIT (UCB1 PRIORITIES):\n{json.dumps(meta_bandit, indent=2)}\n\n"
        f"ISLAND MAP-ELITES PARETO CROSSOVER PARENTS ({len(pareto_parents)} elites, active=v{doc.get('ast_version', 1)}):\n{json.dumps(pareto_parents, indent=2)[:2800]}\n"
        f"RECENT AST HISTORY:\n{json.dumps(ast_hist_summary, indent=2)}\n\n"
        f"COUNTERFACTUAL TEXTGRAD NODE ATTRIBUTION (LIVE REPLAY ON SUSPECTS):\n{json.dumps(textgrad_attr, indent=2)}\n\n"
        f"DGM STEPPING-STONE ROUTE LEAVES (clade_counts={route_clades}):\n{json.dumps(dgm_routes, indent=2)}\n\n"
        f"DGM STEPPING-STONE STEP CRITICS (clade_counts={step_clades}):\n{json.dumps(dgm_steps, indent=2)}"
    )

    # Dual-Model Adversarial Ensemble: Chief Governor + Diversity Challenger run in parallel!
    def _safe_call(mdl: str) -> tuple[dict[str, Any], bool]:
        if not mdl:
            return {}, False
        for attempt in range(2):
            try:
                return _call_llm(prof["base_url"], prof["api_key"], mdl, user_prompt), True
            except Exception as exc:
                print(f"[Unified CoEvolution Agent] LLM ({mdl}) attempt {attempt+1} failed ({exc}).", flush=True)
        return {}, False

    if challenger_model and challenger_model != model:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_main = pool.submit(_safe_call, model)
            f_chal = pool.submit(_safe_call, challenger_model)
            parsed, llm_ok = f_main.result()
            parsed_chal, chal_ok = f_chal.result()
    else:
        parsed, llm_ok = _safe_call(model)
        parsed_chal, chal_ok = {}, False

    # Seamless Chief Governor failover: if primary fails JSON parse, promote successful Challenger!
    if (not llm_ok or not parsed) and chal_ok and parsed_chal:
        print(f"[Unified CoEvolution Agent] Promoting Challenger ({challenger_model}) as Chief Governor failover!", flush=True)
        parsed, llm_ok = parsed_chal, True
        parsed_chal, chal_ok = {}, False

    promoted, pruned = [], []
    darwinian_deactivated, reweighted = [], []
    tournament_log: list[dict[str, Any]] = []
    ast_promoted = False
    ast_op_applied = "NONE"
    ast_winner_model = None
    migrations: list[dict[str, Any]] = []

    if llm_ok and parsed:
        # 1. True Darwinian Pruning & Reweighting (governed by Chief Scientist)
        pruning_spec = parsed.get("darwinian_pruning") or {}
        darwinian_deactivated, reweighted = apply_darwinian_pruning(doc, pruning_spec)
        pruned.extend(darwinian_deactivated)

        # 2. Dual-Model Ensemble Proposals (with surgical code_diff + process-isolated timeout sandbox + 31k Popperian gate)
        code_by_id = {str(n["id"]): str(n.get("code") or "") for n in (doc.get("route_leaves") or []) + (doc.get("step_critics") or [])}
        existing_ids = set(code_by_id.keys())
        all_cands: list[tuple[str, dict[str, Any]]] = [(model, c) for c in (parsed.get("proposals") or [])[:2]]
        if chal_ok and parsed_chal:
            all_cands.extend((challenger_model, c) for c in (parsed_chal.get("proposals") or [])[:2])

        for src_mdl, cand in all_cands:
            nid = str(cand.get("id") or f"AR_U{len(existing_ids)+1:02d}").strip()
            if nid in existing_ids:
                nid = f"{nid}_v{len(existing_ids)}"
            scope = str(cand.get("scope") or "route").lower()
            code = str(cand.get("code") or "").strip()
            pid = str(cand.get("parent_id") or "AR00_ROOT_BASE_REWARD")
            if not code and cand.get("code_diff") and pid in code_by_id:
                patched, perr = apply_code_diff(code_by_id[pid], cand.get("code_diff") or [])
                if patched is None:
                    pruned.append({"id": nid, "model": src_mdl, "scope": scope, "stage": "code_diff", "reason": perr, "ts": datetime.now(timezone.utc).isoformat()})
                    continue
                code = patched
            if not code:
                continue
            # Hard process-isolated timeout guard before in-process compile/gate
            ok_sub, err_sub = verify_code_in_subprocess(code, scope, timeout_sec=3.0)
            if not ok_sub:
                pruned.append({"id": nid, "model": src_mdl, "scope": scope, "stage": "subprocess_sandbox", "reason": err_sub, "ts": datetime.now(timezone.utc).isoformat()})
                tournament_log.append({"kind": "proposal", "id": nid, "model": src_mdl, "passed": False, "stage": "subprocess_sandbox", "reason": err_sub})
                continue
            fn, err = compile_sandboxed(code, scope)
            if fn is None:
                pruned.append({"id": nid, "model": src_mdl, "scope": scope, "stage": "sandbox", "reason": err, "ts": datetime.now(timezone.utc).isoformat()})
                continue
            ok, fit = gate_route_leaf(fn) if scope == "route" else gate_step_critic_two_stage(fn, max_full_fp=max_full_fp)
            tournament_log.append({"kind": "proposal", "id": nid, "model": src_mdl, "scope": scope, "passed": ok, **fit})
            if not ok:
                pruned.append({"id": nid, "model": src_mdl, "scope": scope, **fit, "ts": datetime.now(timezone.utc).isoformat()})
                continue
            entry = {
                "id": nid,
                "parent_id": pid,
                "proposer_model": src_mdl,
                "island": active_island,
                "generation": int(cand.get("generation", 2)),
                "mutation_type": str(cand.get("mutation_type") or "ROUTE_ELEVATION"),
                "clade": str(cand.get("clade") or "chemoselectivity_strategy"),
                "scope": scope,
                "status": "active",
                "weight": 1.0,
                "axiom": str(cand.get("axiom") or ""),
                "code": code,
                "fitness": fit,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            (doc["route_leaves"] if scope == "route" else doc["step_critics"]).append(entry)
            existing_ids.add(nid)
            code_by_id[nid] = code
            promoted.append(nid)

        # 3. Dual-Model AST Tournament (Feedback + Unseen Held-Out Validation Gate + Island Archive)
        ast_cands: list[tuple[str, dict[str, Any]]] = [(model, parsed.get("ast_mutation") or {})]
        if chal_ok and parsed_chal and isinstance(parsed_chal.get("ast_mutation"), dict):
            ast_cands.append((challenger_model, parsed_chal.get("ast_mutation") or {}))

        rmap = {}
        for nd in doc.get("route_leaves") or []:
            if str(nd.get("status", "active")) == "active":
                fn_r, _ = compile_sandboxed(str(nd.get("code") or ""), "route")
                if fn_r is not None:
                    rmap[str(nd["id"])] = {"id": str(nd["id"]), "weight": float(nd.get("weight", 1.0)), "fn": fn_r}
        prev_margin = None
        if isinstance(doc.get("reward_ast"), dict) and doc["reward_ast"].get("op"):
            _ok_prev, _fit_prev = gate_reward_ast(doc["reward_ast"], rmap, min_margin=-9.0, require_compositional=False)
            if "margin" in _fit_prev:
                prev_margin = float(_fit_prev["margin"])

        best_ast_win = None
        for src_mdl, ast_mut in ast_cands:
            mut_op = str(ast_mut.get("mutation_op") or "NONE").upper().strip()
            if mut_op == "ROLLBACK_AST" and ast_mut.get("rollback_version") is not None and src_mdl == model:
                tgt_v = int(ast_mut["rollback_version"])
                for h in reversed(doc.get("ast_history") or []):
                    if int(h.get("version", -1)) == tgt_v and isinstance(h.get("reward_ast"), dict):
                        best_ast_win = (999.0, src_mdl, f"ROLLBACK_AST_TO_v{tgt_v}", ast_mut.get("rationale"), h["reward_ast"], {"margin": h.get("margin", 0.12), "heldout_margin": h.get("heldout_margin", 0.12)})
                        break
            elif isinstance(ast_mut.get("reward_ast"), dict) and ast_mut["reward_ast"].get("op"):
                cand_ast = ast_mut["reward_ast"]
                require_comp = mut_op != "SIMPLIFY_AST"
                ok_ast, fit_ast = gate_reward_ast(cand_ast, rmap, min_margin=0.06, prev_margin=(None if mut_op == "SIMPLIFY_AST" else prev_margin), require_compositional=require_comp)
                tournament_log.append({"kind": "ast", "model": src_mdl, "op": mut_op, "passed": ok_ast, **fit_ast})
                if ok_ast:
                    sc = float(fit_ast.get("combined_margin", fit_ast.get("margin", 0.0)))
                    if best_ast_win is None or sc > best_ast_win[0]:
                        best_ast_win = (sc, src_mdl, mut_op, ast_mut.get("rationale"), cand_ast, fit_ast)

        if best_ast_win is not None:
            _, ast_winner_model, ast_op_applied, win_rat, win_ast, win_fit = best_ast_win
            new_ver = int(doc.get("ast_version", 1)) + 1
            doc["reward_ast"] = win_ast
            doc["ast_version"] = new_ver
            doc.setdefault("ast_history", []).append({
                "version": new_ver,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "proposer_model": ast_winner_model,
                "island": active_island,
                "mutation": ast_op_applied,
                "rationale": win_rat,
                **win_fit,
                "reward_ast": win_ast,
            })
            insert_into_island(
                doc,
                active_island,
                win_ast,
                version=new_ver,
                margin=float(win_fit.get("combined_margin", win_fit.get("margin", 0.10)) or 0.10),
                mutation_op=ast_op_applied,
                rationale=str(win_rat or ""),
            )
            ast_promoted = True

        # Periodic Ring Migration every 3 waves across the 3 Islands
        if wave_idx > 0 and wave_idx % 3 == 0:
            migrations = run_island_ring_migration(doc, cur_round)

        # 4. Direct LLM-governed RL Training Control (clamped only to safe physical bounds + rollback cooldown)
        decision, regime, next_ctrl, cooldown_blocked = clamp_llm_control(
            parsed.get("training_control") or {},
            current_ctrl or {},
            doc,
            cur_round=cur_round,
            last_rollback_round=last_rb_round,
        )
    else:
        decision, regime, next_ctrl, _ = compute_homeostasis_control(recent, current_ctrl or {}, doc)
        cooldown_blocked = False

    _update_policies_bounded(doc, recent)
    doc["pruned_branches"] = (doc.get("pruned_branches") or []) + pruned
    doc["updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(state_path, doc)
    _mirror_to_legacy(doc)

    win = recent[-4:]
    obs_closed = round(sum(float(m.get("closed_rate_pct", 0.0)) for m in win) / max(1, len(win)), 2) if win else None
    obs_grad = round(sum(float(m.get("grad_norm", 0.0)) for m in win) / max(1, len(win)), 2) if win else None
    active_step_final = sum(1 for n in (doc.get("step_critics") or []) if str(n.get("status", "active")) == "active")
    active_route_final = sum(1 for n in (doc.get("route_leaves") or []) if str(n.get("status", "active")) == "active")

    applied_ops = []
    if darwinian_deactivated:
        applied_ops.append("DARWINIAN_PRUNE")
    for p_id in promoted:
        applied_ops.append("ROUTE_ELEVATION")
    if ast_promoted and ast_op_applied != "NONE":
        applied_ops.append(ast_op_applied)

    arch_meta = doc.get("ast_archive") or {}
    summary = {
        "round": cur_round,
        "model": model,
        "challenger_model": challenger_model if chal_ok else None,
        "active_island": active_island,
        "island_migrations": len(migrations),
        "decision": decision,
        "regime": regime,
        "cooldown_blocked": cooldown_blocked,
        "training_control": next_ctrl,
        "reflection": str(parsed.get("reflection") or "")[:360],
        "control_rationale": str((parsed.get("training_control") or {}).get("rationale") or "")[:240],
        "obs_avg_closed_pct": obs_closed,
        "obs_avg_grad_norm": obs_grad,
        "applied_ops": applied_ops,
        "promoted": promoted,
        "darwinian_deactivated": [d["id"] for d in darwinian_deactivated],
        "reweighted": reweighted,
        "pruned_rejected": [p["id"] for p in pruned if p not in darwinian_deactivated],
        "ast_version": doc["ast_version"],
        "ast_promoted": ast_promoted,
        "ast_op": ast_op_applied,
        "ast_winner_model": ast_winner_model,
        "pareto_archive_cells": len(arch_meta.get("cells") or {}),
        "pareto_front_versions": arch_meta.get("pareto_versions") or [],
        "textgrad_blind_spots": textgrad_attr.get("blind_spot_count", 0),
        "active_step_critics": active_step_final,
        "active_route_leaves": active_route_final,
        "chemo_penalty_scale": (doc.get("reward_policy") or {}).get("chemo_penalty_scale"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if control_log_path is not None:
        with control_log_path.open("a", encoding="utf-8") as cf:
            cf.write(json.dumps(summary) + "\n")
        # Immutable Per-Wave Provenance Snapshot (DGM / EvoAgentX audit trail)
        snap_dir = control_log_path.parent / "wave_snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(snap_dir / f"wave_r{cur_round:04d}.json", {
            "summary": summary,
            "tournament_log": tournament_log,
            "migrations": migrations,
            "textgrad_attr": textgrad_attr,
            "chief_raw": parsed,
            "challenger_raw": parsed_chal,
        })
    print("[Unified CoEvolution Agent] WAVE:", json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-jsonl", type=Path, required=True)
    ap.add_argument("--suspect-jsonl", type=Path, required=True)
    ap.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    ap.add_argument("--secret-profile", type=str, default="tc")
    ap.add_argument("--model", type=str, default="minimax-m4-external")
    ap.add_argument("--challenger-model", type=str, default="qwen3.5-397b-a17b")
    ap.add_argument("--watch-round-delta", type=int, default=0)
    ap.add_argument("--sync-dir", type=Path, default=None, help="If set, respond synchronously to coevolution_sync_req.json in this RL out-dir")
    ap.add_argument("--poll-sec", type=int, default=150)
    ap.add_argument("--migrate-only", action="store_true")
    args = ap.parse_args()

    if args.migrate_only:
        doc = migrate_legacy_to_unified_state(args.state_path)
        print(f"Migrated unified state to {args.state_path}: step_critics={len(doc['step_critics'])}, route_leaves={len(doc['route_leaves'])}, ast_version={doc['ast_version']}")
        return

    if args.watch_round_delta <= 0 and args.sync_dir is None:
        run_wave(args.metrics_jsonl, args.suspect_jsonl, args.state_path, args.secret_profile, args.model)
        return

    last_round = 0
    if args.sync_dir is not None:
        ack_init = args.sync_dir / "coevolution_sync_ack.json"
        if ack_init.exists():
            try:
                last_round = int(json.loads(ack_init.read_text(encoding="utf-8")).get("round", 0))
            except Exception:
                last_round = 0
    print(f"[Unified CoEvolution Agent] Daemon started (watch_delta={args.watch_round_delta}, sync_dir={args.sync_dir}, resume_round={last_round}).", flush=True)
    while True:
        # Priority 1: Synchronous RL Epoch Handshake with Closed-Loop Homeostasis Control
        if args.sync_dir is not None:
            req_path = args.sync_dir / "coevolution_sync_req.json"
            ack_path = args.sync_dir / "coevolution_sync_ack.json"
            ctrl_log = args.sync_dir / "coevolution_control_log.jsonl"
            if req_path.exists():
                try:
                    req = json.loads(req_path.read_text(encoding="utf-8"))
                    req_rnd = int(req.get("round", -1))
                    if req_rnd > last_round:
                        cur_ctrl = req.get("training_control") or {}
                        summary = run_wave(
                            args.metrics_jsonl,
                            args.suspect_jsonl,
                            args.state_path,
                            args.secret_profile,
                            args.model,
                            challenger_model=args.challenger_model,
                            current_ctrl=cur_ctrl,
                            control_log_path=ctrl_log,
                            req_round=req_rnd,
                        )
                        last_round = req_rnd
                        atomic_write_json(ack_path, {
                            "round": req_rnd,
                            "decision": summary.get("decision", "CONTINUE"),
                            "regime": summary.get("regime", "LLM_GOVERNED"),
                            "training_control": summary.get("training_control") or cur_ctrl,
                            "ast_version": summary.get("ast_version"),
                            "ast_op": summary.get("ast_op"),
                            "active_step_critics": summary.get("active_step_critics"),
                            "darwinian_deactivated": summary.get("darwinian_deactivated"),
                            "promoted": summary.get("promoted"),
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        })
                        print(
                            f"[Unified CoEvolution Agent] SYNC ACK round={req_rnd} "
                            f"decision={summary.get('decision')} regime={summary.get('regime')} "
                            f"deactivated={summary.get('darwinian_deactivated')} promoted={summary.get('promoted')} "
                            f"ast_v={summary.get('ast_version')}({summary.get('ast_op')})",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[Unified CoEvolution Agent] Sync wave error: {exc}", flush=True)
            time.sleep(min(10, max(3, int(args.poll_sec))))
            continue

        cur_round = -1
        if args.metrics_jsonl.exists():
            lines = [ln.strip() for ln in args.metrics_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                try:
                    cur_round = int(json.loads(lines[-1]).get("round", -1))
                except Exception:
                    cur_round = -1
        if cur_round >= last_round + args.watch_round_delta and cur_round > 0:
            try:
                run_wave(args.metrics_jsonl, args.suspect_jsonl, args.state_path, args.secret_profile, args.model)
                last_round = cur_round
            except Exception as exc:
                print(f"[Unified CoEvolution Agent] Wave error: {exc}", flush=True)
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
