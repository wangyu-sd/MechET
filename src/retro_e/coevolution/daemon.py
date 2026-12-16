"""Upgraded Retro-E-Plan Stage-2 Co-Evolution Agent Daemon (`python -m retro_e.coevolution.daemon`).

Cleanly decoupled from frozen `mechet` repo-level `configs/*.json` (ZERO legacy mirroring,
ZERO cross-run mutation). Owns a single run-local unified state file:
  `<sync_dir>/retro_e_coevolution_state.json`

Executes a single causally coupled closed loop per wave:
  1. Observe & Validate: loads `metrics.jsonl` + `unsolved_targets_wave.json` (validating
     `round == req_round` so stale files are never reused) + matches `run_id` nonce.
  2. Homeostasis Safety Floor: ALWAYS computes deterministic homeostasis control
     (`compute_homeostasis_control`), optionally refined by a bounded non-blocking
     LLM Chief Governor (`timeout <= 70s`, wave hard deadline `< sync_timeout`).
  3. Decision-Coupled Frontier Control: runs `Stage2CoEvolutionController.plan_wave`
     with `homeostasis_decision` + persistent `FrontierControllerState` (pauses annealing
     & damps curriculum on `ROLLBACK_AND_RELAX`; EMA + slew-rate + min_parsed guard on
     `CONTINUE`; monotonic `electron_mode`).
  4. Atomic Commit & ACK: atomically persists `retro_e_coevolution_state.json`, appends
     one unified wave record to `coevolution_wave_log.jsonl`, and atomically writes
     `coevolution_sync_ack.json` (with `run_id` + `round`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .engine import FrontierControllerState, HybridAnnealingSchedule, Stage2CoEvolutionController
from .frontier_deficit import FrontierDeficitAnalyzer


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _load_recent_metrics(metrics_jsonl: Path, limit: int = 8) -> List[Dict[str, Any]]:
    if not metrics_jsonl.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for ln in metrics_jsonl.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]:
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def _load_unsolved_smiles_for_round(unsolved_path: Path, expected_round: int) -> List[str]:
    if not unsolved_path.is_file():
        return []
    for _ in range(3):
        try:
            data = json.loads(unsolved_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                file_round = int(data.get("round", -1))
                if expected_round > 0 and file_round != expected_round:
                    return []
                items = data.get("unsolved_smiles") or data.get("targets") or []
                return [str(x) for x in items if x]
            if isinstance(data, list):
                return [str(x) for x in data if x]
        except json.JSONDecodeError:
            time.sleep(0.2)
        except Exception:
            return []
    return []


def _load_or_init_run_state(state_path: Path) -> Dict[str, Any]:
    if state_path.is_file():
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "schema_version": "retro_e_coevolution_v2",
        "run_id": "",
        "last_round": 0,
        "frontier_state": FrontierControllerState().to_dict(),
        "episodic_memory": [],
    }


def _summarize_domain_health(recent_metrics: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Aggregate recent 4-domain solve rates and rewards from Stage-2i metrics.jsonl."""
    agg: Dict[str, List[float]] = {}
    for rec in recent_metrics:
        dm = rec.get("domain_metrics") or {}
        for dk, vals in dm.items():
            cur = agg.setdefault(dk, [0.0, 0.0, 0.0])
            n_k = float(vals.get("n", 0))
            cur[0] += n_k
            cur[1] += float(vals.get("solved", 0))
            cur[2] += float(vals.get("mean_reward", 0.0)) * n_k
    out: Dict[str, Dict[str, float]] = {}
    for dk, (n_tot, s_tot, r_sum) in sorted(agg.items()):
        if n_tot > 0:
            out[dk] = {
                "n": int(n_tot),
                "solved": int(s_tot),
                "solve_rate_pct": round(100.0 * s_tot / n_tot, 2),
                "mean_reward": round(r_sum / n_tot, 4),
            }
    return out


def _compute_safe_homeostasis(
    recent_metrics: List[Dict[str, Any]],
    current_ctrl: Dict[str, Any],
) -> tuple[str, str, Dict[str, Any]]:
    """Non-destructive homeostasis fallback: NEVER blindly rollback or crush LR on API timeout.

    Only triggers ROLLBACK_AND_RELAX on genuine numerical instability (grad_norm > 8.0);
    otherwise holds steady with a safe LR floor (>= 8.0e-7) so multi-domain learning continues.
    """
    ctrl = dict(current_ctrl)
    if recent_metrics:
        last = recent_metrics[-1]
        gnorm = float(last.get("grad_norm", 0.0))
        if gnorm > 8.0:
            ctrl["lr"] = max(8.0e-7, float(ctrl.get("lr", 1.5e-6)) * 0.75)
            ctrl["kl_beta"] = min(0.06, float(ctrl.get("kl_beta", 0.03)) + 0.01)
            return "ROLLBACK_AND_RELAX", "SELF_GUARD_HIGH_GRAD", ctrl
    ctrl["lr"] = max(8.0e-7, float(ctrl.get("lr", 1.5e-6)))
    return "CONTINUE", "RETRO_E_SAFE_HOLD", ctrl


def _mirror_ast_to_run_dir(doc: Dict[str, Any], sync_dir: Path) -> None:
    """Mirror evolved AST state into run-local files inside `sync_dir` (ZERO repo mutation!)."""
    step_nodes = list(doc.get("step_critics") or [])
    route_leaves = list(doc.get("route_leaves") or [])
    reward_policy = dict(doc.get("reward_policy") or {})
    ast_ver = int(doc.get("ast_version", 1))
    verify_step_nodes = [n for n in step_nodes if "def verify_step(" in str(n.get("code") or "")]
    score_step_nodes = [n for n in step_nodes if "def verify_step(" not in str(n.get("code") or "")]
    atomic_write_json(
        sync_dir / "ecritic_theory_graph_v1.json",
        {"version": "ecritic_theory_graph_v1", "ast_version": ast_ver, "nodes": verify_step_nodes},
    )
    atomic_write_json(
        sync_dir / "autoreward_tree_v4.json",
        {
            "version": "autoreward_tree_v4",
            "ast_version": ast_ver,
            "nodes": score_step_nodes + route_leaves,
            "reward_ast": doc.get("reward_ast"),
            "composer": doc.get("composer") or {},
        },
    )
    if reward_policy:
        atomic_write_json(sync_dir / "reward_policy_v1.json", reward_policy)


_AST_WAVE_LOCK = __import__("threading").Lock()


def _run_isolated_ast_wave(
    *,
    ast_state_path: Path,
    metrics_jsonl: Path,
    suspect_jsonl: Path,
    ctrl_log_path: Path,
    req_round: int,
    current_ctrl: Dict[str, Any],
    secret_profile: str,
    model: str,
    challenger_model: str,
    timeout_sec: float = 120.0,
) -> Optional[Dict[str, Any]]:
    """Run Dual-Model Red-Queen AST evolution strictly on run-local `ast_state_path`.

    Seeds `ast_state_path` read-only from the evolved `configs/coevolution_state.json`
    (ast_v=15) if absent, mirrors evolved state strictly into `<sync_dir>/*.json`
    (NEVER touching frozen repo-level `configs/*.json`), guards global patch with a
    lock, and bounds execution to `timeout_sec` so GPUs never stall.
    """
    import concurrent.futures
    import shutil
    from mechet.coevolution import agent as mechet_agent
    from mechet.coevolution.reward_ast import DEFAULT_STATE_PATH

    sync_dir = ast_state_path.parent
    if not ast_state_path.is_file() and DEFAULT_STATE_PATH.is_file():
        sync_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DEFAULT_STATE_PATH, ast_state_path)

    def _exec() -> Optional[Dict[str, Any]]:
        if not _AST_WAVE_LOCK.acquire(blocking=False):
            print("[Retro-E AST Wave] Previous AST thread still active; skipping overlap to prevent race.", flush=True)
            return None
        orig_mirror = mechet_agent._mirror_to_legacy
        try:
            mechet_agent._mirror_to_legacy = lambda d: _mirror_ast_to_run_dir(d, sync_dir)
            return mechet_agent.run_wave(
                metrics_jsonl=metrics_jsonl,
                suspect_jsonl=suspect_jsonl,
                state_path=ast_state_path,
                secret_profile=secret_profile,
                model=model,
                challenger_model=challenger_model,
                current_ctrl=current_ctrl,
                control_log_path=ctrl_log_path,
                req_round=req_round,
            )
        finally:
            mechet_agent._mirror_to_legacy = orig_mirror
            _AST_WAVE_LOCK.release()

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(_exec)
    try:
        return fut.result(timeout=timeout_sec)
    except Exception as exc:
        print(f"[Retro-E AST Wave] Bounded timeout/error ({timeout_sec:.0f}s): {exc!r}; falling back to deterministic homeostasis.", flush=True)
        return None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def run_unified_stage2_wave(
    *,
    sync_dir: Path,
    metrics_jsonl: Path,
    suspect_jsonl: Path,
    req_round: int,
    current_ctrl: Dict[str, Any],
    controller: Stage2CoEvolutionController,
    run_id: str = "",
    state_path: Optional[Path] = None,
    wave_period: int = 4,
    enable_ast_evolution: bool = False,
    secret_profile: str = "tc",
    model: str = "deepseek-v4-pro-official",
    challenger_model: str = "qwen3.5-397b-a17b",
    ast_timeout_sec: float = 150.0,
) -> Dict[str, Any]:
    """Execute one causally coupled, run-local Stage-2 Co-Evolution wave (AST + Frontier)."""
    sync_dir.mkdir(parents=True, exist_ok=True)
    run_state_path = state_path or (sync_dir / "retro_e_coevolution_state.json")
    ast_state_path = sync_dir / "retro_e_ast_state.json"
    ctrl_log_path = sync_dir / "coevolution_control_log.jsonl"
    unsolved_path = sync_dir / "unsolved_targets_wave.json"
    wave_log_path = sync_dir / "coevolution_wave_log.jsonl"

    run_state = _load_or_init_run_state(run_state_path)
    if run_id and run_state.get("run_id") and run_state.get("run_id") != run_id:
        run_state = _load_or_init_run_state(Path("__nonexistent__"))
    run_state["run_id"] = run_id or run_state.get("run_id", "")

    recent_metrics = _load_recent_metrics(metrics_jsonl, limit=8)
    last_grad_norm = float(recent_metrics[-1].get("grad_norm", 0.0)) if recent_metrics else 0.0
    domain_health = _summarize_domain_health(recent_metrics)

    # 1. Dual-Model Red-Queen AST Evolution (strictly isolated to run-local ast_state_path)
    # Pass multi-domain health summary into current_ctrl so DeepSeek-V4-Pro sees 1e-/AHO solve rates!
    enriched_ctrl = dict(current_ctrl)
    if domain_health:
        enriched_ctrl["multi_domain_health"] = domain_health
    ast_summary: Optional[Dict[str, Any]] = None
    if enable_ast_evolution:
        ast_summary = _run_isolated_ast_wave(
            ast_state_path=ast_state_path,
            metrics_jsonl=metrics_jsonl,
            suspect_jsonl=suspect_jsonl,
            ctrl_log_path=ctrl_log_path,
            req_round=req_round,
            current_ctrl=enriched_ctrl,
            secret_profile=secret_profile,
            model=model,
            challenger_model=challenger_model,
            timeout_sec=ast_timeout_sec,
        )

    if ast_summary is not None:
        decision = str(ast_summary.get("decision", "CONTINUE"))
        regime = str(ast_summary.get("regime", "AST_LLM_GOVERNED"))
        next_ctrl = dict(ast_summary.get("training_control") or current_ctrl)
    else:
        decision, regime, next_ctrl = _compute_safe_homeostasis(recent_metrics, current_ctrl)
    next_ctrl.pop("multi_domain_health", None)

    # Multi-Domain Anti-Thrashing & Anti-LR-Starvation Guard:
    # (a) Enforce rollback cooldown (>= 2 waves) unless grad_norm > 8.0
    # (b) Never crush LR below 8.0e-7 while frontier 1e-/AHO domains are still learning
    prev_mem = list(run_state.get("episodic_memory") or [])
    recent_rollbacks = sum(1 for m in prev_mem[-2:] if m.get("decision") == "ROLLBACK_AND_RELAX")
    ep_1e = domain_health.get("elementary_1e_2e") or {}
    ep_asym = domain_health.get("asymmetric_catalysis") or {}
    frontier_still_learning = (
        float(ep_1e.get("solve_rate_pct", 100.0)) < 25.0
        or float(ep_asym.get("solve_rate_pct", 100.0)) < 25.0
    )
    if decision == "ROLLBACK_AND_RELAX" and last_grad_norm <= 8.0 and recent_rollbacks >= 1:
        decision = "CONTINUE"
        regime = f"{regime}|COOLDOWN_GUARD"
    if frontier_still_learning and last_grad_norm < 5.0:
        next_ctrl["lr"] = max(8.0e-7, float(next_ctrl.get("lr", 1.5e-6)))
        next_ctrl["kl_beta"] = min(0.045, float(next_ctrl.get("kl_beta", 0.03)))

    # 2. Decision-Coupled Frontier Deficit Diagnosis + Damped Reweighting + Annealing
    wave_index = max(0, (int(req_round) // max(1, int(wave_period))) - 1)
    unsolved_smiles = _load_unsolved_smiles_for_round(unsolved_path, expected_round=req_round)
    frontier_state = FrontierControllerState.from_dict(run_state.get("frontier_state"))

    directive = controller.plan_wave(
        wave_index=wave_index,
        unsolved_smiles=unsolved_smiles,
        homeostasis_decision=decision,
        prev_state=frontier_state,
        grad_norm=last_grad_norm,
    )

    deficit_summary = {
        "total_unsolved": directive.deficit_report.total_unsolved,
        "parsed_count": directive.deficit_report.parsed_count,
        "category_counts": {k.value: v for k, v in directive.deficit_report.category_counts.items()},
        "category_fractions": {
            k.value: round(v, 4) for k, v in directive.deficit_report.category_fractions.items()
        },
        "delta_deficit": directive.delta_deficit,
        "dominant_category": (
            directive.deficit_report.dominant_category().value
            if directive.deficit_report.dominant_category() is not None
            else None
        ),
        "active_directives": [
            {
                "category": d.category.value,
                "deficit_fraction": d.deficit_fraction,
                "target_domain": d.target_domain,
                "sampling_boost": d.sampling_boost,
                "recommended_electron_mode": d.recommended_electron_mode.value,
            }
            for d in directive.acquisition_directives
        ],
    }

    ack_payload: Dict[str, Any] = {
        "run_id": run_state["run_id"],
        "round": int(req_round),
        "wave_index": wave_index,
        "effective_anneal_wave": directive.effective_anneal_wave,
        "decision": decision,
        "regime": regime,
        "training_control": next_ctrl,
        "ast_version": (ast_summary or {}).get("ast_version"),
        "ast_op": (ast_summary or {}).get("ast_op", "NONE"),
        "active_step_critics": (ast_summary or {}).get("active_step_critics"),
        "darwinian_deactivated": (ast_summary or {}).get("darwinian_deactivated") or [],
        "promoted": (ast_summary or {}).get("promoted") or [],
        "electron_mode": directive.electron_mode.value,
        "anchor_weight": directive.anchor_weight,
        "domain_weights": directive.domain_weights,
        "domain_health": domain_health,
        "frontier_deficit": deficit_summary,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    # 3. Persist unified run-local state + unified wave log (ZERO repo-level mutation)
    run_state["last_round"] = int(req_round)
    run_state["frontier_state"] = frontier_state.to_dict()
    mem = list(run_state.get("episodic_memory") or [])
    mem.append(
        {
            "round": int(req_round),
            "decision": decision,
            "regime": regime,
            "grad_norm": last_grad_norm,
            "electron_mode": directive.electron_mode.value,
            "anchor_weight": directive.anchor_weight,
            "domain_weights": directive.domain_weights,
            "dominant_deficit": deficit_summary["dominant_category"],
        }
    )
    run_state["episodic_memory"] = mem[-16:]
    atomic_write_json(run_state_path, run_state)

    with wave_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(ack_payload, ensure_ascii=False) + "\n")

    return ack_payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics-jsonl", type=Path, required=True)
    ap.add_argument("--suspect-jsonl", type=Path, required=True)
    ap.add_argument("--sync-dir", type=Path, required=True)
    ap.add_argument("--state-path", type=Path, default=None)
    ap.add_argument("--poll-sec", type=int, default=6)
    ap.add_argument("--wave-period", type=int, default=4)
    ap.add_argument("--anchor-start", type=float, default=0.15)
    ap.add_argument("--anchor-end", type=float, default=0.0)
    ap.add_argument("--anneal-waves", type=int, default=16)
    ap.add_argument("--trigger-fraction", type=float, default=0.12)
    ap.add_argument("--min-parsed", type=int, default=8)
    ap.add_argument("--enable-ast-evolution", action="store_true", help="Enable isolated Dual-Model Red-Queen AST + Darwinian critic evolution on <sync_dir>/retro_e_ast_state.json")
    ap.add_argument("--secret-profile", type=str, default="tc")
    ap.add_argument("--model", type=str, default="deepseek-v4-pro-official")
    ap.add_argument("--challenger-model", type=str, default="qwen3.5-397b-a17b")
    ap.add_argument("--ast-timeout-sec", type=float, default=150.0)
    args = ap.parse_args()

    controller = Stage2CoEvolutionController(
        base_domain_weights={
            "multistep_tree": 0.50,
            "elementary_1e_2e": 0.25,
            "asymmetric_catalysis": 0.15,
            "biocatalysis_and_hard": 0.10,
        },
        annealing=HybridAnnealingSchedule(
            anchor_start=args.anchor_start,
            anchor_end=args.anchor_end,
            start_wave=0,
            anneal_waves=args.anneal_waves,
        ),
        deficit_analyzer=FrontierDeficitAnalyzer(trigger_fraction=args.trigger_fraction),
        min_parsed_for_boost=args.min_parsed,
    )

    ack_path = args.sync_dir / "coevolution_sync_ack.json"
    req_path = args.sync_dir / "coevolution_sync_req.json"
    last_round = 0
    last_run_id = ""
    if ack_path.exists():
        try:
            prev = json.loads(ack_path.read_text(encoding="utf-8"))
            last_round = int(prev.get("round", 0))
            last_run_id = str(prev.get("run_id", ""))
        except Exception:
            pass

    print(
        f"[Retro-E Stage-2 CoEvolution Daemon v2] Started sync_dir={args.sync_dir} "
        f"resume_round={last_round} anchor={args.anchor_start}->{args.anchor_end}/{args.anneal_waves}w",
        flush=True,
    )

    while True:
        if req_path.exists():
            try:
                req = json.loads(req_path.read_text(encoding="utf-8"))
                req_rnd = int(req.get("round", -1))
                req_run_id = str(req.get("run_id", ""))
                is_new_run = bool(req_run_id and req_run_id != last_run_id)
                if is_new_run or req_rnd > last_round:
                    cur_ctrl = req.get("training_control") or {}
                    ack = run_unified_stage2_wave(
                        sync_dir=args.sync_dir,
                        metrics_jsonl=args.metrics_jsonl,
                        suspect_jsonl=args.suspect_jsonl,
                        req_round=req_rnd,
                        current_ctrl=cur_ctrl,
                        controller=controller,
                        run_id=req_run_id,
                        state_path=args.state_path,
                        wave_period=args.wave_period,
                        enable_ast_evolution=bool(args.enable_ast_evolution),
                        secret_profile=args.secret_profile,
                        model=args.model,
                        challenger_model=args.challenger_model,
                        ast_timeout_sec=float(args.ast_timeout_sec),
                    )
                    atomic_write_json(ack_path, ack)
                    last_round = req_rnd
                    last_run_id = req_run_id
                    print(
                        f"[Retro-E Stage-2 CoEvolution Daemon v2] ACK round={req_rnd} run={req_run_id[:8]} "
                        f"decision={ack['decision']} mode={ack['electron_mode']} "
                        f"anchor={ack['anchor_weight']} eff_w={ack['effective_anneal_wave']} "
                        f"weights={ack['domain_weights']} dom={ack['frontier_deficit'].get('dominant_category')}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[Retro-E Stage-2 CoEvolution Daemon v2] Wave error: {exc!r}", flush=True)
        time.sleep(max(3, int(args.poll_sec)))


if __name__ == "__main__":
    main()
