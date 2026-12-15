"""Upgraded Retro-E-Plan Stage-2 Co-Evolution Agent Daemon (`python -m retro_e.coevolution.daemon`).

Systematically upgrades the closed-loop Co-Evolution Agent for unified Stage-2i:
  1. Preserves & delegates core Dual-Model Red-Queen AST evolution + 3-Island MAP-Elites
     + Darwinian critic pruning + rollback homeostasis (`mechet.coevolution.agent.run_wave`).
  2. Adds Unsolved Frontier Deficit Diagnosis (`FrontierDeficitAnalyzer`) over the wave's
     exact unsolved target SMILES (`unsolved_targets_wave.json`) to detect bridged cages,
     macrocycles (>=12), poly-chiral/glycosides, open-shell 1e- radicals, and organometallics.
  3. Autonomously reweights the 5-domain Stage-2 curriculum (`domain_weights`), switches
     `electron_mode` (`polar_2e` -> `unified_1e_2e`), and smoothly anneals the 2e- mechanistic
     anchor weight (`anchor_weight`: 0.15 -> 0.0) via `Stage2CoEvolutionController`.
  4. Broadcasts the unified wave directive via `coevolution_sync_ack.json` and logs full
     scientific deficit telemetry to `coevolution_frontier_log.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from .engine import HybridAnnealingSchedule, Stage2CoEvolutionController
from .frontier_deficit import FrontierDeficitAnalyzer


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_unsolved_smiles(unsolved_path: Path) -> List[str]:
    if not unsolved_path.is_file():
        return []
    try:
        data = json.loads(unsolved_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(x) for x in data if x]
        if isinstance(data, dict):
            items = data.get("unsolved_smiles") or data.get("targets") or []
            return [str(x) for x in items if x]
    except Exception:
        return []
    return []


def run_unified_stage2_wave(
    *,
    sync_dir: Path,
    metrics_jsonl: Path,
    suspect_jsonl: Path,
    req_round: int,
    current_ctrl: Dict[str, Any],
    controller: Stage2CoEvolutionController,
    secret_profile: str = "tc",
    model: str = "minimax-m4-external",
    challenger_model: str = "qwen3.5-397b-a17b",
    wave_period: int = 4,
    enable_legacy_ast_wave: bool = True,
) -> Dict[str, Any]:
    """Execute one unified Stage-2 Co-Evolution wave and return the enriched ACK payload."""
    ctrl_log = sync_dir / "coevolution_control_log.jsonl"
    unsolved_path = sync_dir / "unsolved_targets_wave.json"
    frontier_log = sync_dir / "coevolution_frontier_log.jsonl"

    # 1. Core Homeostasis + Dual-Model Red-Queen AST Evolution
    base_summary: Dict[str, Any] = {
        "decision": "CONTINUE",
        "regime": "RETRO_E_UNIFIED_STAGE2",
        "training_control": dict(current_ctrl),
        "ast_version": None,
        "ast_op": "NONE",
        "active_step_critics": None,
        "darwinian_deactivated": [],
        "promoted": [],
    }
    if enable_legacy_ast_wave:
        try:
            from mechet.coevolution.agent import run_wave as run_ast_wave
            from mechet.coevolution.reward_ast import DEFAULT_STATE_PATH

            base_summary = run_ast_wave(
                metrics_jsonl=metrics_jsonl,
                suspect_jsonl=suspect_jsonl,
                state_path=DEFAULT_STATE_PATH,
                secret_profile=secret_profile,
                model=model,
                challenger_model=challenger_model,
                current_ctrl=current_ctrl,
                control_log_path=ctrl_log,
                req_round=req_round,
            )
        except Exception as exc:
            base_summary["regime"] = f"RETRO_E_AST_FALLBACK:{type(exc).__name__}"

    # 2. Frontier Deficit Diagnosis + Multi-Domain Curriculum Reweighting + Hybrid Annealing
    wave_index = max(0, int(req_round) // max(1, int(wave_period)))
    unsolved_smiles = _load_unsolved_smiles(unsolved_path)
    directive = controller.plan_wave(wave_index=wave_index, unsolved_smiles=unsolved_smiles)

    deficit_summary = {
        "total_unsolved": directive.deficit_report.total_unsolved,
        "parsed_count": directive.deficit_report.parsed_count,
        "category_counts": {k.value: v for k, v in directive.deficit_report.category_counts.items()},
        "category_fractions": {
            k.value: round(v, 4) for k, v in directive.deficit_report.category_fractions.items()
        },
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
                "suggested_corpora": list(d.suggested_corpora),
            }
            for d in directive.acquisition_directives
        ],
    }

    ack_payload: Dict[str, Any] = {
        "round": int(req_round),
        "wave_index": wave_index,
        "decision": base_summary.get("decision", "CONTINUE"),
        "regime": base_summary.get("regime", "RETRO_E_UNIFIED_STAGE2"),
        "training_control": base_summary.get("training_control") or dict(current_ctrl),
        "ast_version": base_summary.get("ast_version"),
        "ast_op": base_summary.get("ast_op"),
        "active_step_critics": base_summary.get("active_step_critics"),
        "darwinian_deactivated": base_summary.get("darwinian_deactivated") or [],
        "promoted": base_summary.get("promoted") or [],
        # Retro-E Unified Stage-2 Frontier Extensions
        "electron_mode": directive.electron_mode.value,
        "anchor_weight": directive.anchor_weight,
        "domain_weights": directive.domain_weights,
        "frontier_deficit": deficit_summary,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    with frontier_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(ack_payload, ensure_ascii=False) + "\n")

    return ack_payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics-jsonl", type=Path, required=True)
    ap.add_argument("--suspect-jsonl", type=Path, required=True)
    ap.add_argument("--sync-dir", type=Path, required=True)
    ap.add_argument("--secret-profile", type=str, default="tc")
    ap.add_argument("--model", type=str, default="minimax-m4-external")
    ap.add_argument("--challenger-model", type=str, default="qwen3.5-397b-a17b")
    ap.add_argument("--poll-sec", type=int, default=8)
    ap.add_argument("--wave-period", type=int, default=4)
    ap.add_argument("--anchor-start", type=float, default=0.15)
    ap.add_argument("--anchor-end", type=float, default=0.0)
    ap.add_argument("--anneal-waves", type=int, default=16)
    ap.add_argument("--trigger-fraction", type=float, default=0.12)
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
    )

    last_round = 0
    ack_path = args.sync_dir / "coevolution_sync_ack.json"
    req_path = args.sync_dir / "coevolution_sync_req.json"
    if ack_path.exists():
        try:
            last_round = int(json.loads(ack_path.read_text(encoding="utf-8")).get("round", 0))
        except Exception:
            last_round = 0

    print(
        f"[Retro-E Stage-2 CoEvolution Daemon] Started sync_dir={args.sync_dir} "
        f"resume_round={last_round} anchor={args.anchor_start}->{args.anchor_end}/{args.anneal_waves}w",
        flush=True,
    )

    while True:
        if req_path.exists():
            try:
                req = json.loads(req_path.read_text(encoding="utf-8"))
                req_rnd = int(req.get("round", -1))
                if req_rnd > last_round:
                    cur_ctrl = req.get("training_control") or {}
                    ack = run_unified_stage2_wave(
                        sync_dir=args.sync_dir,
                        metrics_jsonl=args.metrics_jsonl,
                        suspect_jsonl=args.suspect_jsonl,
                        req_round=req_rnd,
                        current_ctrl=cur_ctrl,
                        controller=controller,
                        secret_profile=args.secret_profile,
                        model=args.model,
                        challenger_model=args.challenger_model,
                        wave_period=args.wave_period,
                    )
                    _atomic_write_json(ack_path, ack)
                    last_round = req_rnd
                    print(
                        f"[Retro-E Stage-2 CoEvolution Daemon] ACK round={req_rnd} "
                        f"decision={ack['decision']} mode={ack['electron_mode']} "
                        f"anchor={ack['anchor_weight']} weights={ack['domain_weights']} "
                        f"dom_deficit={ack['frontier_deficit'].get('dominant_category')}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[Retro-E Stage-2 CoEvolution Daemon] Wave error: {exc}", flush=True)
        time.sleep(max(3, int(args.poll_sec)))


if __name__ == "__main__":
    main()
