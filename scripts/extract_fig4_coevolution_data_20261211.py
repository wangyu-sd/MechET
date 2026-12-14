#!/usr/bin/env python3
"""Extract 100% Real Data for Figure 4 (Darwinian Reward-AST Co-Evolution & Anti-Hacking RL)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
CFG = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs")
AGENT = ROOT / "outputs/agent"
DIAG = ROOT / "outputs/diagnostics"
OUT_JSON = DIAG / "nmi_fig4_coevolution_audit_20261211.json"


def main():
    ast = json.loads((CFG / "autoreward_tree_v4.json").read_text(encoding="utf-8"))
    mem = [json.loads(l) for l in (CFG / "autoreward_tree_v4_memory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = [json.loads(l) for l in (CFG / "automech_reward_evolution_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rules_obj = json.loads((CFG / "chemoselectivity_rules_v1.json").read_text(encoding="utf-8"))
    rules = rules_obj.get("rules", []) if isinstance(rules_obj, dict) else rules_obj

    nodes = ast.get("nodes", [])
    pruned = ast.get("pruned_branches", [])
    clade_counts = Counter(str(n.get("clade", "other")) for n in nodes)
    status_counts = Counter(str(n.get("status", "unknown")) for n in nodes)
    gen_counts = Counter(int(n.get("generation", 0)) for n in nodes)

    # Extract 4-layer gate funnel from 33 AutoMech events
    tot_suspects = sum(int(e.get("suspects_analyzed", 0)) for e in ev)
    tot_promoted = sum(len(e.get("promoted", [])) for e in ev)
    tot_rejected = sum(int(e.get("rejected_count", 0)) for e in ev)
    promoted_rules_detail = []
    for e in ev:
        for pr in e.get("promoted", []):
            promoted_rules_detail.append({
                "id": pr.get("id") or pr.get("name"),
                "category": pr.get("category") or pr.get("family") or "chemoselectivity",
                "recall": float(pr.get("suspect_recall", pr.get("recall", 0.0)) or 0.0),
                "hits": int(pr.get("suspect_hits", pr.get("hits", 0)) or 0),
                "gold_fp_rate": float(pr.get("gold_fp_rate", pr.get("fp_rate", 0.0)) or 0.0),
                "penalty": float(pr.get("penalty", 0.0) or 0.0),
                "description": str(pr.get("description", ""))[:120],
            })

    # Extract 5-stage RL metrics (2d -> 2e -> 2f -> 2g -> 2h)
    stages_spec = [
        ("Stage-2d\n(KL-Anchor)", "qwen3_8b_stage2d_v2_sft5_8h20_20261202_02"),
        ("Stage-2e\n(E-Critic v2)", "qwen3_8b_stage2e_ecritic_v2_8h20_20261204_01"),
        ("Stage-2f\n(Frontier Curric.)", "qwen3_8b_stage2f_frontier_ecritic_v3_8h20_20261206_01"),
        ("Stage-2g\n(AutoReward v4)", "qwen3_8b_stage2g_autoreward_v4_4h20_20261207_01"),
        ("Stage-2h\n(Sync Co-Evol.)", "qwen3_8b_stage2h_sync_coevolution_v5_4h20_20261209_01"),
    ]
    stage_curves = []
    for lbl, folder in stages_spec:
        mf = AGENT / folder / "metrics.jsonl"
        rows = [json.loads(l) for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()] if mf.exists() else []
        stage_curves.append({
            "label": lbl,
            "folder": folder,
            "n_rounds": len(rows),
            "rounds": [int(r.get("round", i + 1)) for i, r in enumerate(rows)],
            "mean_reward": [float(r.get("mean_reward", 0.0) or 0.0) for r in rows],
            "closed_rate_pct": [float(r.get("closed_rate_pct", 0.0) or 0.0) for r in rows],
            "mean_jepa_gate": [float(r.get("mean_jepa_gate_closed", 0.0) or 0.0) for r in rows],
            "mean_macro_gate": [float(r.get("mean_macro_gate_closed", 0.0) or 0.0) for r in rows],
            "mean_chemo_pen": [float(r.get("mean_chemo_pen_closed", 0.0) or 0.0) for r in rows],
            "mean_stereo": [float(r.get("mean_stereo_closed", 0.0) or 0.0) for r in rows],
            "grad_norm": [float(r.get("grad_norm", 0.0) or 0.0) for r in rows],
        })

    # Real URSA-drugs-100 & URSA-expert-100 checkpoint progression (for Anti-Goodhart phase space)
    ckpt_audits = [
        ("v5 (w/o E-Critic)",
         DIAG / "qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_drugs100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json",
         DIAG / "qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_expert100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
        ("v5.1 (E-Critic v1)",
         DIAG / "qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_drugs100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json",
         DIAG / "qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_expert100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
        ("Stage-2e (E-Critic v2)",
         DIAG / "qwen3_8b_v52_stage2e_ecritic_v2_20261206/ursa_drugs100_v52_stage2e_r64/chemcensor_db_u3_audit.json",
         DIAG / "qwen3_8b_v52_stage2e_ecritic_v2_20261206/ursa_expert100_v52_stage2e_r64/chemcensor_db_u3_audit.json"),
        ("v5.3 (Calib. Co-Evol.)",
         DIAG / "qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated/chemcensor_db_u3_audit.json",
         DIAG / "qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated/chemcensor_db_u3_audit.json"),
    ]
    phase_pts = []
    for name, pd, pe in ckpt_audits:
        rec = {"name": name}
        for key, p in (("drugs", pd), ("expert", pe)):
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                b32 = d["scaling"].get("B=32") or d["scaling"].get("B=16") or d["scaling"]["B=1"]
                s0 = float(b32["solv_0_pct"])
                s2 = float(d.get("solv2_verified_drugs_count", b32["solv_2"]))
                ret = 100.0 * s2 / max(1.0, s0)
                rec[key] = {"solv0": s0, "solv2": s2, "retention": round(ret, 2)}
        phase_pts.append(rec)

    out = {
        "ast_version": ast.get("ast_version"),
        "n_nodes": len(nodes),
        "n_pruned": len(pruned),
        "clade_counts": dict(clade_counts),
        "status_counts": dict(status_counts),
        "gen_counts": {str(k): v for k, v in sorted(gen_counts.items())},
        "nodes_compact": [
            {
                "id": n.get("id"),
                "parent_id": n.get("parent_id"),
                "generation": int(n.get("generation", 0)),
                "clade": str(n.get("clade", "other")),
                "scope": str(n.get("scope", "route")),
                "status": str(n.get("status", "active")),
                "weight": float(n.get("weight", 1.0) or 1.0),
                "axiom": str(n.get("axiom", ""))[:100],
            }
            for n in nodes
        ],
        "memory_gens": mem,
        "gate_funnel": {
            "n_events": len(ev),
            "suspects_analyzed": tot_suspects,
            "candidates_proposed": tot_promoted + tot_rejected,
            "promoted": tot_promoted,
            "rejected": tot_rejected,
            "rejection_rate_pct": round(100.0 * tot_rejected / max(1, tot_promoted + tot_rejected), 1),
            "n_active_smarts_rules": len(rules),
        },
        "promoted_rules_detail": promoted_rules_detail,
        "stage_curves": stage_curves,
        "phase_pts": phase_pts,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED FIG 4 AUDIT DATA: {OUT_JSON}")
    print("  Clades:", dict(clade_counts))
    print("  Status:", dict(status_counts))
    print("  Gate funnel:", out["gate_funnel"])
    print("  Phase pts:", json.dumps(phase_pts))
    print("  Promoted rules sample:", promoted_rules_detail[:3])


if __name__ == "__main__":
    main()
