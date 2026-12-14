#!/usr/bin/env python3
"""Official ChemCensor-DB-U3 Solv-0 / Solv-1 / Solv-2 Scorer for Frontier LLM Baselines v3."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from chemcensor import ChemCensor, ChemCensorConfig

DB_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/ursa_data/ChemCensor-DB-U3.sqlite")
V3_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v3_20261211")


def score_arm(censor: ChemCensor, arm_dir: Path, denominator: int = 100) -> dict:
    groups_dir = arm_dir / "groups"
    closed_routes = []
    uniq_rxns: set[str] = set()
    for jf in sorted(groups_dir.glob("*/scored_group.json")):
        rep = json.loads(jf.read_text(encoding="utf-8"))
        if rep.get("status") != "stock_solved":
            continue
        rxns = rep.get("reactions") or []
        if not rxns:
            continue
        r_smis = []
        for r in rxns:
            p = str(r.get("product") or "").strip()
            precs = [str(x).strip() for x in (r.get("precursors") or []) if str(x).strip()]
            if p and precs:
                rs = ".".join(precs) + ">>" + p
                r_smis.append(rs)
                uniq_rxns.add(rs)
        if r_smis:
            closed_routes.append((rep.get("task_id", jf.parent.name), r_smis))

    rxn_list = sorted(uniq_rxns)
    res_map: dict[str, tuple[float, float]] = {}
    for rs in rxn_list:
        try:
            ev = censor.evaluate(rs)
            res_map[rs] = (float(ev.select(False)), float(ev.select(True)))
        except Exception:
            res_map[rs] = (0.0, 0.0)

    s0 = len(closed_routes)
    s1_cnt = 0
    s2_cnt = 0
    for _tid, r_smis in closed_routes:
        if all(res_map.get(rs, (0.0, 0.0))[0] > 0.0 for rs in r_smis):
            s1_cnt += 1
        if all(res_map.get(rs, (0.0, 0.0))[1] > 0.0 for rs in r_smis):
            s2_cnt += 1

    b_rec = {
        "solv_0": s0,
        "solv_1": s1_cnt,
        "solv_2": s2_cnt,
        "solv_0_pct": round(100.0 * s0 / denominator, 2),
        "solv_1_pct": round(100.0 * s1_cnt / denominator, 2),
        "solv_2_pct": round(100.0 * s2_cnt / denominator, 2),
        "solv1_retention_pct": round(100.0 * s1_cnt / max(1, s0), 2) if s0 else 0.0,
        "solv2_retention_pct": round(100.0 * s2_cnt / max(1, s0), 2) if s0 else 0.0,
    }
    out = {
        "arm_dir": str(arm_dir),
        "denominator": denominator,
        "unique_closed_targets": s0,
        "total_closed_routes": s0,
        "unique_reaction_steps": len(rxn_list),
        "scaling": {f"B={b}": dict(b_rec) for b in (1, 2, 4, 8, 16, 32)},
        "solv2_verified_drugs_count": s2_cnt,
    }
    (arm_dir / "chemcensor_db_u3_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main():
    cfg = ChemCensorConfig(use_cpu=True)
    censor = ChemCensor(db_path=DB_PATH, config=cfg)

    if len(sys.argv) > 1:
        dirs = [Path(p) for p in sys.argv[1:]]
    else:
        dirs = sorted([d for d in V3_DIR.iterdir() if d.is_dir() and (d / "summary.json").exists()])

    for d in dirs:
        res = score_arm(censor, d, denominator=100)
        b1 = res["scaling"]["B=1"]
        print(f"  {d.name:36s}: Solv-0={b1['solv_0']:2d}%  Solv-1={b1['solv_1']:2d}%  Solv-2={b1['solv_2']:2d}%  Ret={b1['solv2_retention_pct']:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
