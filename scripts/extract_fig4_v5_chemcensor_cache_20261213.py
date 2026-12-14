#!/usr/bin/env python3
"""Fast parallel extraction & official ChemCensor-DB-U3 per-reaction scoring for Fig 4 v5."""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any

from chemcensor import ChemCensor, ChemCensorConfig

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics"
DB_PATH = ROOT / "outputs/shared_host_storage/ursa_data/ChemCensor-DB-U3.sqlite"
OUT_CACHE = DIAG / "nmi_fig4_v5_chemcensor_cache_20261213.json"

MODEL_ARMS: dict[str, list[tuple[str, Path]]] = {
    "Retro-E-Plan (Co-Evolved)": [
        ("ursa_drugs100", DIAG / "qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated"),
        ("ursa_expert100", DIAG / "qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated"),
    ],
    "Retro-E-Plan (w/o E-Critic)": [
        ("ursa_drugs100", DIAG / "qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_drugs100_v5_neurosymbolic_r32"),
        ("ursa_expert100", DIAG / "qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_expert100_v5_neurosymbolic_r32"),
    ],
    "Pure RetroChimera+Retro*": [
        ("ursa_drugs100", DIAG / "nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_drugs100"),
        ("ursa_expert100", DIAG / "nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_expert100"),
    ],
    "Qwen3.5-397B": [
        ("ursa_drugs100", DIAG / "frontier_llm_baselines_20261204/qwen35_397b_ursa_drugs100"),
        ("ursa_expert100", DIAG / "frontier_llm_baselines_20261204/qwen35_397b_ursa_expert100"),
    ],
    "MiniMax-M4": [
        ("ursa_drugs100", DIAG / "frontier_llm_baselines_v2_20261204/minimax_m4_ursa_drugs100"),
        ("ursa_expert100", DIAG / "frontier_llm_baselines_v2_20261204/minimax_m4_ursa_expert100"),
    ],
    "GLM-5.4": [
        ("ursa_drugs100", DIAG / "frontier_llm_baselines_v2_20261204/glm54_ursa_drugs100"),
        ("ursa_expert100", DIAG / "frontier_llm_baselines_v2_20261204/glm54_ursa_expert100"),
    ],
    "Doubao-Seed-2.0": [
        ("ursa_drugs100", DIAG / "frontier_llm_baselines_v3_20261211/doubao_seed2_ursa_drugs100"),
        ("ursa_expert100", DIAG / "frontier_llm_baselines_v3_20261211/doubao_seed2_ursa_expert100"),
    ],
    "Qwen3-235B-A22B": [
        ("ursa_drugs100", DIAG / "frontier_llm_baselines_v3_20261211/qwen3_235b_ursa_drugs100"),
        ("ursa_expert100", DIAG / "frontier_llm_baselines_v3_20261211/qwen3_235b_ursa_expert100"),
    ],
    "Qwen4-35B-A3B": [
        ("ursa_drugs100", DIAG / "frontier_llm_baselines_v3_20261211/qwen4_35b_ursa_drugs100"),
        ("ursa_expert100", DIAG / "frontier_llm_baselines_v3_20261211/qwen4_35b_ursa_expert100"),
    ],
}


def _read_one_group(jf: Path) -> list[dict[str, Any]]:
    try:
        obj = json.loads(jf.read_text(encoding="utf-8"))
    except Exception:
        return []
    objs = obj if isinstance(obj, list) else [obj]
    out = []
    for rec in objs:
        if not isinstance(rec, dict):
            continue
        ev = rec.get("reward_evidence") or {}
        is_closed = bool(
            rec.get("closed")
            or str(rec.get("status", "")).lower() in ("stock_solved", "solved", "closed")
            or ev.get("structural_stock_closed")
        )
        if not is_closed:
            continue
        raw_tid = str(rec.get("task_id") or rec.get("target_id") or jf.parent.name)
        tid = raw_tid.split("__b")[0]
        root = str(rec.get("root") or rec.get("target") or "")
        rxns = rec.get("reactions") or []
        if not root or not rxns:
            continue
        rxn_list = []
        for r in rxns:
            if not isinstance(r, dict):
                continue
            prod = str(r.get("product") or "").strip()
            precs = r.get("precursors") or []
            if isinstance(precs, str):
                precs = [x.strip() for x in precs.split(".") if x.strip()]
            precs = [str(x).strip() for x in precs if str(x).strip()]
            if prod and precs:
                rxn_list.append({"precursors": precs, "product": prod, "rxn_smiles": ".".join(precs) + ">>" + prod})
        if not rxn_list:
            continue
        tcost = ev.get("triple_gate_cost")
        score = -float(tcost) if tcost is not None else float(rec.get("total_reward", rec.get("score", 0.0)) or 0.0)
        b_idx = int(rec.get("branch_idx", rec.get("b_idx", 0)) or 0)
        out.append({"target_id": tid, "root": root, "score": score, "b_idx": b_idx, "reactions": rxn_list})
    return out


def extract_best_routes(arm_dir: Path) -> dict[str, dict[str, Any]]:
    gdir = arm_dir / "groups"
    if not gdir.exists():
        return {}
    jfiles = sorted(gdir.glob("*/scored_group.json"))
    best_by_tid: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for items in pool.map(_read_one_group, jfiles):
            for it in items:
                tid = it["target_id"]
                prev = best_by_tid.get(tid)
                # Keep top-scoring / earliest branch closed route (for B=1..16 we keep up to 4 candidate routes per target!)
                if prev is None:
                    best_by_tid[tid] = {"target_id": tid, "root": it["root"], "routes": [it]}
                elif len(prev["routes"]) < 4:
                    prev["routes"].append(it)
                else:
                    # Replace worst if better score
                    worst_i = min(range(len(prev["routes"])), key=lambda i: prev["routes"][i]["score"])
                    if it["score"] > prev["routes"][worst_i]["score"]:
                        prev["routes"][worst_i] = it
    return best_by_tid


def main():
    all_data: dict[str, list[dict[str, Any]]] = {}
    uniq_rxns: set[str] = set()

    for mname, arm_list in MODEL_ARMS.items():
        m_entries = []
        for bname, adir in arm_list:
            tmap = extract_best_routes(adir)
            for tid, rec in tmap.items():
                rec["bench"] = bname
                m_entries.append(rec)
                for rt in rec["routes"]:
                    for rx in rt["reactions"]:
                        uniq_rxns.add(rx["rxn_smiles"])
        all_data[mname] = m_entries
        print(f"Extracted {mname}: {len(m_entries)} closed targets")

    print(f"Scoring {len(uniq_rxns):,} unique reactions with official ChemCensor-DB-U3...")
    censor = ChemCensor(db_path=str(DB_PATH), config=ChemCensorConfig(use_cpu=True))
    rxn_scores: dict[str, dict[str, bool]] = {}
    for i, rs in enumerate(sorted(uniq_rxns)):
        try:
            ev = censor.evaluate(rs)
            s1 = bool(ev.select(False))
            s2 = bool(ev.select(True))
        except Exception:
            s1, s2 = False, False
        rxn_scores[rs] = {"solv1": s1, "solv2": s2}
        if (i + 1) % 500 == 0:
            print(f"  ChemCensor scored {i+1}/{len(uniq_rxns)}...", flush=True)

    # Annotate best route per target (preferring a Solv-2 passing route if any of top-4 passes, matching B<=4 protocol)
    final_models: dict[str, list[dict[str, Any]]] = {}
    for mname, entries in all_data.items():
        out_list = []
        n_s2 = 0
        for rec in entries:
            chosen = None
            for rt in sorted(rec["routes"], key=lambda x: x["score"], reverse=True):
                all_s1 = all(rxn_scores[rx["rxn_smiles"]]["solv1"] for rx in rt["reactions"])
                all_s2 = all(rxn_scores[rx["rxn_smiles"]]["solv2"] for rx in rt["reactions"])
                rt_annotated = {
                    "target_id": rec["target_id"],
                    "bench": rec["bench"],
                    "target_smiles": rec["root"],
                    "solv0": True,
                    "solv1": all_s1,
                    "solv2": all_s2,
                    "reactions": [
                        {**rx, **rxn_scores[rx["rxn_smiles"]]}
                        for rx in rt["reactions"]
                    ],
                }
                if chosen is None or (all_s2 and not chosen["solv2"]):
                    chosen = rt_annotated
                    if all_s2:
                        break
            if chosen is not None:
                if chosen["solv2"]:
                    n_s2 += 1
                out_list.append(chosen)
        final_models[mname] = out_list
        print(f"  FINAL {mname}: closed={len(out_list)}, Solv-2={n_s2} ({100.0*n_s2/max(1,len(out_list)):.1f}% ret)")

    OUT_CACHE.write_text(json.dumps({"n_unique_rxns": len(uniq_rxns), "models": final_models}, indent=2), encoding="utf-8")
    print(f"SAVED CACHE: {OUT_CACHE}")


if __name__ == "__main__":
    main()
