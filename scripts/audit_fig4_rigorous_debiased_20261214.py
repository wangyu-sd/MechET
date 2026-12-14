#!/usr/bin/env python3
"""Referee #2 Debiased Rigor Audit across all 2,329 FDA drugs (19,724 ChemCensor-DB-U3 rxns) & 6 Frontier LLMs."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy import stats

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics/fig4_grand_campaign_20261214"
FDA_META = ROOT / "outputs/shared_host_storage/fda_approved_drugs_20261214/fda_approved_small_molecules_full.jsonl"
ROUTES_CACHE = DIAG / "fda2329_top4_routes_cache_20261214.json"
SCORES_CACHE = DIAG / "fda2329_chemcensor_rxn_cache_20261214.json"
V5_GRAND = ROOT / "outputs/diagnostics/nmi_fig4_v5_grand_audit_20261213.json"
OUT_JSON = DIAG / "fda2329_rigorous_debiased_audit_20261214.json"


def mol_props(smi: str) -> tuple[float, int, int]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 0.0, 0, 0
    return float(Descriptors.MolWt(m)), int(m.GetNumHeavyAtoms()), int(rdMolDescriptors.CalcNumRings(m))


def main():
    fda_rows = [json.loads(l) for l in FDA_META.read_text().splitlines() if l.strip()]
    routes = json.loads(ROUTES_CACHE.read_text())
    scores = json.loads(SCORES_CACHE.read_text())
    v5 = json.loads(V5_GRAND.read_text())

    meta = {}
    for idx, r in enumerate(fda_rows):
        meta[f"fda_{idx:04d}_{r['chembl_id']}"] = r

    arm_a = routes["Retro-E-Plan (Co-Evolved)"]
    arm_b = routes["Pure RetroChimera+Retro*"]

    def is_s1(rt):
        return all(scores.get(rs, {}).get("solv1", False) for rs in rt["rxn_smiles"])

    def is_s2(rt):
        return all(scores.get(rs, {}).get("solv2", False) for rs in rt["rxn_smiles"])

    def best_rt(rmap, tid):
        rts = rmap.get(tid, [])
        if not rts:
            return None
        for rt in rts:
            if is_s2(rt):
                return rt
        for rt in rts:
            if is_s1(rt):
                return rt
        return rts[0]

    # ==========================================================================
    # CHECK 1: Debiased Temporal Selectivity (Solv-1 vs Conditional Solv-2 | Solv-1)
    # ==========================================================================
    eras = [
        ("<=1979", lambda y: y is not None and y <= 1979),
        ("1980-1999", lambda y: y is not None and 1980 <= y <= 1999),
        ("2000-2014", lambda y: y is not None and 2000 <= y <= 2014),
        ("2015-2025", lambda y: y is not None and y >= 2015),
    ]
    temporal_debiased = {}
    for elabel, fn in eras:
        tids = [t for t, m in meta.items() if fn(m.get("first_approval"))]
        n_solv0 = sum(1 for t in tids if best_rt(arm_a, t) is not None)
        n_s1 = sum(1 for t in tids if best_rt(arm_a, t) is not None and is_s1(best_rt(arm_a, t)))
        n_s2 = sum(1 for t in tids if best_rt(arm_a, t) is not None and is_s2(best_rt(arm_a, t)))
        mean_mw = float(np.mean([meta[t]["mw"] for t in tids]))
        mean_fsp3 = float(np.mean([meta[t]["fsp3"] for t in tids]))
        mean_chiral = float(np.mean([meta[t]["n_chiral_centers"] for t in tids]))
        temporal_debiased[elabel] = {
            "n": len(tids),
            "solv0_pct": round(100.0 * n_solv0 / len(tids), 2),
            "solv1_pct": round(100.0 * n_s1 / len(tids), 2),
            "solv2_pct": round(100.0 * n_s2 / len(tids), 2),
            "cond_s2_given_s1_pct": round(100.0 * n_s2 / max(1, n_s1), 2),
            "nonlocal_fg_conflict_pct": round(100.0 * (n_s1 - n_s2) / max(1, n_s1), 2),
            "mean_mw": round(mean_mw, 1),
            "mean_fsp3": round(mean_fsp3, 3),
            "mean_chiral": round(mean_chiral, 2),
        }

    # Exact Fisher test on Conditional Solv-2|Solv-1: 2015-2025 vs 2000-2014
    t_old = [t for t, m in meta.items() if (m.get("first_approval") or 0) <= 2014 and m.get("first_approval") is not None]
    t_new = [t for t, m in meta.items() if (m.get("first_approval") or 0) >= 2015]
    old_s1 = sum(1 for t in t_old if best_rt(arm_a, t) is not None and is_s1(best_rt(arm_a, t)))
    old_s2 = sum(1 for t in t_old if best_rt(arm_a, t) is not None and is_s2(best_rt(arm_a, t)))
    new_s1 = sum(1 for t in t_new if best_rt(arm_a, t) is not None and is_s1(best_rt(arm_a, t)))
    new_s2 = sum(1 for t in t_new if best_rt(arm_a, t) is not None and is_s2(best_rt(arm_a, t)))
    _, p_cond_cliff = stats.fisher_exact([[old_s2, old_s1 - old_s2], [new_s2, new_s1 - new_s2]])

    # ==========================================================================
    # CHECK 2: Complex Building-Block-Only Supply-Chain Hypergraph (MW>=120 & rings>=1)
    # ==========================================================================
    leaf_prop_cache = {}
    complex_hub_to_drugs = defaultdict(set)
    all_hub_to_drugs = defaultdict(set)
    solved_n = 0
    for tid in meta:
        rt = best_rt(arm_a, tid)
        if rt is None:
            continue
        solved_n += 1
        for lf in set(rt["leaves"]):
            all_hub_to_drugs[lf].add(tid)
            if lf not in leaf_prop_cache:
                leaf_prop_cache[lf] = mol_props(lf)
            mw, ha, nrings = leaf_prop_cache[lf]
            # Complex synthetic building block: MW >= 120, >= 1 ring, >= 9 heavy atoms
            if mw >= 120.0 and nrings >= 1 and ha >= 9:
                complex_hub_to_drugs[lf].add(tid)

    ranked_complex = sorted(complex_hub_to_drugs.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    disrupted = set()
    complex_curve = []
    for idx, (smi, ds) in enumerate(ranked_complex[:200], 1):
        disrupted |= ds
        if idx in (1, 5, 10, 20, 30, 50, 75, 100, 150, 200):
            complex_curve.append({
                "top_k": idx,
                "cum_drugs": len(disrupted),
                "cum_pct": round(100.0 * len(disrupted) / max(1, solved_n), 2),
            })

    # ==========================================================================
    # CHECK 3: Starting-Material MW-Controlled Step Economy (Anti-Intermediate-Cheating!)
    # ==========================================================================
    common = [t for t in meta if t in arm_a and t in arm_b]
    sa_all, sb_all = [], []
    mw_a_all, mw_b_all = [], []
    sa_fair, sb_fair = [], []  # strictly where max_leaf_mw(Retro-E) <= max_leaf_mw(PureRC) + 1e-3
    for t in common:
        ra, rb = arm_a[t][0], arm_b[t][0]
        la_mws = [mol_props(s)[0] for s in ra["leaves"]] or [0.0]
        lb_mws = [mol_props(s)[0] for s in rb["leaves"]] or [0.0]
        ma, mb = max(la_mws), max(lb_mws)
        sa_all.append(ra["n_steps"]); sb_all.append(rb["n_steps"])
        mw_a_all.append(ma); mw_b_all.append(mb)
        if ma <= mb + 1e-3:
            sa_fair.append(ra["n_steps"]); sb_fair.append(rb["n_steps"])

    shorter_all = sum(1 for x, y in zip(sa_all, sb_all) if x < y)
    longer_all = sum(1 for x, y in zip(sa_all, sb_all) if x > y)
    shorter_fair = sum(1 for x, y in zip(sa_fair, sb_fair) if x < y)
    longer_fair = sum(1 for x, y in zip(sa_fair, sb_fair) if x > y)
    _, p_mw_diff = stats.wilcoxon(mw_a_all, mw_b_all)
    _, p_step_fair = stats.wilcoxon(sa_fair, sb_fair) if any(x != y for x, y in zip(sa_fair, sb_fair)) else (0, 1.0)

    # ==========================================================================
    # CHECK 4: Full 6-Frontier-LLM Pooled Meta-Analysis (ZERO cherry-picking!)
    # ==========================================================================
    llms = ["Qwen3-235B-A22B", "Qwen3.5-397B", "Qwen4-35B-A3B", "Doubao-Seed-2.0", "GLM-5.4", "MiniMax-M4"]
    w2s = v5["weak_to_strong"]
    ff = sum(w2s[m]["flagged_fail"] for m in llms)
    fp = sum(w2s[m]["flagged_pass"] for m in llms)
    uf = sum(w2s[m]["unflagged_fail"] for m in llms)
    up = sum(w2s[m]["unflagged_pass"] for m in llms)
    pooled_or, pooled_p = stats.fisher_exact([[ff, fp], [uf, up]])
    # Mantel-Haenszel pooled OR across all 6 LLM strata
    mh_num = sum((w2s[m]["flagged_fail"] * w2s[m]["unflagged_pass"]) / max(1, w2s[m]["n_solv0"]) for m in llms)
    mh_den = sum((w2s[m]["flagged_pass"] * w2s[m]["unflagged_fail"]) / max(1, w2s[m]["n_solv0"]) for m in llms)
    mh_or = mh_num / max(1e-9, mh_den)

    out = {
        "check1_temporal_debiased": {
            "eras": temporal_debiased,
            "old_le2014_cond_s2_given_s1_pct": round(100.0 * old_s2 / max(1, old_s1), 2),
            "new_ge2015_cond_s2_given_s1_pct": round(100.0 * new_s2 / max(1, new_s1), 2),
            "fisher_p_cond_cliff": float(p_cond_cliff),
        },
        "check2_complex_bb_supply_chain": {
            "total_solved_drugs": solved_n,
            "unique_complex_bbs_mw120_ring1": len(ranked_complex),
            "top15_complex_bbs": [
                {"rank": i + 1, "smiles": s, "drugs": len(ds), "mw": round(leaf_prop_cache[s][0], 1)}
                for i, (s, ds) in enumerate(ranked_complex[:15])
            ],
            "disruption_curve": complex_curve,
        },
        "check3_mw_controlled_step_economy": {
            "n_common": len(common),
            "mean_steps_retroe": round(float(np.mean(sa_all)), 3),
            "mean_steps_rc": round(float(np.mean(sb_all)), 3),
            "mean_max_leaf_mw_retroe": round(float(np.mean(mw_a_all)), 2),
            "mean_max_leaf_mw_rc": round(float(np.mean(mw_b_all)), 2),
            "wilcoxon_p_max_leaf_mw": float(p_mw_diff),
            "shorter_all": shorter_all,
            "longer_all": longer_all,
            "n_strictly_equal_or_smaller_leaf_mw": len(sa_fair),
            "fair_mean_steps_retroe": round(float(np.mean(sa_fair)), 3),
            "fair_mean_steps_rc": round(float(np.mean(sb_fair)), 3),
            "fair_shorter": shorter_fair,
            "fair_longer": longer_fair,
            "fair_wilcoxon_p": float(p_step_fair),
        },
        "check4_all6_llm_meta_analysis": {
            "models_included": llms,
            "total_routes": ff + fp + uf + up,
            "flagged_fail": ff,
            "flagged_pass": fp,
            "unflagged_fail": uf,
            "unflagged_pass": up,
            "pooled_flagged_fail_precision_pct": round(100.0 * ff / max(1, ff + fp), 2),
            "pooled_unflagged_fail_pct": round(100.0 * uf / max(1, uf + up), 2),
            "pooled_fisher_or": round(float(pooled_or), 2),
            "mantel_haenszel_or": round(float(mh_or), 2),
            "pooled_fisher_p": float(pooled_p),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
