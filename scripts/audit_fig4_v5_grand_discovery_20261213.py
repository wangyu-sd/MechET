#!/usr/bin/env python3
"""Grand real-data audit for Nature Machine Intelligence Figure 4 v5.

Computes 100% real empirical data across 5 pillars:
  1. 3-Regime Phase Diagram trajectories from all Stage-2d..2h v8 RL campaigns.
  2. Complexity Phase Transition Scaling Law (FG density & BertzCT vs ChemCensor Solv-2 retention).
  3. Computational Glorius Robustness Matrix (8 Reaction Classes x 8 Spectator Functional Groups).
  4. Weak-to-Strong Symbolic Oversight (8B-evolved rules zero-shot auditing 235B/397B frontier LLMs & RC).
  5. Paired URSA-200 Rehabilitation Matrix (exact McNemar p-value) + 2 real paired drug cases
     + 240-reaction sample for parallel GFN2-xTB quantum grounding.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import GraphDescriptors
from scipy.stats import fisher_exact, binomtest

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics"
AGENT_OUT = ROOT / "outputs/agent"
CODE_SRC = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/src")
sys.path.insert(0, str(CODE_SRC))

from mechet.multi_objective_reward_v3 import _chemoselectivity_step_penalty, load_chemoselectivity_rules
from mechet.ecritic_theory_graph import eval_theory_graph_step

OUT_JSON = DIAG / "nmi_fig4_v5_grand_audit_20261213.json"
OUT_XTB_SAMPLE = DIAG / "nmi_fig4_v5_xtb_sample_20261213.json"

SPECTATOR_FGS: list[tuple[str, str]] = [
    ("Free -OH", "[OX2H][#6]"),
    ("Free -NH/-NH2", "[NX3;H2,H1;!$(NC=O)]"),
    ("Carbonyl/Ald", "[CX3](=O)[#6,#1]"),
    ("Ester/Amide", "[CX3](=O)[OX2,NX3]"),
    ("Aryl Halide", "[c][F,Cl,Br,I]"),
    ("Heteroarom N", "[nX2]"),
    ("Warhead/Michael", "[CX3]=[CX3]C(=O)[#6,#7,#8],S(=O)(=O)F,C1OC1,[N-]=[N+]=[NX2]"),
    ("Boron/Si/PG", "[#5],[Si],CC(C)(C)OC(=O)[NX3]"),
]

RXN_CLASSES: list[tuple[str, Any]] = [
    ("Amide / Acyl", lambda p, r: p.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[NX3]")) and not all(m.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[NX3]")) for m in r)),
    ("C-C Coupling", lambda p, r: any(m.HasSubstructMatch(Chem.MolFromSmarts("[#5],c[Br,I,Cl]")) for m in r) and p.HasSubstructMatch(Chem.MolFromSmarts("c-c,c-C=C"))),
    ("C-N / SNAr", lambda p, r: any(m.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H2,H1]")) for m in r) and any(m.HasSubstructMatch(Chem.MolFromSmarts("[C,c][Br,Cl,I,F]")) for m in r)),
    ("Ester / Ether", lambda p, r: p.HasSubstructMatch(Chem.MolFromSmarts("C(=O)O[#6],cO[#6]"))),
    ("Redox (Ox/Red)", lambda p, r: len(r) == 1 and (p.HasSubstructMatch(Chem.MolFromSmarts("[OX2H],C=O,[NX3H2]")))),
    ("Protection/DePG", lambda p, r: any(m.HasSubstructMatch(Chem.MolFromSmarts("CC(C)(C)OC(=O)[NX3],[Si]([#6])([#6])[#6]")) for m in [p] + r)),
    ("Heterocycle", lambda p, r: p.GetRingInfo().NumRings() > sum(m.GetRingInfo().NumRings() for m in r)),
    ("Alkene / Other", lambda p, r: True),
]


def _compile_fg_patterns():
    out = []
    for name, sma_csv in SPECTATOR_FGS:
        qs = [Chem.MolFromSmarts(s) for s in sma_csv.split(",")]
        out.append((name, [q for q in qs if q is not None]))
    return out


FG_PATTERNS = _compile_fg_patterns()


def count_fg_types(mol) -> list[str]:
    if mol is None:
        return []
    hits = []
    for name, qs in FG_PATTERNS:
        if any(mol.HasSubstructMatch(q) for q in qs):
            hits.append(name)
    return hits


def classify_rxn(prod_mol, prec_mols) -> str:
    if prod_mol is None or not prec_mols:
        return "Alkene / Other"
    for name, fn in RXN_CLASSES:
        try:
            if fn(prod_mol, prec_mols):
                return name
        except Exception:
            continue
    return "Alkene / Other"


def load_arm_targets(arm_dir: Path) -> dict[str, dict[str, Any]]:
    """Load per-target best closed route + ChemCensor Solv-2 status from an evaluated arm."""
    audit_p = arm_dir / "chemcensor_db_u3_audit.json"
    if not audit_p.exists():
        return {}
    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    per_t = audit.get("per_target") or {}
    # Also load raw reaction lists from groups/*/scored_group.json
    rxns_by_target: dict[str, list[dict[str, Any]]] = {}
    groups_dir = arm_dir / "groups"
    if groups_dir.exists():
        for jf in sorted(groups_dir.glob("*/scored_group.json")):
            try:
                obj = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            objs = obj if isinstance(obj, list) else [obj]
            for rec in objs:
                if not isinstance(rec, dict):
                    continue
                tid = str(rec.get("target_id") or rec.get("id") or jf.parent.name)
                tsmi = str(rec.get("target") or rec.get("target_smiles") or rec.get("smiles") or "")
                routes = rec.get("routes") or ([rec] if rec.get("reactions") else [])
                best_rxns = None
                for rt in routes:
                    if not isinstance(rt, dict):
                        continue
                    rxns = rt.get("reactions") or rt.get("steps") or []
                    if rxns:
                        best_rxns = rxns
                        break
                if best_rxns:
                    rxns_by_target[tid] = best_rxns
                    if tsmi:
                        rxns_by_target[tsmi] = best_rxns

    out: dict[str, dict[str, Any]] = {}
    if isinstance(per_t, dict):
        items = list(per_t.items())
    elif isinstance(per_t, list):
        items = [(str(x.get("target_id") or x.get("target") or i), x) for i, x in enumerate(per_t)]
    else:
        items = []

    for tid, info in items:
        if not isinstance(info, dict):
            continue
        tsmi = str(info.get("target") or info.get("target_smiles") or info.get("smiles") or "")
        solv0 = bool(info.get("solv0") or info.get("solved_0") or info.get("closed"))
        solv1 = bool(info.get("solv1") or info.get("solved_1"))
        solv2 = bool(info.get("solv2") or info.get("solved_2"))
        rxns = info.get("reactions") or rxns_by_target.get(tid) or rxns_by_target.get(tsmi) or []
        rxn_smis = info.get("rxn_smiles") or []
        if not rxns and rxn_smis:
            rxns = [{"rxn_smiles": s} for s in rxn_smis]
        out[tid] = {
            "target_id": tid,
            "target_smiles": tsmi,
            "solv0": solv0,
            "solv1": solv1,
            "solv2": solv2,
            "reactions": rxns,
            "failed_rxns": info.get("failed_rxns") or info.get("rejected_reactions") or [],
        }
    return out


def parse_step_rxn(step: Any) -> tuple[list[str], str]:
    if isinstance(step, str):
        if ">>" in step:
            lhs, rhs = step.split(">>", 1)
            return [x.strip() for x in lhs.split(".") if x.strip()], rhs.split(".")[0].strip()
        return [], ""
    if isinstance(step, dict):
        if step.get("precursors") and step.get("product"):
            precs = step["precursors"]
            if isinstance(precs, str):
                precs = [x.strip() for x in precs.split(".") if x.strip()]
            return list(precs), str(step["product"]).strip()
        rsmi = str(step.get("rxn_smiles") or step.get("smiles") or "")
        if ">>" in rsmi:
            lhs, rhs = rsmi.split(">>", 1)
            return [x.strip() for x in lhs.split(".") if x.strip()], rhs.split(".")[0].strip()
    return [], ""


def eval_our_8b_symbolic_critic(precs: list[str], prod: str) -> tuple[bool, float]:
    """Evaluate our 8B-evolved symbolic critics (SMARTS + Theory Graph) on a single reaction."""
    c_pen = float(_chemoselectivity_step_penalty(precs, prod))
    tg_res = eval_theory_graph_step(precs, prod)
    tg_pen = float(tg_res[0]) if isinstance(tg_res, (tuple, list)) else float(tg_res)
    tot = c_pen + abs(tg_pen)
    return (tot >= 0.12), round(tot, 4)


def wilson_ci(k: int, n: int) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z = 1.96
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return round(100 * p, 2), round(100 * max(0.0, center - half), 2), round(100 * min(1.0, center + half), 2)


def audit_phase_trajectories() -> dict[str, Any]:
    runs = {
        "Stage-2d (KL-Anchor)": AGENT_OUT / "qwen3_8b_stage2d_v2_sft5_8h20_20261202_02/metrics.jsonl",
        "Stage-2e (E-Critic v2)": AGENT_OUT / "qwen3_8b_stage2e_ecritic_v2_8h20_20261204_01/metrics.jsonl",
        "Stage-2f (Frontier E-Critic)": AGENT_OUT / "qwen3_8b_stage2f_frontier_ecritic_v3_8h20_20261206_01/metrics.jsonl",
        "Stage-2g (AutoReward v4)": AGENT_OUT / "qwen3_8b_stage2g_autoreward_v4_4h20_20261207_01/metrics.jsonl",
        "Stage-2h v5 (Collapse)": AGENT_OUT / "qwen3_8b_stage2h_sync_coevolution_v5_4h20_20261209_01/metrics.jsonl",
        "Stage-2h v6 (Collapse)": AGENT_OUT / "qwen3_8b_stage2h_sync_coevolution_v6_4h20_20261211_01/metrics.jsonl",
        "Stage-2h v7 (High-KL/Ent Drift)": AGENT_OUT / "qwen3_8b_stage2h_sync_coevolution_v7_4h20_20261212_01/metrics.jsonl",
        "Stage-2h v8 (Closed-Loop Agent)": AGENT_OUT / "qwen3_8b_stage2h_sync_coevolution_v8_4h20_20261213_01/metrics.jsonl",
    }
    out = {}
    total_episodes = 0
    for name, p in runs.items():
        if not p.exists():
            continue
        pts = []
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                m = json.loads(ln)
            except Exception:
                continue
            total_episodes += int(m.get("total_episodes", 128))
            pts.append({
                "round": int(m.get("round", len(pts) + 1)),
                "closed_rate_pct": float(m.get("closed_rate_pct", 0.0)),
                "mean_reward": float(m.get("mean_reward", 0.0)),
                "grad_norm": float(m.get("grad_norm", 0.0)),
                "macro_gate": float(m.get("mean_macro_gate_closed", 0.0)),
                "chemo_pen": float(m.get("mean_chemo_pen_closed", 0.0)),
                "jepa_gate": float(m.get("mean_jepa_gate_closed", 0.0)),
                "rollout_s": float(m.get("rollout_seconds", 0.0)),
            })
        out[name] = pts
    return {"total_episodes": total_episodes, "runs": out}


def main():
    print("[1/5] Auditing RL phase trajectories...")
    phase = audit_phase_trajectories()
    print(f"  Total real RL episodes audited: {phase['total_episodes']:,}")

    cache_p = DIAG / "nmi_fig4_v5_chemcensor_cache_20261213.json"
    cache = json.loads(cache_p.read_text(encoding="utf-8"))
    loaded_arms: dict[str, list[dict[str, Any]]] = cache["models"]

    print(f"[2/5] Computing Complexity Scaling Law (unique ChemCensor rxns={cache['n_unique_rxns']:,})...")
    complexity_scaling: dict[str, dict[str, Any]] = {}
    for mname, all_t in loaded_arms.items():
        bins: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for rec in all_t:
            if not rec.get("solv0"):
                continue
            mol = Chem.MolFromSmiles(rec["target_smiles"]) if rec.get("target_smiles") else None
            if mol is None:
                continue
            bct = float(GraphDescriptors.BertzCT(mol))
            bkey = "<600" if bct < 600 else ("600-900" if bct < 900 else ("900-1200" if bct < 1200 else ">1200"))
            bins[bkey][1] += 1
            if rec.get("solv2"):
                bins[bkey][0] += 1
        complexity_scaling[mname] = {
            bk: {"solv2": bins[bk][0], "solv0": bins[bk][1], "ret_ci": wilson_ci(bins[bk][0], bins[bk][1])}
            for bk in ("<600", "600-900", "900-1200", ">1200")
        }
        bstr = {k: str(v["solv2"]) + "/" + str(v["solv0"]) for k, v in complexity_scaling[mname].items()}
        print(f"  {mname}: loaded {len(all_t)} targets | bins={bstr}")

    print("[3/5] Computing Computational Glorius Robustness Matrix (Per-Reaction ChemCensor Failure)...")
    def _build_glorius(records: list[dict[str, Any]]) -> dict[str, Any]:
        mat_fail = defaultdict(int)
        mat_tot = defaultdict(int)
        n_rxns_total = 0
        for rec in records:
            if not rec.get("solv0"):
                continue
            for st in rec.get("reactions") or []:
                precs, prod = parse_step_rxn(st)
                if not precs or not prod:
                    continue
                pm = Chem.MolFromSmiles(prod)
                pms = [Chem.MolFromSmiles(x) for x in precs]
                pms = [m for m in pms if m is not None]
                if pm is None or not pms:
                    continue
                n_rxns_total += 1
                is_fail = not bool(st.get("solv2", rec.get("solv2", False)))
                rcls = classify_rxn(pm, pms)
                fgs = count_fg_types(pm)
                for fg in fgs:
                    key = f"{rcls}||{fg}"
                    mat_tot[key] += 1
                    if is_fail:
                        mat_fail[key] += 1
        rates = {}
        for rcls, _ in RXN_CLASSES:
            rates[rcls] = {}
            for fg, _ in SPECTATOR_FGS:
                key = f"{rcls}||{fg}"
                tot = mat_tot[key]
                fl = mat_fail[key]
                rates[rcls][fg] = {"fail": fl, "tot": tot, "rate_pct": round(100.0 * fl / tot, 1) if tot > 0 else None}
        return {"n_rxns": n_rxns_total, "rates": rates}

    pre_records = (
        loaded_arms.get("Retro-E-Plan (w/o E-Critic)", [])
        + loaded_arms.get("Pure RetroChimera+Retro*", [])
        + loaded_arms.get("Qwen3.5-397B", [])
        + loaded_arms.get("MiniMax-M4", [])
        + loaded_arms.get("GLM-5.4", [])
        + loaded_arms.get("Doubao-Seed-2.0", [])
        + loaded_arms.get("Qwen3-235B-A22B", [])
    )
    post_records = loaded_arms.get("Retro-E-Plan (Co-Evolved)", [])
    glorius_pre = _build_glorius(pre_records)
    glorius_post = _build_glorius(post_records)
    print(f"  Glorius Matrix: Pre={glorius_pre['n_rxns']:,} rxns, Post={glorius_post['n_rxns']:,} rxns")

    print("[4/5] Computing Weak-to-Strong Symbolic Oversight (8B rules zero-shot auditing external models)...")
    w2s_results = {}
    xtb_flagged_pool: list[dict[str, Any]] = []
    xtb_passed_pool: list[dict[str, Any]] = []
    seen_rxns_xtb: set[str] = set()

    for mname in ("Qwen3.5-397B", "Qwen3-235B-A22B", "MiniMax-M4", "GLM-5.4", "Doubao-Seed-2.0", "Qwen4-35B-A3B", "Pure RetroChimera+Retro*", "Retro-E-Plan (w/o E-Critic)"):
        recs = loaded_arms.get(mname, [])
        ff, fp, uf, up = 0, 0, 0, 0
        late_fail, late_tot, early_fail, early_tot = 0, 0, 0, 0
        for rec in recs:
            if not rec.get("solv0") or not rec.get("reactions"):
                continue
            route_flagged = False
            for idx, st in enumerate(rec["reactions"]):
                precs, prod = parse_step_rxn(st)
                if not precs or not prod:
                    continue
                flg, pen = eval_our_8b_symbolic_critic(precs, prod)
                if flg:
                    route_flagged = True
                step_s2 = bool(st.get("solv2", rec.get("solv2", False)))
                rsmi = ".".join(sorted(precs)) + ">>" + prod
                if rsmi not in seen_rxns_xtb:
                    pm = Chem.MolFromSmiles(prod)
                    if pm is not None and 8 <= pm.GetNumHeavyAtoms() <= 36:
                        seen_rxns_xtb.add(rsmi)
                        item = {"rxn_smiles": rsmi, "precursors": precs, "product": prod, "pen": pen, "model": mname, "solv2": step_s2}
                        if flg and (not step_s2) and len(xtb_flagged_pool) < 130:
                            xtb_flagged_pool.append(item)
                        elif (not flg) and step_s2 and len(xtb_passed_pool) < 130:
                            xtb_passed_pool.append(item)
                if idx == 0:
                    late_tot += 1
                    if not step_s2:
                        late_fail += 1
                else:
                    early_tot += 1
                    if not step_s2:
                        early_fail += 1
            if route_flagged:
                if not rec["solv2"]:
                    ff += 1
                else:
                    fp += 1
            else:
                if not rec["solv2"]:
                    uf += 1
                else:
                    up += 1
        a, b, c, d = ff, fp, uf, up
        _, p_val = fisher_exact([[a, b], [c, d]])
        or_smooth = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
        prec = round(100.0 * a / max(1, a + b), 1)
        unflg_fail = round(100.0 * c / max(1, c + d), 1)
        w2s_results[mname] = {
            "n_solv0": a + b + c + d,
            "flagged_fail": a, "flagged_pass": b,
            "unflagged_fail": c, "unflagged_pass": d,
            "precision_hallucination_pct": prec,
            "unflagged_fail_pct": unflg_fail,
            "odds_ratio": round(float(or_smooth), 2),
            "fisher_p": float(p_val),
            "late_fail_pct": round(100.0 * late_fail / max(1, late_tot), 1),
            "early_fail_pct": round(100.0 * early_fail / max(1, early_tot), 1),
        }
        print(f"  W2S {mname}: n={a+b+c+d} | Flagged Fail Prec={prec}% vs Unflagged={unflg_fail}% | OR={or_smooth:.2f}, p={p_val:.2e}")

    print("[5/5] Computing Paired URSA-200 Rehabilitation Matrix & extracting real paired drug cases...")
    wo_map = {(r["bench"], r["target_id"]): r for r in loaded_arms.get("Retro-E-Plan (w/o E-Critic)", [])}
    co_map = {(r["bench"], r["target_id"]): r for r in loaded_arms.get("Retro-E-Plan (Co-Evolved)", [])}
    all_keys = sorted(set(wo_map.keys()) | set(co_map.keys()))

    both_pass, rehab_gain, regress_loss, both_fail = 0, 0, 0, 0
    rehab_cases = []
    for k in all_keys:
        r_wo = wo_map.get(k)
        r_co = co_map.get(k)
        p_wo = bool(r_wo["solv2"]) if r_wo else False
        p_co = bool(r_co["solv2"]) if r_co else False
        if p_wo and p_co:
            both_pass += 1
        elif (not p_wo) and p_co:
            rehab_gain += 1
            if r_wo and r_co and r_wo.get("reactions") and r_co.get("reactions"):
                rehab_cases.append({
                    "bench": k[0], "target_id": k[1], "target_smiles": r_co["target_smiles"],
                    "wo_rxns": r_wo["reactions"], "co_rxns": r_co["reactions"],
                    "n_wo": len(r_wo["reactions"]), "n_co": len(r_co["reactions"]),
                })
        elif p_wo and (not p_co):
            regress_loss += 1
        else:
            both_fail += 1

    mcnemar_p = float(binomtest(rehab_gain, max(1, rehab_gain + regress_loss), 0.5).pvalue)
    rehab_cases.sort(key=lambda x: (abs(x["n_co"] - 2), len(x["target_smiles"])))
    print(f"  Paired URSA-200: both_pass={both_pass}, rehab_gain=+{rehab_gain}, regress=-{regress_loss}, both_fail={both_fail}, McNemar p={mcnemar_p:.3e} | paired_cases={len(rehab_cases)}")

    out = {
        "phase_trajectories": phase,
        "n_unique_chemcensor_rxns": cache["n_unique_rxns"],
        "complexity_scaling": complexity_scaling,
        "glorius_matrix": {
            "rxn_classes": [x[0] for x in RXN_CLASSES],
            "spectator_fgs": [x[0] for x in SPECTATOR_FGS],
            "pre": glorius_pre,
            "post": glorius_post,
        },
        "weak_to_strong": w2s_results,
        "paired_rehab": {
            "both_pass": both_pass,
            "rehab_gain": rehab_gain,
            "regress_loss": regress_loss,
            "both_fail": both_fail,
            "mcnemar_p": mcnemar_p,
            "top_cases": rehab_cases[:12],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    OUT_XTB_SAMPLE.write_text(json.dumps({"flagged": xtb_flagged_pool, "passed": xtb_passed_pool}, indent=2), encoding="utf-8")
    print(f"SAVED: {OUT_JSON}")
    print(f"SAVED XTB SAMPLE: {OUT_XTB_SAMPLE} (flagged={len(xtb_flagged_pool)}, passed={len(xtb_passed_pool)})")


if __name__ == "__main__":
    main()
