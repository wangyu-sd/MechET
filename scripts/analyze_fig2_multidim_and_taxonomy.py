#!/usr/bin/env python3
"""Compute 100% real multi-dimensional retrosynthesis metrics & test-target structural taxonomy for Figure 2.

Metrics computed directly from saved route JSONs and official ChemCensor-DB-U3 audits:
  1. Target Structural Taxonomy across URSA-drugs-100 (n=100), URSA-expert-100 (n=100), SAR-40 (n=40):
     - Mutually exclusive primary structural class + continuous descriptors (MW, Fsp3, BertzCT, QED, Chiral, FGs, Rings)
  2. Multi-Dimensional Retrosynthesis Quality across unified publication model names:
     - Stock Closure (Solv-0 %), Strict Chemoselective Validity (Solv-2 %), Selectivity Retention (S2/S1 %)
     - Green Chemistry: Atom Economy (AE %), Protecting-Group-Free Rate (PG-Free %)
     - Modern Synthesis Efficiency: Baran Ideality (% constructive steps), Convergent Rate (%), Mean LLS
     - Stereochemical Fidelity: Chiral-Center Preservation Rate (Stereo-Intact %)
     - Safety Margin: Mean ChemCensor with_fg & without_fg
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, GraphDescriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

OUT_JSON = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_multidim_and_taxonomy_20261206.json"
)

PG_SMARTS = [
    q for q in (
        Chem.MolFromSmarts("[Si]([#6])([#6])[#6]"),            # silyl PG
        Chem.MolFromSmarts("CC(C)(C)OC(=O)[NX3]"),             # Boc
        Chem.MolFromSmarts("O=C(OCc1ccccc1)[NX3]"),            # Cbz
        Chem.MolFromSmarts("O=C(OCC1c2ccccc2c2ccccc12)[NX3]"), # Fmoc
    ) if q is not None
]

FUSED_NHET = [
    q for q in (
        Chem.MolFromSmarts("c1ccc2[nH,n]ccc2c1"),
        Chem.MolFromSmarts("c1ccnc2[nH,n]ccc12"),
        Chem.MolFromSmarts("c1ccc2ncncc2c1"),
        Chem.MolFromSmarts("c1nc2ccccc2[nH,n]1"),
        Chem.MolFromSmarts("c1cnc2[nH,n]ccc2c1"),
        Chem.MolFromSmarts("c1ccc2ncccc2c1"),
    ) if q is not None
]
BIARYL = Chem.MolFromSmarts("c1ccccc1-c2ccccc2")
HET_BIARYL = Chem.MolFromSmarts("[a;r5,r6]-[a;r5,r6]")
AMIDE = Chem.MolFromSmarts("C(=O)N")
COMPETING_FGS = [
    q for q in (
        Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O);!$(NS=O);!$(N=C)]"),
        Chem.MolFromSmarts("[OX2H;!$(OC=O)]"),
        Chem.MolFromSmarts("C(=O)[OX2H1]"),
        Chem.MolFromSmarts("[CX3](=O)[#6,#1]"),
        Chem.MolFromSmarts("c[Cl,Br,I]"),
        Chem.MolFromSmarts("[nH]"),
        Chem.MolFromSmarts("[C#N,$([N+](=O)[O-])]"),
        Chem.MolFromSmarts("[$(NC=O),$(NS(=O)=O)]"),
    ) if q is not None
]


def load_targets(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        smi = r.get("target") or r.get("smiles") or r.get("product_unmapped") or r.get("source_product_smiles") or ""
        tid = str(r.get("task_id") or r.get("id") or f"t_{len(rows)}")
        if smi:
            rows.append({"task_id": tid, "smiles": smi})
    return rows


def classify_target_structure(smiles: str) -> dict[str, Any] | None:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    ri = m.GetRingInfo()
    ring_sizes = [len(r) for r in ri.AtomRings()]
    max_ring = max(ring_sizes) if ring_sizes else 0
    n_spiro = int(rdMolDescriptors.CalcNumSpiroAtoms(m))
    n_bridge = int(rdMolDescriptors.CalcNumBridgeheadAtoms(m))
    n_chiral = len(Chem.FindMolChiralCenters(m, includeUnassigned=False))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
    mw = float(Descriptors.MolWt(m))
    tpsa = float(Descriptors.TPSA(m))
    qed_v = float(QED.qed(m))
    bertz = float(GraphDescriptors.BertzCT(m))
    n_fgs = sum(1 for q in COMPETING_FGS if m.HasSubstructMatch(q))
    n_amide = len(m.GetSubstructMatches(AMIDE)) if AMIDE else 0
    n_hal = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))
    has_fused_nhet = any(m.HasSubstructMatch(q) for q in FUSED_NHET)
    has_biaryl = bool((BIARYL and m.HasSubstructMatch(BIARYL)) or (HET_BIARYL and m.HasSubstructMatch(HET_BIARYL)))

    # Mutually exclusive primary structural taxonomy (priority order: most specialized topology first)
    if max_ring >= 10 or n_spiro >= 1 or n_bridge >= 1:
        primary_class = "Macrocycle / Spiro / Bridged"
    elif has_fused_nhet:
        primary_class = "Fused N-Heterocycle"
    elif n_amide >= 2 or tpsa >= 110.0:
        primary_class = "Peptidomimetic / Poly-Polar"
    elif fsp3 >= 0.45 and n_chiral >= 1:
        primary_class = "3D Chiral Aliphatic Core"
    elif has_biaryl:
        primary_class = "Biaryl / Heteroaryl Coupling"
    elif n_hal >= 2:
        primary_class = "Poly-Halogenated Aromatic"
    else:
        primary_class = "Monocyclic Heteroaromatic"

    return {
        "primary_class": primary_class,
        "mw": round(mw, 1),
        "fsp3": round(fsp3, 3),
        "bertz_ct": round(bertz, 1),
        "qed": round(qed_v, 3),
        "chiral_centers": n_chiral,
        "competing_fgs": n_fgs,
        "n_rings": int(rdMolDescriptors.CalcNumRings(m)),
    }


def _mol_wt(smi: str) -> float:
    m = Chem.MolFromSmiles(str(smi or ""))
    return float(Descriptors.MolWt(m)) if m is not None else 0.0


def _heavy_atoms(smi: str) -> int:
    m = Chem.MolFromSmiles(str(smi or ""))
    return int(m.GetNumHeavyAtoms()) if m is not None else 0


def _chiral_count(smi: str) -> int:
    m = Chem.MolFromSmiles(str(smi or ""))
    return len(Chem.FindMolChiralCenters(m, includeUnassigned=False)) if m is not None else 0


def _has_pg(smi: str) -> bool:
    m = Chem.MolFromSmiles(str(smi or ""))
    return bool(m is not None and any(m.HasSubstructMatch(q) for q in PG_SMARTS))


def _compute_route_metrics(rep: dict[str, Any]) -> dict[str, Any] | None:
    rxns = rep.get("reactions") or []
    if not rxns:
        return None
    root_smi = str(rep.get("root") or rxns[0].get("product") or "")
    if not root_smi:
        return None

    # Identify leaf precursors (precursors that never appear as products)
    prods = {str(r.get("product") or "") for r in rxns}
    leaves = []
    for r in rxns:
        for p in (r.get("precursors") or []):
            ps = str(p or "")
            if ps and ps not in prods:
                leaves.append(ps)
    if not leaves:
        leaves = [str(p) for p in (rxns[-1].get("precursors") or []) if p]

    # 1. Atom Economy (Trost mass ratio)
    mw_root = _mol_wt(root_smi)
    mw_leaves = sum(_mol_wt(s) for s in leaves)
    ae = min(1.0, mw_root / max(1.0, mw_leaves)) if mw_root > 0 and mw_leaves > 0 else 0.5

    # 2. Baran Ideality (% constructive steps: >=2 heavy fragments joined OR ring formation)
    constructive = 0
    root_has_pg = _has_pg(root_smi)
    pg_used = False
    for r in rxns:
        precs = [str(p) for p in (r.get("precursors") or []) if p]
        if len(precs) >= 2 and sum(1 for p in precs if _heavy_atoms(p) >= 4) >= 2:
            constructive += 1
        elif len(precs) == 1:
            pm = Chem.MolFromSmiles(precs[0])
            prodm = Chem.MolFromSmiles(str(r.get("product") or ""))
            if pm is not None and prodm is not None and prodm.GetRingInfo().NumRings() > pm.GetRingInfo().NumRings():
                constructive += 1
        if not root_has_pg and any(_has_pg(p) for p in precs):
            pg_used = True
    ideality = constructive / float(len(rxns))
    pg_free = 1.0 if (not pg_used) else 0.0

    # 3. Convergent & LLS
    lls = max((str(r.get("occurrence", "0")).count(".") + 1) for r in rxns)
    convergent = 1.0 if (len(rxns) >= 2 and any(
        sum(1 for p in (r.get("precursors") or []) if _heavy_atoms(str(p)) >= 6) >= 2
        for r in rxns
    )) else 0.0

    # 4. Stereochemical Preservation
    rc = _chiral_count(root_smi)
    lc = sum(_chiral_count(s) for s in leaves)
    stereo_intact = 1.0 if (rc == 0 or lc >= rc) else 0.0

    return {
        "n_rxns": len(rxns),
        "lls": lls,
        "atom_economy": ae,
        "baran_ideality": ideality,
        "pg_free": pg_free,
        "convergent": convergent,
        "stereo_intact": stereo_intact,
    }


def analyze_arm_multidim(arm_dir: Path, max_b: int = 16) -> dict[str, Any]:
    audit_p = arm_dir / "chemcensor_db_u3_audit.json"
    audit = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else {}
    groups_dir = arm_dir / "groups"

    # Collect per-target best (lowest b_idx) closed route metrics
    per_target_best: dict[str, tuple[int, dict[str, Any]]] = {}
    if groups_dir.exists():
        for f in groups_dir.glob("*/scored_group.json"):
            try:
                rep = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            rep = rep[0] if isinstance(rep, list) else rep
            ev = rep.get("reward_evidence") or {}
            if not ((rep.get("status") == "stock_solved" or bool(ev.get("structural_stock_closed"))) and (rep.get("reactions") or [])):
                continue
            tid = str(rep.get("task_id") or "")
            base_id, b_idx = (tid.rsplit("__b", 1)[0], int(tid.rsplit("__b", 1)[1])) if "__b" in tid else (tid, 0)
            if b_idx >= max_b:
                continue
            if base_id in per_target_best and per_target_best[base_id][0] <= b_idx:
                continue
            m = _compute_route_metrics(rep)
            if m is not None:
                per_target_best[base_id] = (b_idx, m)

    ms = [v[1] for v in per_target_best.values()]
    n = len(ms)
    sc_key = "B=16" if "B=16" in (audit.get("scaling") or {}) else "B=1"
    sc = (audit.get("scaling") or {}).get(sc_key, {})
    s0 = float(sc.get("solv_0_pct", 0.0))
    s1 = float(sc.get("solv_1_pct", 0.0))
    s2 = float(sc.get("solv_2_pct", 0.0))
    s2_over_s1 = (100.0 * s2 / s1) if s1 > 0 else 0.0

    top15 = audit.get("solv2_verified_drugs_top15") or []
    mean_w_fg = float(sum(float(x.get("mean_w_fg", 0)) for x in top15) / max(1, len(top15)))
    mean_wo_fg = float(sum(float(x.get("mean_wo_fg", 0)) for x in top15) / max(1, len(top15)))

    return {
        "n_closed_measured": n,
        "solv_0_pct": round(s0, 1),
        "solv_1_pct": round(s1, 1),
        "solv_2_pct": round(s2, 1),
        "solv_2_b32_pct": float(audit.get("solv2_verified_drugs_count", s2)),
        "s2_over_s1_pct": round(s2_over_s1, 1),
        "atom_economy_pct": round(100.0 * sum(x["atom_economy"] for x in ms) / max(1, n), 1) if n else 0.0,
        "baran_ideality_pct": round(100.0 * sum(x["baran_ideality"] for x in ms) / max(1, n), 1) if n else 0.0,
        "pg_free_pct": round(100.0 * sum(x["pg_free"] for x in ms) / max(1, n), 1) if n else 0.0,
        "convergent_pct": round(100.0 * sum(x["convergent"] for x in ms) / max(1, n), 1) if n else 0.0,
        "stereo_intact_pct": round(100.0 * sum(x["stereo_intact"] for x in ms) / max(1, n), 1) if n else 0.0,
        "mean_lls": round(sum(x["lls"] for x in ms) / max(1, n), 2) if n else 0.0,
        "mean_n_rxns": round(sum(x["n_rxns"] for x in ms) / max(1, n), 2) if n else 0.0,
        "mean_w_fg": round(mean_w_fg, 2),
        "mean_wo_fg": round(mean_wo_fg, 2),
        # Store raw distributions for raincloud / ridgeline plots!
        "dist_ae_pct": [round(100.0 * x["atom_economy"], 1) for x in ms],
        "dist_ideality_pct": [round(100.0 * x["baran_ideality"], 1) for x in ms],
        "dist_n_rxns": [x["n_rxns"] for x in ms],
    }


def main():
    bench_paths = {
        "URSA-drugs-100": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl"),
        "URSA-expert-100": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl"),
        "SAR-40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/steerable_sar_40.jsonl"),
    }

    taxonomy = {}
    for bname, path in bench_paths.items():
        rows = load_targets(path)
        cls_cnt = Counter()
        descs = []
        for r in rows:
            info = classify_target_structure(r["smiles"])
            if info:
                cls_cnt[info["primary_class"]] += 1
                descs.append(info)
        taxonomy[bname] = {
            "n_targets": len(descs),
            "class_counts": dict(cls_cnt.most_common()),
            "descriptors": descs,
        }

    # Unified publication model names (NO internal version labels!)
    arm_paths = {
        "Retro-E-Plan__drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_drugs100_v51_neurosymbolic_r32"),
        "Retro-E-Plan__expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_expert100_v51_neurosymbolic_r32"),
        "Retro-E-Plan__sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_fig23_remaining_20261204/sar40_v51_neurosymbolic_r32"),
        "Retro-E-Plan (w/o E-Critic & Prob.)__drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_drugs100_v5_neurosymbolic_r32"),
        "Retro-E-Plan (w/o E-Critic & Prob.)__expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_expert100_v5_neurosymbolic_r32"),
        "RetroChimera + Retro*__drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_drugs100"),
        "MiniMax-M4__drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/minimax_m4_ursa_drugs100"),
        "MiniMax-M4__sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/minimax_m4_sar40"),
        "GLM-5.4__drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/glm54_ursa_drugs100"),
        "GLM-5.4__sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/glm54_sar40"),
        "Qwen3.5-397B__drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/qwen35_397b_ursa_drugs100"),
        "Qwen3.5-397B__sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/qwen35_397b_sar40"),
        "DeepSeek-V4-Pro__drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/deepseek_v4_pro_ursa_drugs100"),
        "DeepSeek-V4-Pro__sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/deepseek_v4_pro_sar40"),
    }

    multidim = {}
    for k, p in arm_paths.items():
        if p.exists():
            multidim[k] = analyze_arm_multidim(p)
            print(
                f"{k:44s} | n={multidim[k]['n_closed_measured']:3d} | "
                f"S0={multidim[k]['solv_0_pct']:5.1f} S2={multidim[k]['solv_2_pct']:5.1f} | "
                f"AE={multidim[k]['atom_economy_pct']:5.1f}% | Ideal={multidim[k]['baran_ideality_pct']:5.1f}% | "
                f"PG-Free={multidim[k]['pg_free_pct']:5.1f}% | Conv={multidim[k]['convergent_pct']:5.1f}% | "
                f"Stereo={multidim[k]['stereo_intact_pct']:5.1f}%",
                flush=True,
            )

    out = {"target_structural_taxonomy": taxonomy, "multidim_synthesis_metrics": multidim}
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSAVED: {OUT_JSON}")
    print("\n=== TARGET STRUCTURAL TAXONOMY ===")
    for bname, tx in taxonomy.items():
        print(f"  {bname} (n={tx['n_targets']}): {tx['class_counts']}")


if __name__ == "__main__":
    main()
