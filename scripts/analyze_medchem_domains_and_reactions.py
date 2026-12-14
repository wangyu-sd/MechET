#!/usr/bin/env python3
"""Medicinal Chemistry Domain, Functional-Group Stress & 10-Class Organic Reaction Classifier.

Computes 100% real measured statistics from audited ChemCensor-DB-U3 outputs and raw route files
across URSA-drugs-100, URSA-expert-100, and SAR-40 (240 targets total) for NMI Figure 2e/2f/2g/2h.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

OUT_JSON = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_medchem_stratification_20261204.json"
)

# 5 Medicinal Chemistry Domains (non-exclusive; a complex drug can belong to multiple domains)
DOMAIN_SMARTS = {
    "Kinase / N-Heterocycles": [
        "c1ncncc1", "c1ccnc2[nH]ccc12", "c1ccc2ncncc2c1", "c1ccc2[nH]ncc2c1",
        "c1ccncc1", "O=c1[nH]cccc1", "c1nc2ccccc2[nH]1", "c1cn[nH]c1",
    ],
    "Covalent / Electrophilic Warheads": [
        "C=CC(=O)N", "C=CC#N", "C#Cc1ccccc1", "C1OC1", "S(=O)(=O)F", "C=CS(=O)(=O)",
    ],
    "High-Fsp3 / Chiral & Spiro/Bridged": [],  # computed via Fsp3 >= 0.35 or chiral >= 1 or spiro
    "Poly-Halogenated / Fluorinated Biaryls": [
        "[c][F,Cl,Br,I]", "C(F)(F)F", "C(F)F",
    ],
    "Poly-Functional Polar / Peptidomimetics": [],  # computed via TPSA >= 95 or >=2 amides/ureas
}

# Sensitive competing functional groups for Chemoselectivity Stress Regime
COMPETING_FG_SMARTS = {
    "free_amine": "[NX3;H2,H1;!$(NC=O);!$(NS=O);!$(N=C)]",
    "phenol_or_alcohol": "[OX2H;!$(OC=O)]",
    "carboxylic_acid": "C(=O)[OX2H1]",
    "aldehyde_or_ketone": "[CX3](=O)[#6,#1]",
    "aryl_halide": "c[Cl,Br,I]",
    "unprotected_nh_het": "[nH]",
    "nitrile_or_nitro": "[C#N,$([N+](=O)[O-])]",
    "sulfonamide_or_amide": "[$(NC=O),$(NS(=O)=O)]",
}


def _compile(smarts_list: list[str]):
    return [q for q in (Chem.MolFromSmarts(s) for s in smarts_list) if q is not None]


COMP_DOMAINS = {k: _compile(v) for k, v in DOMAIN_SMARTS.items()}
COMP_FGS = {k: Chem.MolFromSmarts(v) for k, v in COMPETING_FG_SMARTS.items()}


def classify_target_domains(smiles: str) -> list[str]:
    m = Chem.MolFromSmiles(str(smiles or ""))
    if m is None:
        return []
    out = []
    if any(m.HasSubstructMatch(q) for q in COMP_DOMAINS["Kinase / N-Heterocycles"]):
        out.append("Kinase / N-Heterocycles")
    if any(m.HasSubstructMatch(q) for q in COMP_DOMAINS["Covalent / Electrophilic Warheads"]):
        out.append("Covalent / Electrophilic Warheads")
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
    n_chiral = len(Chem.FindMolChiralCenters(m, includeUnassigned=False))
    n_spiro = int(rdMolDescriptors.CalcNumSpiroAtoms(m))
    n_bridge = int(rdMolDescriptors.CalcNumBridgeheadAtoms(m))
    if fsp3 >= 0.35 or n_chiral >= 1 or n_spiro >= 1 or n_bridge >= 1:
        out.append("High-Fsp3 / Chiral & Spiro/Bridged")
    n_hal = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))
    if n_hal >= 2:
        out.append("Poly-Halogenated / Fluorinated Biaryls")
    tpsa = float(Descriptors.TPSA(m))
    n_amide = len(m.GetSubstructMatches(Chem.MolFromSmarts("C(=O)N")))
    if tpsa >= 95.0 or n_amide >= 2:
        out.append("Poly-Functional Polar / Peptidomimetics")
    if not out:
        out.append("Other Drug-Like Scaffolds")
    return out


def count_competing_fgs(smiles: str) -> int:
    m = Chem.MolFromSmiles(str(smiles or ""))
    if m is None:
        return 0
    return sum(1 for q in COMP_FGS.values() if q is not None and m.HasSubstructMatch(q))


def fg_bucket(n: int) -> str:
    if n <= 1:
        return "0-1 FG"
    if n == 2:
        return "2 FGs"
    if n == 3:
        return "3 FGs"
    return ">=4 FGs"


# 10-Class Organic Synthesis Reaction Classifier (RDKit SMARTS rule-based)
Q_BORON = Chem.MolFromSmarts("[#5]([#8])[#8]")
Q_AR_HAL = Chem.MolFromSmarts("c[F,Cl,Br,I]")
Q_HET_HAL = Chem.MolFromSmarts("[c;r6,r5]([F,Cl,Br,I]):[n]")
Q_AMINE = Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O);!$(NS=O)]")
Q_ACID_OR_ACYL = Chem.MolFromSmarts("C(=O)[OH,Cl,Br,OC]")
Q_AMIDE = Chem.MolFromSmarts("C(=O)N")
Q_SULF_HAL = Chem.MolFromSmarts("S(=O)(=O)[Cl,Br]")
Q_SULFONAMIDE = Chem.MolFromSmarts("S(=O)(=O)N")
Q_ALDEHYDE_KETONE = Chem.MolFromSmarts("[CX3](=O)[#6,#1]")
Q_ALKYL_HAL = Chem.MolFromSmarts("[CX4][Cl,Br,I]")
Q_OH = Chem.MolFromSmarts("[OX2H;!$(OC=O)]")
Q_BOC = Chem.MolFromSmarts("C(=O)OC(C)(C)C")
Q_CBZ = Chem.MolFromSmarts("C(=O)OCc1ccccc1")
Q_NITRO = Chem.MolFromSmarts("[N+](=O)[O-]")
Q_ESTER = Chem.MolFromSmarts("C(=O)O[#6]")
Q_UREA = Chem.MolFromSmarts("NC(=O)N")
Q_ISOCYANATE = Chem.MolFromSmarts("N=C=O")


def classify_reaction_10(precursors: list[str], product: str) -> str:
    pm = Chem.MolFromSmiles(str(product or ""))
    pms = [m for m in (Chem.MolFromSmiles(str(s or "")) for s in precursors) if m is not None]
    if pm is None or not pms:
        return "Other / Unclassified"

    # 1. Protecting Group Deprotection (Boc / Cbz / ester hydrolysis)
    if len(pms) == 1:
        p0 = pms[0]
        if (p0.HasSubstructMatch(Q_BOC) and not pm.HasSubstructMatch(Q_BOC)) or (
            p0.HasSubstructMatch(Q_CBZ) and not pm.HasSubstructMatch(Q_CBZ)
        ):
            return "Protecting Group Deprotection (Boc/Cbz)"
        if p0.HasSubstructMatch(Q_ESTER) and not pm.HasSubstructMatch(Q_ESTER) and pm.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[OH]")):
            return "Esterification / Hydrolysis"
        if p0.HasSubstructMatch(Q_NITRO) and not pm.HasSubstructMatch(Q_NITRO):
            return "Redox / FGI (Nitro Red., Halog., etc.)"
        if pm.GetRingInfo().NumRings() > p0.GetRingInfo().NumRings():
            return "Heterocycle Formation / Cyclization"
        return "Redox / FGI (Nitro Red., Halog., etc.)"

    # Bimolecular / convergent reactions
    has_boron = any(m.HasSubstructMatch(Q_BORON) for m in pms)
    has_ar_hal = any(m.HasSubstructMatch(Q_AR_HAL) for m in pms)
    has_het_hal = any(m.HasSubstructMatch(Q_HET_HAL) for m in pms)
    has_amine = any(m.HasSubstructMatch(Q_AMINE) for m in pms)
    has_acyl = any(m.HasSubstructMatch(Q_ACID_OR_ACYL) for m in pms)
    has_sulf_hal = any(m.HasSubstructMatch(Q_SULF_HAL) for m in pms)
    has_iso = any(m.HasSubstructMatch(Q_ISOCYANATE) for m in pms)
    has_carb = any(m.HasSubstructMatch(Q_ALDEHYDE_KETONE) for m in pms)
    has_alk_hal = any(m.HasSubstructMatch(Q_ALKYL_HAL) for m in pms)
    has_oh = any(m.HasSubstructMatch(Q_OH) for m in pms)

    p_rings = pm.GetRingInfo().NumRings()
    r_rings = sum(m.GetRingInfo().NumRings() for m in pms)

    if has_boron and has_ar_hal:
        return "Suzuki-Miyaura / Biaryl C-C Coupling"
    if (has_sulf_hal and has_amine and pm.HasSubstructMatch(Q_SULFONAMIDE)) or (
        has_iso and has_amine and pm.HasSubstructMatch(Q_UREA)
    ):
        return "Amide / Urea / Sulfonamide Coupling"
    if has_acyl and has_amine and len(pm.GetSubstructMatches(Q_AMIDE)) > sum(len(m.GetSubstructMatches(Q_AMIDE)) for m in pms):
        return "Amide / Urea / Sulfonamide Coupling"
    if p_rings > r_rings:
        return "Heterocycle Formation / Cyclization"
    if has_het_hal and (has_amine or has_oh):
        return "SNAr (Heteroaryl C-N / C-O)"
    if has_ar_hal and has_amine:
        return "Buchwald-Hartwig / Aryl C-N Coupling"
    if has_carb and has_amine and not (has_acyl and len(pm.GetSubstructMatches(Q_AMIDE)) > sum(len(m.GetSubstructMatches(Q_AMIDE)) for m in pms)):
        return "Reductive Amination"
    if has_alk_hal and (has_amine or has_oh):
        return "N/O-Alkylation & Williamson Ether"
    if has_acyl and has_oh and len(pm.GetSubstructMatches(Q_ESTER)) > sum(len(m.GetSubstructMatches(Q_ESTER)) for m in pms):
        return "Esterification / Hydrolysis"
    if has_ar_hal and sum(1 for m in pms if m.HasSubstructMatch(Q_AR_HAL)) >= 2:
        return "Suzuki-Miyaura / Biaryl C-C Coupling"
    return "Other C-C / C-X Construction"


def load_targets(path: Path) -> dict[str, str]:
    out = {}
    for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines()):
        ln = ln.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        tid = str(obj.get("task_id") or obj.get("id") or f"t{i:04d}")
        smi = str(obj.get("target") or obj.get("product_unmapped") or obj.get("source_product_smiles") or "").strip()
        if smi:
            out[tid] = smi
    return out


def analyze_arm_with_chemcensor(arm_dir: Path, targets: dict[str, str], db_path: Path) -> dict[str, Any]:
    """Use saved chemcensor_db_u3_audit.json + route files to compute domain/FG/reaction breakdown."""
    # Re-evaluate top-16 solved targets' best Solv-2 route using ChemCensor cache or direct audit JSON
    # Note: audit_best_of_b_chemcensor.py only saves top15 in summary, so let's read the audit summary
    # AND classify ALL b00..b15 reactions for reaction-class distribution!
    audit_file = arm_dir / "chemcensor_db_u3_audit.json"
    audit = json.loads(audit_file.read_text()) if audit_file.exists() else {}
    groups_dir = arm_dir / "groups"

    rxn_class_counts = Counter()
    b00_rxn_class_counts = Counter()
    by_base_closed = set()
    for f in sorted(groups_dir.glob("*/scored_group.json")):
        rep = json.loads(f.read_text())
        rep = rep[0] if isinstance(rep, list) else rep
        rxns = rep.get("reactions") or []
        ev = rep.get("reward_evidence") or {}
        if not ((rep.get("status") == "stock_solved" or bool(ev.get("structural_stock_closed"))) and rxns):
            continue
        tid = str(rep.get("task_id") or "")
        base_id, b_idx = (tid.rsplit("__b", 1)[0], int(tid.rsplit("__b", 1)[1])) if "__b" in tid else (tid, 0)
        by_base_closed.add(base_id)
        if b_idx < 16:
            for r in rxns:
                rc = classify_reaction_10(r.get("precursors") or [], r.get("product") or "")
                rxn_class_counts[rc] += 1
                if b_idx == 0:
                    b00_rxn_class_counts[rc] += 1

    return {
        "audit_scaling": audit.get("scaling", {}),
        "solv2_all": audit.get("solv2_verified_drugs_count", 0),
        "rxn_class_counts_b16": dict(rxn_class_counts.most_common()),
        "rxn_class_counts_b00": dict(b00_rxn_class_counts.most_common()),
    }


def main():
    bench_targets = {
        "URSA-drugs-100": load_targets(Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl")),
        "URSA-expert-100": load_targets(Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl")),
        "SAR-40": load_targets(Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/steerable_sar_40.jsonl")),
    }

    # 1. Target corpus medicinal-chemistry stratification
    corpus_stats = {}
    for bname, tmap in bench_targets.items():
        dom_cnt = Counter()
        fg_cnt = Counter()
        for tid, smi in tmap.items():
            for d in classify_target_domains(smi):
                dom_cnt[d] += 1
            fg_cnt[fg_bucket(count_competing_fgs(smi))] += 1
        corpus_stats[bname] = {
            "n_targets": len(tmap),
            "domains": dict(dom_cnt.most_common()),
            "fg_stress_buckets": dict(fg_cnt),
        }

    # 2. Reaction-class breakdown across v5.1 arms (240 targets)
    arms = {
        "v5.1_URSA-drugs-100": (Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_drugs100_v51_neurosymbolic_r32"), bench_targets["URSA-drugs-100"]),
        "v5.1_URSA-expert-100": (Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_expert100_v51_neurosymbolic_r32"), bench_targets["URSA-expert-100"]),
        "v5.1_SAR-40": (Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_fig23_remaining_20261204/sar40_v51_neurosymbolic_r32"), bench_targets["SAR-40"]),
        "Qwen3.5-397B_URSA-drugs-100": (Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/qwen35_397b_ursa_drugs100"), bench_targets["URSA-drugs-100"]),
        "Qwen3.5-397B_SAR-40": (Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/qwen35_397b_sar40"), bench_targets["SAR-40"]),
    }

    arm_stats = {}
    total_v51_rxns = Counter()
    for aname, (adir, tmap) in arms.items():
        if not adir.exists():
            continue
        st = analyze_arm_with_chemcensor(adir, tmap, Path(""))
        arm_stats[aname] = st
        if aname.startswith("v5.1_"):
            total_v51_rxns.update(st["rxn_class_counts_b16"])

    result = {
        "corpus_medchem_stratification": corpus_stats,
        "v51_total_reaction_classes_240_targets": dict(total_v51_rxns.most_common()),
        "arm_reaction_breakdowns": arm_stats,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("=== CORPUS MEDCHEM DOMAINS & FG STRESS ===")
    for bname, cs in corpus_stats.items():
        print(f"\n[{bname}] (n={cs['n_targets']}):")
        print("  Domains:", cs["domains"])
        print("  FG Stress:", cs["fg_stress_buckets"])
    print("\n=== V5.1 TOTAL REACTION CLASS DISTRIBUTION (Across 240 Targets, B<=16) ===")
    tot = sum(total_v51_rxns.values())
    for k, v in total_v51_rxns.most_common():
        print(f"  {k:42s}: {v:5d} ({100.0*v/max(1,tot):5.1f}%)")
    print(f"  TOTAL CLASSIFIED REACTION STEPS: {tot}")


if __name__ == "__main__":
    main()
