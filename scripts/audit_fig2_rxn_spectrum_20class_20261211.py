#!/usr/bin/env python3
"""Audit 20-Class Fine-Grained Organic Reaction Spectrum across ALL 6 Benchmarks (740 Targets) for Fig 2 Panel i."""
from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
OUT_JSON = ROOT / "outputs/diagnostics/nmi_fig2_rxn_spectrum_20class_20261211.json"

SOURCES = [
    ("ursa",     str(ROOT / "outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated/groups/*/scored_group.json")),
    ("ursa",     str(ROOT / "outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated/groups/*/scored_group.json")),
    ("external", str(ROOT / "outputs/diagnostics/qwen3_8b_v51_fig23_remaining_20261204/sar40_v51_neurosymbolic_r32/groups/*/scored_group.json")),
    ("external", str(ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/paroutes_n5_100_calibrated/groups/*/scored_group.json")),
    ("external", str(ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/retrocast_mkt_cnv160_calibrated/groups/*/scored_group.json")),
    ("external", str(ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/cbyd240_calibrated/groups/*/scored_group.json")),
]

P_AMIDE   = Chem.MolFromSmarts("[CX3](=O)[NX3]")
P_SULFON  = Chem.MolFromSmarts("[SX4](=O)(=O)[NX3]")
P_UREA    = Chem.MolFromSmarts("[NX3][CX3](=O)[NX3]")
P_CARBAM  = Chem.MolFromSmarts("[NX3][CX3](=O)[OX2]")
P_ESTER   = Chem.MolFromSmarts("[CX3](=O)[OX2][#6]")
P_ACID    = Chem.MolFromSmarts("[CX3](=O)[OX2H]")
P_ETHER   = Chem.MolFromSmarts("[#6;!$(C=O)][OX2][#6;!$(C=O)]")
P_ARYL_N  = Chem.MolFromSmarts("c[NX3]")
P_ARYL_O  = Chem.MolFromSmarts("c[OX2][#6]")
P_BIARYL  = Chem.MolFromSmarts("c-c")
P_ALKENE  = Chem.MolFromSmarts("[CX3]=[CX3]")
P_KETONE  = Chem.MolFromSmarts("[#6][CX3](=O)[#6]")
P_ALD     = Chem.MolFromSmarts("[CX3H1](=O)[#6]")
P_ALCOHOL = Chem.MolFromSmarts("[CX4][OX2H]")
P_AMINE   = Chem.MolFromSmarts("[CX4][NX3;H2,H1,H0;!$(NC=O)]")
P_NITRO   = Chem.MolFromSmarts("[$([NX3](=O)=O),$([NX3+](=O)[O-])]")
P_HALIDE  = Chem.MolFromSmarts("[#6][Cl,Br,I]")
P_AR_HAL  = Chem.MolFromSmarts("c[F,Cl,Br,I]")
P_BORON   = Chem.MolFromSmarts("[#5]")
P_MG      = Chem.MolFromSmarts("[Mg,Li,Zn,Cu]")
P_PHOS    = Chem.MolFromSmarts("[#15]")
P_BOC     = Chem.MolFromSmarts("C(C)(C)(C)OC(=O)[NX3]")
P_CBZ     = Chem.MolFromSmarts("c1ccccc1COC(=O)[NX3]")
P_ENONE   = Chem.MolFromSmarts("[CX3]=[CX3][CX3](=O)")
P_NITRILE = Chem.MolFromSmarts("C#N")
P_ALKYNE  = Chem.MolFromSmarts("C#C")


def _c(m, p) -> int:
    return len(m.GetSubstructMatches(p)) if (m is not None and p is not None) else 0


def classify_20(prod_smi: str, prec_smis: list[str]) -> str | None:
    mp = Chem.MolFromSmiles(prod_smi)
    if mp is None:
        return None
    ms = [Chem.MolFromSmiles(s) for s in prec_smis if s]
    ms = [m for m in ms if m is not None]
    if not ms:
        return None

    def d(p):
        return _c(mp, p) - sum(_c(m, p) for m in ms)

    has_b = any(_c(m, P_BORON) > 0 for m in ms)
    has_mg = any(_c(m, P_MG) > 0 for m in ms)
    has_p = any(_c(m, P_PHOS) > 0 for m in ms)
    has_ar_hal = any(_c(m, P_AR_HAL) > 0 for m in ms)
    has_hal = any(_c(m, P_HALIDE) > 0 for m in ms)

    p_rings = mp.GetRingInfo().NumRings()
    r_rings = sum(m.GetRingInfo().NumRings() for m in ms)

    # 1. Cross-couplings & C-C construction
    if has_b and d(P_BIARYL) > 0:
        return "Suzuki-Miyaura"
    if any(_c(m, P_ALKYNE) > 0 for m in ms) and has_ar_hal:
        return "Sonogashira"
    if has_p and d(P_ALKENE) > 0:
        return "Wittig / HWE"
    if has_mg:
        return "Grignard / OrgM."

    # 2. Aryl C-N / C-O
    if has_ar_hal and d(P_ARYL_N) > 0:
        if any(_c(m, P_NITRO) > 0 or "n" in Chem.MolToSmiles(m) for m in ms):
            return "SNAr (C–N/O)"
        return "Buchwald-H."
    if has_ar_hal and d(P_ARYL_O) > 0:
        return "SNAr (C–N/O)"

    # 3. Acylation / Amide / Sulfonamide / Urea / Ester
    if d(P_SULFON) > 0 or d(P_UREA) > 0:
        return "Sulfon./Urea"
    if d(P_AMIDE) > 0:
        return "Amide Coupl."
    if d(P_CARBAM) < 0 or d(P_BOC) < 0 or d(P_CBZ) < 0:
        return "PG Deprot."
    if d(P_CARBAM) > 0:
        return "PG Protect."
    if d(P_ESTER) != 0 or d(P_ACID) != 0:
        return "Ester / Hydrol."

    # 4. Ring constructions
    if p_rings > r_rings:
        if d(P_ALKENE) < 0 or len(ms) >= 2:
            return "Cycloadd. / DA"
        return "Heterocycle"

    # 5. C-N / C-O substitutions & Michael
    if (d(P_ALD) < 0 or d(P_KETONE) < 0) and d(P_AMINE) >= 0 and any(_c(m, P_AMINE) > 0 or _c(m, P_ARYL_N) > 0 for m in ms):
        return "Red. Amin."
    if d(P_ENONE) < 0 and len(ms) >= 2:
        return "Michael Add."
    if d(P_ETHER) > 0:
        return "Williamson"
    if d(P_AMINE) > 0 and has_hal:
        return "N-Alkylation"
    if d(P_ALCOHOL) < 0 and (d(P_AMINE) > 0 or d(P_ETHER) > 0):
        return "Mitsunobu"

    # 6. Redox / FGI
    if d(P_NITRO) < 0:
        return "Nitro Red."
    if d(P_HALIDE) > 0 or d(P_AR_HAL) > 0:
        return "Halogenation"
    if d(P_ALCOHOL) > 0 and (d(P_KETONE) < 0 or d(P_ALD) < 0 or d(P_ESTER) < 0):
        return "Carbonyl Red."
    if (d(P_KETONE) > 0 or d(P_ALD) > 0) and d(P_ALCOHOL) < 0:
        return "Oxidation"
    if d(P_BIARYL) > 0:
        return "Suzuki-Miyaura"
    if d(P_ARYL_N) > 0:
        return "Buchwald-H."
    if d(P_ALKENE) < 0:
        return "Hydrogenat."
    if d(P_NITRILE) != 0:
        return "Nitrile FGI"
    return None


def main():
    tot_all = Counter()
    tot_ursa = Counter()
    tot_ext = Counter()
    n_files = 0
    n_rxns_total = 0

    for bucket, pat in SOURCES:
        files = glob.glob(pat)
        n_files += len(files)
        for fp in files:
            try:
                obj = json.loads(Path(fp).read_text(encoding="utf-8"))
            except Exception:
                continue
            objs = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
            for rec in objs:
                if not isinstance(rec, dict):
                    continue
                for r in rec.get("reactions") or []:
                    if not isinstance(r, dict):
                        continue
                    p = str(r.get("product") or "")
                    precs = [str(x) for x in (r.get("precursors") or []) if x]
                    if not p or not precs:
                        continue
                    n_rxns_total += 1
                    cls = classify_20(p, precs)
                    if cls:
                        tot_all[cls] += 1
                        if bucket == "ursa":
                            tot_ursa[cls] += 1
                        else:
                            tot_ext[cls] += 1

    ordered = tot_all.most_common(20)
    out = {
        "n_route_files": n_files,
        "n_total_reactions_scanned": n_rxns_total,
        "n_classified_reactions": sum(tot_all.values()),
        "top20_classes": [
            {
                "name": name,
                "total": int(cnt),
                "ursa": int(tot_ursa.get(name, 0)),
                "external": int(tot_ext.get(name, 0)),
            }
            for name, cnt in ordered
        ],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED 20-CLASS REACTION SPECTRUM: {OUT_JSON}")
    print(f"  Scanned {n_rxns_total:,} reactions across {n_files:,} routes; classified {sum(tot_all.values()):,} into {len(ordered)} classes:")
    for item in out["top20_classes"]:
        print(f"    {item['name']:18s}: total={item['total']:5d} (URSA={item['ursa']:4d}, Ext={item['external']:5d})")


if __name__ == "__main__":
    main()
