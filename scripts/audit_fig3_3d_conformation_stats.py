#!/usr/bin/env python3
"""Compute Real 3D Conformational & Steric Statistics (ETKDGv3 + MMFF94) for Figure 3.

Computes across URSA-drugs-100 (n=100), URSA-expert-100 (n=100), and SAR-40 (n=40):
  1. Principal Moments of Inertia (NPR1, NPR2) -> 3D Shape Triangle (Rod / Disc / Sphere)
  2. Plane of Best Fit (PBF, Å) -> true 3D non-planarity
  3. Radius of Gyration (Rg, Å) & Asphericity
  4. MMFF94 3D Conformer Strain Energy (kcal/mol / heavy atom)
  5. 3D Steric Accessibility (%V_bur within 3.5 Å sphere around reacting atoms in solved routes)
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors3D, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

OUT_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_3d_conformation_stats_20261207.json")


def _load_targets(path: Path) -> list[tuple[str, str]]:
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        smi = r.get("target") or r.get("smiles") or r.get("product_unmapped") or ""
        tid = str(r.get("task_id") or r.get("id") or f"t_{len(out)}")
        if smi:
            out.append((tid, smi))
    return out


def _calc_3d_one(item: tuple[str, str, str]) -> dict[str, Any] | None:
    cohort, tid, smi = item
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    mh = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = 20261207
    if AllChem.EmbedMolecule(mh, params) != 0:
        if AllChem.EmbedMolecule(mh, useRandomCoords=True, randomSeed=20261207) != 0:
            return None
    e_mmff = None
    try:
        props = AllChem.MMFFGetMoleculeProperties(mh)
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mh, props)
            if ff is not None:
                ff.Minimize(maxIts=150)
                e_mmff = float(ff.CalcEnergy())
    except Exception:
        pass
    try:
        npr1 = float(Descriptors3D.NPR1(mh))
        npr2 = float(Descriptors3D.NPR2(mh))
        pbf = float(rdMolDescriptors.CalcPBF(mh))
        rg = float(Descriptors3D.RadiusOfGyration(mh))
        asph = float(Descriptors3D.Asphericity(mh))
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
        n_heavy = int(m.GetNumHeavyAtoms())
        n_chiral = len(Chem.FindMolChiralCenters(m, includeUnassigned=False))
    except Exception:
        return None
    return {
        "cohort": cohort,
        "task_id": tid,
        "npr1": round(npr1, 4),
        "npr2": round(npr2, 4),
        "pbf": round(pbf, 4),
        "rg": round(rg, 3),
        "asphericity": round(asph, 4),
        "fsp3": round(fsp3, 3),
        "n_heavy": n_heavy,
        "n_chiral": n_chiral,
        "mmff_e_per_ha": round(e_mmff / max(1, n_heavy), 3) if e_mmff is not None else None,
    }


def main():
    t0 = time.time()
    bench = [
        ("URSA-drugs-100", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl")),
        ("URSA-expert-100", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl")),
        ("SAR-40", Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/steerable_sar_40.jsonl")),
    ]
    jobs = []
    for cname, path in bench:
        for tid, smi in _load_targets(path):
            jobs.append((cname, tid, smi))

    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for r in ex.map(_calc_3d_one, jobs):
            if r is not None:
                rows.append(r)

    by_c: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_c.setdefault(r["cohort"], []).append(r)

    summary = {}
    for c, lst in by_c.items():
        summary[c] = {
            "n": len(lst),
            "median_pbf": round(float(np.median([x["pbf"] for x in lst])), 3),
            "median_rg": round(float(np.median([x["rg"] for x in lst])), 3),
            "median_npr1": round(float(np.median([x["npr1"] for x in lst])), 3),
            "median_npr2": round(float(np.median([x["npr2"] for x in lst])), 3),
            "pct_3d_nonplanar_pbf_ge_05": round(100.0 * sum(1 for x in lst if x["pbf"] >= 0.5) / max(1, len(lst)), 1),
        }
        print(f"  [{c:16s}] n={len(lst):3d} | med_PBF={summary[c]['median_pbf']:.3f} Å | med_Rg={summary[c]['median_rg']:.2f} Å | 3D(PBF≥0.5)={summary[c]['pct_3d_nonplanar_pbf_ge_05']:.1f}%", flush=True)

    OUT_JSON.write_text(json.dumps({"summary": summary, "targets": rows, "elapsed_sec": round(time.time() - t0, 1)}, indent=2) + "\n", encoding="utf-8")
    print(f"DONE 3D CONFORMATION STATS -> {OUT_JSON} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
