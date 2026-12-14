#!/usr/bin/env python3
"""Parallel GFN2-xTB quantum electronic-structure grounding for Figure 4 v5.

Evaluates ~200+ real policy reactions (Flagged by our 8B-evolved symbolic AST vs Passed Solv-2)
using GFN2-xTB (`--gfn 2 --vfukui`) on RDKit ETKDGv3/MMFF94 3D geometries to quantify:
  - Competing-site Fukui reactivity mismatch (sum of top-3 competing f+/f- indices)
  - Frontier HOMO-LUMO gap (eV)
  - Reaction electronic energy (kcal/mol)
and runs Mann-Whitney U + Cohen's d statistical tests.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.stats import mannwhitneyu

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics"
IN_SAMPLE = DIAG / "nmi_fig4_v5_xtb_sample_20261213.json"
OUT_JSON = DIAG / "nmi_fig4_v5_xtb_quantum_20261213.json"
SCRATCH = ROOT / "outputs/shared_host_storage/tmp_fig4_v5_xtb"
XTB_BIN = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/qm_xtb_env/bin/xtb"
HARTREE_TO_KCAL = 627.509474


def smi_to_xyz(smi: str) -> tuple[str | None, int, int]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, 0, 0
    chrg = int(Chem.GetFormalCharge(m))
    m_h = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.maxIterations = 25
    rc = AllChem.EmbedMolecule(m_h, params)
    if rc != 0:
        rc = AllChem.EmbedMolecule(m_h, AllChem.ETKDGv2())
        if rc != 0:
            return None, chrg, 0
    try:
        AllChem.MMFFOptimizeMolecule(m_h, maxIters=120)
    except Exception:
        pass
    conf = m_h.GetConformer()
    n_at = m_h.GetNumAtoms()
    lines = [str(n_at), smi[:80]]
    for i in range(n_at):
        at = m_h.GetAtomWithIdx(i)
        pos = conf.GetAtomPosition(i)
        lines.append(f"{at.GetSymbol():2s} {pos.x:12.6f} {pos.y:12.6f} {pos.z:12.6f}")
    return "\n".join(lines) + "\n", chrg, m.GetNumHeavyAtoms()


def run_xtb_single(smi: str, workdir: Path) -> dict[str, Any] | None:
    xyz, chrg, n_heavy = smi_to_xyz(smi)
    if xyz is None:
        return None
    workdir.mkdir(parents=True, exist_ok=True)
    xyz_p = workdir / "mol.xyz"
    xyz_p.write_text(xyz, encoding="utf-8")
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    try:
        proc = subprocess.run(
            [XTB_BIN, str(xyz_p), "--gfn", "2", "--chrg", str(chrg), "--vfukui"],
            cwd=str(workdir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=25,
        )
    except Exception:
        return None
    txt = proc.stdout or ""
    e_m = re.search(r"TOTAL ENERGY\s+([-+]?\d+\.\d+)", txt)
    g_m = re.search(r"HOMO-LUMO GAP\s+([-+]?\d+\.\d+)", txt)
    if not e_m or not g_m:
        return None
    energy_ha = float(e_m.group(1))
    gap_ev = float(g_m.group(1))

    # Parse condensed Fukui table (f(+) electrophilicity, f(-) nucleophilicity)
    f_plus, f_minus = [], []
    in_fukui = False
    for ln in txt.splitlines():
        if "f(+)" in ln and "f(-)" in ln:
            in_fukui = True
            continue
        if in_fukui:
            parts = ln.split()
            if len(parts) >= 5 and parts[0].rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz").isdigit():
                try:
                    el = re.sub(r"^\d+", "", parts[0])
                    if el != "H":
                        f_plus.append(abs(float(parts[1])))
                        f_minus.append(abs(float(parts[2])))
                except Exception:
                    pass
            elif len(f_plus) > 0 and (not parts or parts[0].startswith("-")):
                break

    f_plus_sorted = sorted(f_plus, reverse=True)
    f_minus_sorted = sorted(f_minus, reverse=True)
    # Competing-site reactivity = sum of 2nd+3rd+4th strongest reactive sites (non-local competition!)
    comp_fplus = sum(f_plus_sorted[1:4]) if len(f_plus_sorted) >= 2 else 0.0
    comp_fminus = sum(f_minus_sorted[1:4]) if len(f_minus_sorted) >= 2 else 0.0
    max_f_ambiphilic = (f_plus_sorted[0] if f_plus_sorted else 0.0) + (f_minus_sorted[0] if f_minus_sorted else 0.0)
    return {
        "energy_ha": energy_ha,
        "gap_ev": gap_ev,
        "comp_fukui": round(comp_fplus + comp_fminus, 4),
        "max_ambiphilic": round(max_f_ambiphilic, 4),
        "n_heavy": n_heavy,
    }


def eval_reaction_job(args: tuple[int, str, dict[str, Any]]) -> dict[str, Any] | None:
    idx, label, rec = args
    wdir = SCRATCH / f"{label}_{idx:04d}"
    try:
        prod_res = run_xtb_single(rec["product"], wdir / "prod")
        if prod_res is None:
            return None
        prec_gaps, prec_fukuis = [], []
        e_precs = 0.0
        for pi, psmi in enumerate(rec["precursors"][:3]):
            pres = run_xtb_single(psmi, wdir / f"prec_{pi}")
            if pres is None:
                continue
            e_precs += pres["energy_ha"]
            prec_gaps.append(pres["gap_ev"])
            prec_fukuis.append(pres["comp_fukui"])
        if not prec_gaps:
            return None
        return {
            "label": label,
            "rxn_smiles": rec["rxn_smiles"],
            "model": rec.get("model"),
            "pen": rec.get("pen", 0.0),
            "min_prec_gap_ev": round(min(prec_gaps), 4),
            "prod_gap_ev": round(prod_res["gap_ev"], 4),
            "max_comp_fukui": round(max(prec_fukuis + [prod_res["comp_fukui"]]), 4),
            "sum_comp_fukui": round(sum(prec_fukuis) + prod_res["comp_fukui"], 4),
            "delta_e_kcal": round((prod_res["energy_ha"] - e_precs) * HARTREE_TO_KCAL, 2),
        }
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    samp = json.loads(IN_SAMPLE.read_text(encoding="utf-8"))
    flagged = samp.get("flagged") or []
    passed = samp.get("passed") or []
    jobs = [(i, "flagged", r) for i, r in enumerate(flagged[:120])] + [(i, "passed", r) for i, r in enumerate(passed[:120])]
    print(f"Running parallel GFN2-xTB (--gfn 2 --vfukui) on {len(jobs)} real reactions...")

    res_flagged, res_passed = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as pool:
        for out in pool.map(eval_reaction_job, jobs):
            if out is None:
                continue
            if out["label"] == "flagged":
                res_flagged.append(out)
            else:
                res_passed.append(out)

    def _stats(key: str):
        a = np.array([x[key] for x in res_flagged], dtype=float)
        b = np.array([x[key] for x in res_passed], dtype=float)
        if len(a) < 5 or len(b) < 5:
            return {}
        u_stat, p_val = mannwhitneyu(a, b, alternative="two-sided")
        pooled = math.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(1, len(a) + len(b) - 2))
        d = (np.mean(a) - np.mean(b)) / max(1e-9, pooled)
        return {
            "flagged_mean": round(float(np.mean(a)), 4),
            "flagged_median": round(float(np.median(a)), 4),
            "passed_mean": round(float(np.mean(b)), 4),
            "passed_median": round(float(np.median(b)), 4),
            "mwu_p": float(p_val),
            "cohens_d": round(float(d), 3),
        }

    summary = {
        "n_flagged": len(res_flagged),
        "n_passed": len(res_passed),
        "stats_min_prec_gap_ev": _stats("min_prec_gap_ev"),
        "stats_sum_comp_fukui": _stats("sum_comp_fukui"),
        "stats_max_comp_fukui": _stats("max_comp_fukui"),
        "flagged": res_flagged,
        "passed": res_passed,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"DONE GFN2-xTB: n_flagged={len(res_flagged)}, n_passed={len(res_passed)}")
    print("  min_prec_gap_ev:", summary["stats_min_prec_gap_ev"])
    print("  sum_comp_fukui:", summary["stats_sum_comp_fukui"])
    print("  max_comp_fukui:", summary["stats_max_comp_fukui"])


if __name__ == "__main__":
    main()
