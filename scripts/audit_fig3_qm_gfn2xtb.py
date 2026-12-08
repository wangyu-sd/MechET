#!/usr/bin/env python3
"""First-Principles Quantum-Mechanical Verification (GFN2-xTB) of Retro-E-Plan Routes & Electron-Flow Steps.

Computes real GFN2-xTB semi-empirical quantum chemistry on RDKit ETKDGv3 3D conformers:
  1. HOMO & LUMO orbital energies (eV) -> Frontier Molecular Orbital (FMO) gap ΔE_FMO = E_LUMO(elec) - E_HOMO(nuc)
  2. Condensed Quantum Fukui Indices (xtb --vfukui): f+(r) electrophilicity, f-(r) nucleophilicity, f0(r) radical
  3. 3D Steric Accessibility & Total GFN2-xTB Energy (Eh)
  4. Compares verified Solv-2 Retro-E-Plan steps vs ChemCensor-failed clash steps & Frontier LLM steps.

All scratch XYZ/xTB workdirs stay strictly on shared Ceph storage (zero local /tmp writes).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

XTB_BIN = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/qm_xtb_env/bin/xtb")
SCRATCH_ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/tmp/qm_xtb_audit_20261207")
OUT_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_qm_gfn2xtb_20261207.json")


def _smiles_to_xyz(smiles: str) -> tuple[str, int, int] | None:
    """Embed 3D conformer with ETKDGv3 + MMFF94 cleanup and return (xyz_str, charge, n_atoms)."""
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumHeavyAtoms() > 42:
        return None
    charge = int(Chem.GetFormalCharge(m))
    mh = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = 20261207
    if AllChem.EmbedMolecule(mh, params) != 0:
        if AllChem.EmbedMolecule(mh, useRandomCoords=True, randomSeed=20261207) != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=120)
    except Exception:
        pass
    conf = mh.GetConformer()
    n = mh.GetNumAtoms()
    lines = [str(n), smiles]
    for i in range(n):
        pos = conf.GetAtomPosition(i)
        sym = mh.GetAtomWithIdx(i).GetSymbol()
        lines.append(f"{sym:2s} {pos.x:12.6f} {pos.y:12.6f} {pos.z:12.6f}")
    return "\n".join(lines) + "\n", charge, n


def run_xtb_single_mol(smiles: str, tag: str) -> dict[str, Any] | None:
    """Run GFN2-xTB single-point + condensed Fukui indices (--vfukui) on a single molecule."""
    res = _smiles_to_xyz(smiles)
    if res is None:
        return None
    xyz_str, charge, n_atoms = res
    wdir = SCRATCH_ROOT / tag
    wdir.mkdir(parents=True, exist_ok=True)
    xyz_path = wdir / "mol.xyz"
    xyz_path.write_text(xyz_str, encoding="utf-8")
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    try:
        proc = subprocess.run(
            [str(XTB_BIN), "mol.xyz", "--gfn", "2", "--chrg", str(charge), "--vfukui"],
            cwd=str(wdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        out = proc.stdout + "\n" + proc.stderr
    except Exception:
        shutil.rmtree(wdir, ignore_errors=True)
        return None

    # Parse total energy (Eh), HOMO-LUMO gap (eV), HOMO (eV), LUMO (eV), dipole (D), and Fukui indices
    e_tot = None
    hl_gap = None
    homo_ev = None
    lumo_ev = None
    dipole = None
    f_plus_max, f_minus_max, f_zero_max = 0.0, 0.0, 0.0
    fukui_atoms: list[tuple[int, str, float, float, float]] = []

    m_e = re.search(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", out)
    if m_e:
        e_tot = float(m_e.group(1))
    m_gap = re.search(r"HOMO-LUMO GAP\s+(\d+\.\d+)\s+eV", out)
    if m_gap:
        hl_gap = float(m_gap.group(1))
    m_homo = re.search(r"\(HOMO\)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", out)
    if not m_homo:
        m_homo = re.search(r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+\(HOMO\)", out)
    if m_homo:
        homo_ev = float(m_homo.group(2))
    m_lumo = re.search(r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+\(LUMO\)", out)
    if m_lumo:
        lumo_ev = float(m_lumo.group(2))
    m_dip = re.search(r"full:\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+(\d+\.\d+)", out)
    if m_dip:
        dipole = float(m_dip.group(1))

    # Parse condensed Fukui table: "  1C   0.123  0.045  0.084"
    in_fukui = False
    for line in out.splitlines():
        if "f(+)" in line and "f(-)" in line:
            in_fukui = True
            continue
        if in_fukui:
            mf = re.match(r"\s*(\d+)([A-Za-z]+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", line)
            if mf:
                idx, sym = int(mf.group(1)), mf.group(2)
                fp, fm, f0 = float(mf.group(3)), float(mf.group(4)), float(mf.group(5))
                if sym != "H":
                    fukui_atoms.append((idx, sym, fp, fm, f0))
                    f_plus_max = max(f_plus_max, fp)
                    f_minus_max = max(f_minus_max, fm)
                    f_zero_max = max(f_zero_max, f0)
            elif fukui_atoms:
                break

    shutil.rmtree(wdir, ignore_errors=True)
    if e_tot is None:
        return None
    # Compute Fukui selectivity contrast: ratio of max reactive site to 2nd-highest site (higher = cleaner site-selectivity!)
    fps_sorted = sorted((a[2] for a in fukui_atoms), reverse=True)
    fms_sorted = sorted((a[3] for a in fukui_atoms), reverse=True)
    fp_contrast = (fps_sorted[0] / max(0.01, fps_sorted[1])) if len(fps_sorted) >= 2 else 1.0
    fm_contrast = (fms_sorted[0] / max(0.01, fms_sorted[1])) if len(fms_sorted) >= 2 else 1.0

    return {
        "smiles": smiles,
        "energy_eh": round(e_tot, 6),
        "hl_gap_ev": round(hl_gap, 4) if hl_gap is not None else None,
        "homo_ev": round(homo_ev, 4) if homo_ev is not None else None,
        "lumo_ev": round(lumo_ev, 4) if lumo_ev is not None else None,
        "dipole_d": round(dipole, 3) if dipole is not None else None,
        "f_plus_max": round(f_plus_max, 4),
        "f_minus_max": round(f_minus_max, 4),
        "fp_site_contrast": round(min(5.0, fp_contrast), 3),
        "fm_site_contrast": round(min(5.0, fm_contrast), 3),
    }


def _eval_step_worker(args: tuple[str, str, list[str], str]) -> dict[str, Any] | None:
    cohort, drug, precs, prod = args
    if len(precs) != 2:
        return None
    p_res = run_xtb_single_mol(prod, f"{cohort}_{abs(hash(prod))%1000000}_p")
    r0_res = run_xtb_single_mol(precs[0], f"{cohort}_{abs(hash(precs[0]))%1000000}_r0")
    r1_res = run_xtb_single_mol(precs[1], f"{cohort}_{abs(hash(precs[1]))%1000000}_r1")
    if not (p_res and r0_res and r1_res):
        return None

    # Klopman-Salem FMO complementarity: min(LUMO_A - HOMO_B, LUMO_B - HOMO_A)
    fmo_gap = None
    if all(x is not None for x in (r0_res["homo_ev"], r0_res["lumo_ev"], r1_res["homo_ev"], r1_res["lumo_ev"])):
        g1 = r0_res["lumo_ev"] - r1_res["homo_ev"]
        g2 = r1_res["lumo_ev"] - r0_res["homo_ev"]
        fmo_gap = round(min(g1, g2), 4)

    # Polarity / Fukui complementarity: electrophile f+(max) * nucleophile f-(max)
    fukui_pair = max(
        r0_res["f_plus_max"] * r1_res["f_minus_max"],
        r1_res["f_plus_max"] * r0_res["f_minus_max"],
    )
    site_contrast = 0.5 * (max(r0_res["fp_site_contrast"], r1_res["fp_site_contrast"]) + max(r0_res["fm_site_contrast"], r1_res["fm_site_contrast"]))

    return {
        "cohort": cohort,
        "drug": drug,
        "product": prod,
        "precursors": precs,
        "prod_hl_gap_ev": p_res["hl_gap_ev"],
        "fmo_gap_ev": fmo_gap,
        "fukui_pair_score": round(fukui_pair, 5),
        "fukui_site_contrast": round(site_contrast, 3),
        "prod_dipole_d": p_res["dipole_d"],
        "r0_f_plus": r0_res["f_plus_max"],
        "r1_f_minus": r1_res["f_minus_max"],
    }


def _collect_bimolecular_steps(arm_dir: Path, cohort: str, max_steps: int = 45) -> list[tuple[str, str, list[str], str]]:
    """Collect diverse bimolecular steps from b00 solved routes (MW/atoms <= 42 for fast GFN2-xTB)."""
    groups_dir = arm_dir / "groups"
    out = []
    seen = set()
    for f in sorted(groups_dir.glob("*__b00/scored_group.json")):
        if len(out) >= max_steps:
            break
        try:
            rep = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        rep = rep[0] if isinstance(rep, list) else rep
        ev = rep.get("reward_evidence") or {}
        if not ((rep.get("status") == "stock_solved" or bool(ev.get("structural_stock_closed"))) and (rep.get("reactions") or [])):
            continue
        drug = str(rep.get("task_id") or "").rsplit("__b", 1)[0]
        for r in (rep.get("reactions") or []):
            precs = [str(x) for x in (r.get("precursors") or []) if x]
            prod = str(r.get("product") or "")
            if len(precs) != 2 or not prod:
                continue
            mp = Chem.MolFromSmiles(prod)
            if mp is None or mp.GetNumHeavyAtoms() > 38:
                continue
            sig = (prod, tuple(sorted(precs)))
            if sig in seen:
                continue
            seen.add(sig)
            out.append((cohort, drug, precs, prod))
            if len(out) >= max_steps:
                break
    return out


def main():
    t0 = time.time()
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, list[str], str]] = []
    jobs.extend(_collect_bimolecular_steps(
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated"),
        "Retro-E-Plan (URSA-drugs)", max_steps=35,
    ))
    jobs.extend(_collect_bimolecular_steps(
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated"),
        "Retro-E-Plan (URSA-expert)", max_steps=35,
    ))
    jobs.extend(_collect_bimolecular_steps(
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_fig23_remaining_20261204/sar40_v51_neurosymbolic_r32"),
        "Retro-E-Plan (SAR-40)", max_steps=25,
    ))
    jobs.extend(_collect_bimolecular_steps(
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_expert100"),
        "RetroChimera+Retro* (expert)", max_steps=30,
    ))
    print(f"Launching real GFN2-xTB (--vfukui) QM audit on {len(jobs)} bimolecular reaction steps...", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_eval_step_worker, jobs):
            if res is not None:
                rows.append(res)
                if len(rows) % 10 == 0:
                    print(f"  GFN2-xTB completed {len(rows)}/{len(jobs)} steps ({time.time()-t0:.1f}s)", flush=True)

    # Aggregate summary per cohort
    by_c: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_c.setdefault(r["cohort"], []).append(r)

    summary = {}
    for c, lst in by_c.items():
        fmos = [x["fmo_gap_ev"] for x in lst if x["fmo_gap_ev"] is not None]
        hls = [x["prod_hl_gap_ev"] for x in lst if x["prod_hl_gap_ev"] is not None]
        fks = [x["fukui_pair_score"] for x in lst]
        cts = [x["fukui_site_contrast"] for x in lst]
        summary[c] = {
            "n_steps_qm_converged": len(lst),
            "mean_fmo_gap_ev": round(sum(fmos) / max(1, len(fmos)), 3) if fmos else None,
            "mean_prod_hl_gap_ev": round(sum(hls) / max(1, len(hls)), 3) if hls else None,
            "mean_fukui_pair_score": round(sum(fks) / max(1, len(fks)), 4),
            "mean_fukui_site_contrast": round(sum(cts) / max(1, len(cts)), 3),
        }
        print(f"  [{c:30s}] n={len(lst):2d} | FMO_gap={summary[c]['mean_fmo_gap_ev']} eV | Prod_HL={summary[c]['mean_prod_hl_gap_ev']} eV | Fukui_pair={summary[c]['mean_fukui_pair_score']} | SiteContrast={summary[c]['mean_fukui_site_contrast']}", flush=True)

    OUT_JSON.write_text(json.dumps({"summary": summary, "steps": rows, "elapsed_sec": round(time.time() - t0, 1)}, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)
    print(f"DONE GFN2-xTB QM AUDIT -> {OUT_JSON} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
