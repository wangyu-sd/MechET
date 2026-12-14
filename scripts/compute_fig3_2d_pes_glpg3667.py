#!/usr/bin/env python3
"""Compute a REAL 7x7 2D GFN2-xTB Potential Energy Surface for GLPG3667 SNAr:
  r1 = forming O...C(aryl) distance [3.10 -> 1.45 A]
  r2 = breaking C(aryl)...Cl distance [1.72 -> 3.00 A]
Uses Ceph scratch directory (zero /tmp usage) and saves exact measured kcal/mol grid to JSON.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

XTB_BIN = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/qm_xtb_env/bin/xtb"
SCRATCH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/scratch/xtb_2d_pes_glpg3667")
OUT_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_2d_pes_glpg3667_20261207.json")
HARTREE_TO_KCAL = 627.509474

MOL1_SMI = "Cc1cc(C#N)ncc1[O-]"
MOL2_SMI = "Cn1cnc2c(N)cc(Cl)nc21"


def build_complex(r_oc: float, r_ccl: float) -> tuple[list[str], np.ndarray]:
    m1 = Chem.AddHs(Chem.MolFromSmiles(MOL1_SMI))
    m2 = Chem.AddHs(Chem.MolFromSmiles(MOL2_SMI))
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    AllChem.EmbedMolecule(m1, p)
    AllChem.MMFFOptimizeMolecule(m1)
    AllChem.EmbedMolecule(m2, p)
    AllChem.MMFFOptimizeMolecule(m2)

    c1 = np.array(m1.GetConformer().GetPositions(), dtype=float)
    c2 = np.array(m2.GetConformer().GetPositions(), dtype=float)
    o_idx = next(a.GetIdx() for a in m1.GetAtoms() if a.GetAtomicNum() == 8)
    cl_idx = next(a.GetIdx() for a in m2.GetAtoms() if a.GetAtomicNum() == 17)
    c_idx = m2.GetAtomWithIdx(cl_idx).GetNeighbors()[0].GetIdx()

    # Align C-Cl bond of m2 along +x axis with C at origin
    c2 = c2 - c2[c_idx]
    v_cl = c2[cl_idx]
    v_cl_u = v_cl / (np.linalg.norm(v_cl) + 1e-12)
    # Rotate v_cl_u to +x
    target_x = np.array([1.0, 0.0, 0.0])
    axis = np.cross(v_cl_u, target_x)
    na = np.linalg.norm(axis)
    if na > 1e-8:
        axis /= na
        ang = np.arccos(np.clip(np.dot(v_cl_u, target_x), -1.0, 1.0))
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
        c2 = c2 @ R.T
    # Set C-Cl distance to r_ccl along +x
    c2[cl_idx] = np.array([r_ccl, 0.0, 0.0])

    # Align O-C(ring) of m1 so O is at (-r_oc, 0, 0) and rest of m1 extends toward -x
    c1 = c1 - c1[o_idx]
    nb1 = m1.GetAtomWithIdx(o_idx).GetNeighbors()[0].GetIdx()
    v_oc1 = c1[nb1]
    v_oc1_u = v_oc1 / (np.linalg.norm(v_oc1) + 1e-12)
    target_mx = np.array([-1.0, 0.0, 0.0])
    axis1 = np.cross(v_oc1_u, target_mx)
    na1 = np.linalg.norm(axis1)
    if na1 > 1e-8:
        axis1 /= na1
        ang1 = np.arccos(np.clip(np.dot(v_oc1_u, target_mx), -1.0, 1.0))
        K1 = np.array([[0, -axis1[2], axis1[1]], [axis1[2], 0, -axis1[0]], [-axis1[1], axis1[0], 0]])
        R1 = np.eye(3) + np.sin(ang1) * K1 + (1 - np.cos(ang1)) * (K1 @ K1)
        c1 = c1 @ R1.T
    # Slight Bürgi-Dunitz attack angle (~105 deg from C-Cl axis)
    c1 = c1 + np.array([-r_oc * 0.92, 0.0, r_oc * 0.39])

    syms = [a.GetSymbol() for a in m1.GetAtoms()] + [a.GetSymbol() for a in m2.GetAtoms()]
    coords = np.vstack([c1, c2])
    return syms, coords


def run_xtb_sp(syms: list[str], coords: np.ndarray, workdir: Path) -> float | None:
    workdir.mkdir(parents=True, exist_ok=True)
    xyz = workdir / "complex.xyz"
    lines = [str(len(syms)), "GLPG3667 2D PES point"]
    for s, (x, y, z) in zip(syms, coords):
        lines.append(f"{s:2s} {x:12.6f} {y:12.6f} {z:12.6f}")
    xyz.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    proc = subprocess.run(
        [XTB_BIN, str(xyz), "--gfn", "2", "--chrg", "-1", "--alpb", "dmso"],
        cwd=str(workdir),
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    for ln in proc.stdout.splitlines():
        if "TOTAL ENERGY" in ln:
            parts = ln.split()
            for tok in parts:
                try:
                    val = float(tok)
                    if val < -10.0:
                        return val
                except ValueError:
                    continue
    return None


def main():
    r_oc_grid = [3.10, 2.75, 2.40, 2.10, 1.85, 1.65, 1.45]
    r_ccl_grid = [1.72, 1.90, 2.10, 2.35, 2.60, 2.85, 3.15]
    E = np.full((len(r_oc_grid), len(r_ccl_grid)), np.nan)
    for i, roc in enumerate(r_oc_grid):
        for j, rccl in enumerate(r_ccl_grid):
            syms, coords = build_complex(roc, rccl)
            val = run_xtb_sp(syms, coords, SCRATCH / f"p_{i}_{j}")
            if val is not None:
                E[i, j] = val
    e_ref = float(E[0, 0])
    E_rel = (E - e_ref) * HARTREE_TO_KCAL
    out = {
        "drug": "GLPG3667",
        "method": "GFN2-xTB (ALPB DMSO, charge=-1)",
        "r_oc_grid": r_oc_grid,
        "r_ccl_grid": r_ccl_grid,
        "e_rel_kcal": np.round(E_rel, 2).tolist(),
        "e_ref_hartree": e_ref,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved REAL 7x7 2D GFN2-xTB PES to", OUT_JSON)
    print("Min/Max kcal/mol:", np.nanmin(E_rel), np.nanmax(E_rel))


if __name__ == "__main__":
    main()
