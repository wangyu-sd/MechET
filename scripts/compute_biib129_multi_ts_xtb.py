#!/usr/bin/env python3
"""Compute real GFN2-xTB (ALPB DMSO) multi-TS reaction progress profiles AND save real
xtb-optimized 3D TS coordinates for the 3 key bond-forming steps of 7-step BIIB129 (b00):
  - Step [0]   (Convergent S_NAr): Chiral cyclobutanol alkoxide + Cl-pyrrolopyrimidine -> BIIB129
  - Step [0.1] (Chemoselective N-Acryloylation): Chiral NH-Me cyclobutanol + Acryloyl-Cl -> Warhead
  - Step [0.6] (N-Alkylation): Pyrazole diester anion + alpha-chloroketone -> Ketopyrazole diester
All scratch strictly on Ceph ($TMPDIR).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

OUT_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_biib129_multi_ts_xtb_20261208.json")
XTB_BIN = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/qm_xtb_env/bin/xtb"
HARTREE_TO_KCAL = 627.509474


def smi_to_mol3d(smi: str, seed: int = 42):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        AllChem.EmbedMolecule(mol, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(mol, maxIters=300)
    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
    syms = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(mol.GetNumAtoms())]
    return mol, coords, syms


def run_xtb_opt(smi: str, chrg: int = 0) -> float:
    _, coords, syms = smi_to_mol3d(smi, seed=42)
    with tempfile.TemporaryDirectory(prefix="xtb_opt_") as td:
        tdp = Path(td)
        lines = [str(len(syms)), smi] + [f"{s:2s} {c[0]:14.8f} {c[1]:14.8f} {c[2]:14.8f}" for s, c in zip(syms, coords)]
        (tdp / "in.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        res = subprocess.run([XTB_BIN, "in.xyz", "--gfn", "2", "--opt", "loose", "--chrg", str(chrg), "--alpb", "dmso"],
                             cwd=td, env=env, capture_output=True, text=True, timeout=180)
        m_e = re.findall(r"TOTAL ENERGY\s+([-\d\.]+)\s+Eh", res.stdout + "\n" + res.stderr)
        return float(m_e[-1])


def run_scan(syms, init_coords, idx1_1based, idx2_1based, r_grid, chrg=0):
    cur = init_coords.copy()
    energies, saved = [], []
    with tempfile.TemporaryDirectory(prefix="xtb_b129_") as td:
        tdp = Path(td)
        for r in r_grid:
            lines = [str(len(syms)), f"r={r:.2f}"] + [f"{s:2s} {c[0]:14.8f} {c[1]:14.8f} {c[2]:14.8f}" for s, c in zip(syms, cur)]
            (tdp / "in.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (tdp / "scan.inp").write_text(f"$constrain\n  force constant=0.8\n  distance: {idx1_1based}, {idx2_1based}, {r:.3f}\n$end\n")
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "4"
            res = subprocess.run([XTB_BIN, "in.xyz", "--gfn", "2", "--opt", "loose", "--chrg", str(chrg), "--alpb", "dmso", "--input", "scan.inp"],
                                 cwd=td, env=env, capture_output=True, text=True, timeout=180)
            m_e = re.findall(r"TOTAL ENERGY\s+([-\d\.]+)\s+Eh", res.stdout + "\n" + res.stderr)
            energies.append(float(m_e[-1]) if m_e else None)
            if (tdp / "xtbopt.xyz").exists():
                ol = (tdp / "xtbopt.xyz").read_text().splitlines()[2:]
                if len(ol) == len(syms):
                    cur = np.array([[float(x) for x in ln.split()[1:4]] for ln in ol])
            saved.append(cur.tolist())
    v = [i for i, e in enumerate(energies) if e is not None]
    e0 = energies[v[0]]
    rel = [round((e - e0) * HARTREE_TO_KCAL, 2) if e is not None else None for e in energies]
    pi = max(v, key=lambda i: rel[i])
    return {"r_grid": r_grid, "rel_kcal": rel, "barrier_kcal": rel[pi], "ts_r_ang": r_grid[pi],
            "ts_syms": syms, "ts_coords": saved[pi], "end_coords": saved[v[-1]], "pair_0based": [idx1_1based - 1, idx2_1based - 1]}


def place_pair(smi_e, sm_e, smi_n, sm_n, r0=3.0):
    m_e, pe, se = smi_to_mol3d(smi_e, seed=11)
    m_n, pn, sn = smi_to_mol3d(smi_n, seed=22)
    i_e = m_e.GetSubstructMatch(Chem.MolFromSmarts(sm_e))[0]
    i_n = m_n.GetSubstructMatch(Chem.MolFromSmarts(sm_n))[0]
    ce_pos = pe[i_e]
    nbrs = [n.GetIdx() for n in m_e.GetAtomWithIdx(i_e).GetNeighbors()]
    v1 = pe[nbrs[0]] - ce_pos
    v2 = pe[nbrs[1]] - ce_pos
    normal = np.cross(v1, v2)
    normal /= (np.linalg.norm(normal) + 1e-8)
    pn_p = pn + ((ce_pos + r0 * normal) - pn[i_n])
    coords = np.vstack([pe, pn_p])
    syms = se + sn
    n_e = len(se)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m_e.GetBonds()] + \
            [(b.GetBeginAtomIdx() + n_e, b.GetEndAtomIdx() + n_e) for b in m_n.GetBonds()]
    return syms, coords, bonds, i_e + 1, n_e + i_n + 1, m_e, i_e


def main():
    # Step [0]: Convergent S_NAr (alkoxide + Cl-pyrrolopyrimidine -> BIIB129)
    s0_e = "Cn1cc(-c2cn3nccc3c(Cl)n2)cn1"
    s0_n = "C=CC(=O)N(C)[C@H]1C[C@@](C)([O-])C1"
    syms0, c0, b0, ie0, in0, me0, ie0_0 = place_pair(s0_e, "[#6][Cl]", s0_n, "[O-]", r0=2.9)
    cl0 = next(n.GetIdx() for n in me0.GetAtomWithIdx(ie0_0).GetNeighbors() if n.GetSymbol() == "Cl")
    print("BIIB129 Step [0] TS0a (O...C)...")
    t0a = run_scan(syms0, c0, ie0, in0, [2.9, 2.2, 1.85, 1.65, 1.48], chrg=-1)
    print(f"  TS0a = {t0a['barrier_kcal']} kcal/mol @ {t0a['ts_r_ang']} Å")
    print("BIIB129 Step [0] TS0b (C...Cl)...")
    t0b = run_scan(syms0, np.array(t0a["end_coords"]), ie0, cl0 + 1, [1.80, 2.10, 2.45, 2.90], chrg=-1)
    print(f"  TS0b = {t0b['barrier_kcal']} kcal/mol @ {t0b['ts_r_ang']} Å")

    # Step [0.1]: Chemoselective N-Acryloylation (Chiral NHMe-cyclobutanol + Acryloyl-Cl)
    s1_e = "C=CC(=O)Cl"
    s1_n = "CN[C@H]1C[C@@](C)(O)C1"
    syms1, c1, b1, ie1, in1, me1, ie1_0 = place_pair(s1_e, "[#6](=[OX1])[Cl]", s1_n, "[#7]", r0=2.9)
    cl1 = next(n.GetIdx() for n in me1.GetAtomWithIdx(ie1_0).GetNeighbors() if n.GetSymbol() == "Cl")
    print("BIIB129 Step [0.1] TS1a (N...C=O)...")
    t1a = run_scan(syms1, c1, ie1, in1, [2.9, 2.2, 1.85, 1.65, 1.50], chrg=0)
    print(f"  TS1a = {t1a['barrier_kcal']} kcal/mol @ {t1a['ts_r_ang']} Å")
    print("BIIB129 Step [0.1] TS1b (C...Cl)...")
    t1b = run_scan(syms1, np.array(t1a["end_coords"]), ie1, cl1 + 1, [1.85, 2.15, 2.50, 2.95], chrg=0)
    print(f"  TS1b = {t1b['barrier_kcal']} kcal/mol @ {t1b['ts_r_ang']} Å")

    # Step [0.6]: N-Alkylation (Pyrazole anion + alpha-chloroketone)
    s6_e = "Cn1cc(C(=O)CCl)cn1"
    s6_n = "CCOC(=O)c1cc(C(=O)OCC)[n-]n1"
    syms6, c6, b6, ie6, in6, me6, ie6_0 = place_pair(s6_e, "[#6][Cl]", s6_n, "[#7;-1]", r0=3.0)
    cl6 = next(n.GetIdx() for n in me6.GetAtomWithIdx(ie6_0).GetNeighbors() if n.GetSymbol() == "Cl")
    print("BIIB129 Step [0.6] TS6a (N...CH2)...")
    t6a = run_scan(syms6, c6, ie6, in6, [3.0, 2.35, 1.95, 1.70, 1.50], chrg=-1)
    print(f"  TS6a = {t6a['barrier_kcal']} kcal/mol @ {t6a['ts_r_ang']} Å")
    print("BIIB129 Step [0.6] TS6b (CH2...Cl)...")
    t6b = run_scan(syms6, np.array(t6a["end_coords"]), ie6, cl6 + 1, [1.85, 2.15, 2.55, 3.00], chrg=-1)
    print(f"  TS6b = {t6b['barrier_kcal']} kcal/mol @ {t6b['ts_r_ang']} Å")

    # Compute exact GFN2-xTB reaction energies for all 3 steps!
    print("Computing exact GFN2-xTB reaction energies...")
    e_hcl = run_xtb_opt("Cl")
    de0 = round((run_xtb_opt("C=CC(=O)N(C)[C@H]1C[C@@](C)(Oc2nc(-c3cnn(C)c3)cn3nccc23)C1") + e_hcl
                 - run_xtb_opt(s0_e) - run_xtb_opt("C=CC(=O)N(C)[C@H]1C[C@@](C)(O)C1")) * HARTREE_TO_KCAL, 2)
    de1 = round((run_xtb_opt("C=CC(=O)N(C)[C@H]1C[C@@](C)(O)C1") + e_hcl
                 - run_xtb_opt(s1_e) - run_xtb_opt(s1_n)) * HARTREE_TO_KCAL, 2)
    de6 = round((run_xtb_opt("CCOC(=O)c1cc(C(=O)OCC)n(CC(=O)c2cnn(C)c2)n1") + e_hcl
                 - run_xtb_opt(s6_e) - run_xtb_opt("CCOC(=O)c1cc(C(=O)OCC)[nH]n1")) * HARTREE_TO_KCAL, 2)
    print(f"Exact dE_rxn (kcal/mol): step0={de0}, step01={de1}, step06={de6}")

    out = {
        "drug": "BIIB129",
        "method": "GFN2-xTB (ALPB DMSO)",
        "step0_snar": {"bonds": b0, "tsa": t0a, "tsb": t0b, "delta_e_rxn_kcal": de0},
        "step01_acyl": {"bonds": b1, "tsa": t1a, "tsb": t1b, "delta_e_rxn_kcal": de1},
        "step06_alk": {"bonds": b6, "tsa": t6a, "tsb": t6b, "delta_e_rxn_kcal": de6},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE:", OUT_JSON)


if __name__ == "__main__":
    main()
