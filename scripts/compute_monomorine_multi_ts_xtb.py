#!/usr/bin/env python3
"""Inspect exact native electron_events of Monomorine I (b04, 12-step Solv-2 PASS) and
compute real GFN2-xTB (ALPB DMSO) multi-TS reaction progress profiles + 3D TS geometries
for Step 1 ([0]: Native ReFIT alkylation) and Step 2 ([0.1]: Intramolecular S_N2 cyclization).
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

ROUTE_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_fig2_external3_20261207/cbyd240_calibrated/groups/Monomorine_I_2023_Zhang__b04/scored_group.json")
OUT_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_monomorine_multi_ts_xtb_20261208.json")
XTB_BIN = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/qm_xtb_env/bin/xtb"
HARTREE_TO_KCAL = 627.509474


def strip_maps(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=True)


def smi_to_3d(smi: str, seed: int = 42):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    p = AllChem.ETKDGv3()
    p.randomSeed = seed
    if AllChem.EmbedMolecule(mol, p) != 0:
        AllChem.EmbedMolecule(mol, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(mol, maxIters=300)
    c = mol.GetConformer()
    coords = np.array([list(c.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
    syms = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(mol.GetNumAtoms())]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return mol, coords, syms, bonds


def run_xtb_opt(smi: str, chrg: int = 0) -> float:
    _, coords, syms, _ = smi_to_3d(smi)
    with tempfile.TemporaryDirectory(prefix="xtb_mono_") as td:
        tdp = Path(td)
        lines = [str(len(syms)), smi] + [f"{s:2s} {c[0]:14.8f} {c[1]:14.8f} {c[2]:14.8f}" for s, c in zip(syms, coords)]
        (tdp / "in.xyz").write_text("\n".join(lines) + "\n")
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        res = subprocess.run([XTB_BIN, "in.xyz", "--gfn", "2", "--opt", "loose", "--chrg", str(chrg), "--alpb", "dmso"],
                             cwd=td, env=env, capture_output=True, text=True, timeout=180)
        m_e = re.findall(r"TOTAL ENERGY\s+([-\d\.]+)\s+Eh", res.stdout + "\n" + res.stderr)
        return float(m_e[-1])


def run_scan(syms, init_coords, idx1_1b, idx2_1b, r_grid, chrg=0):
    cur = init_coords.copy()
    energies, saved = [], []
    with tempfile.TemporaryDirectory(prefix="xtb_mscan_") as td:
        tdp = Path(td)
        for r in r_grid:
            lines = [str(len(syms)), f"r={r:.2f}"] + [f"{s:2s} {c[0]:14.8f} {c[1]:14.8f} {c[2]:14.8f}" for s, c in zip(syms, cur)]
            (tdp / "in.xyz").write_text("\n".join(lines) + "\n")
            (tdp / "scan.inp").write_text(f"$constrain\n  force constant=0.8\n  distance: {idx1_1b}, {idx2_1b}, {r:.3f}\n$end\n")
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
            "ts_syms": syms, "ts_coords": saved[pi], "end_coords": saved[v[-1]], "pair_0based": [idx1_1b - 1, idx2_1b - 1]}


def main():
    obj = json.loads(ROUTE_JSON.read_text())[0]
    r0 = obj["reactions"][0]
    evs = r0["electron_events"]
    native_states = []
    for i, ev in enumerate(evs):
        native_states.append({
            "event": f"e{i+1}",
            "forward_clean": strip_maps(ev["forward_state"]),
            "successor_clean": strip_maps(ev["expected_successor"]),
            "moves": ev["retro_moves"],
        })
        print(f"Native {i+1}: fwd={native_states[-1]['forward_clean']}")
        print(f"         suc={native_states[-1]['successor_clean']}")

    # Step 1 ([0]): alpha-carbanion of indolizidine + n-BuI -> Monomorine I + I-
    s_carbanion = "C[C@H]1CCC[C@H]2CC[CH-]N21"
    s_bui = "CCCCI"
    m_n, pn, sn, bn = smi_to_3d(s_carbanion, seed=11)
    m_e, pe, se, be = smi_to_3d(s_bui, seed=22)
    i_n = m_n.GetSubstructMatch(Chem.MolFromSmarts("[#6;-1]"))[0]
    i_e = m_e.GetSubstructMatch(Chem.MolFromSmarts("[#6][I]"))[0]
    i_iod = next(n.GetIdx() for n in m_e.GetAtomWithIdx(i_e).GetNeighbors() if n.GetSymbol() == "I")
    # Place BuI along outward vector from C-
    vn = pn[i_n] - np.mean(pn, axis=0)
    vn /= (np.linalg.norm(vn) + 1e-8)
    pe_p = pe + ((pn[i_n] + 3.0 * vn) - pe[i_e])
    coords1 = np.vstack([pn, pe_p])
    syms1 = sn + se
    n_n = len(sn)
    bonds1 = bn + [(a + n_n, b + n_n) for a, b in be]
    print("Scanning Monomorine I Step 1 TSa (C-...C(I))...")
    t1a = run_scan(syms1, coords1, i_n + 1, n_n + i_e + 1, [3.0, 2.4, 2.05, 1.80, 1.58], chrg=-1)
    print(f"  Step 1 TSa = {t1a['barrier_kcal']} kcal/mol @ {t1a['ts_r_ang']} Å")
    print("Scanning Monomorine I Step 1 TSb (C...I cleavage)...")
    t1b = run_scan(syms1, np.array(t1a["end_coords"]), n_n + i_e + 1, n_n + i_iod + 1, [2.15, 2.50, 2.90, 3.40], chrg=-1)
    print(f"  Step 1 TSb = {t1b['barrier_kcal']} kcal/mol @ {t1b['ts_r_ang']} Å")

    # Step 2 ([0.1]): Intramolecular S_N2 Cyclization (N...C-OMs -> Indolizidine + MsO-)
    s_cycl = "C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O"
    m_c, pc, sc, bc = smi_to_3d(s_cycl, seed=33)
    i_nh = m_c.GetSubstructMatch(Chem.MolFromSmarts("[NH1]"))[0]
    i_co = m_c.GetSubstructMatch(Chem.MolFromSmarts("[CH1]OS(=O)(=O)C"))[0]
    i_oms = next(n.GetIdx() for n in m_c.GetAtomWithIdx(i_co).GetNeighbors() if n.GetSymbol() == "O")
    print("Scanning Monomorine I Step 2 TSa (Intramolecular N...C cyclization)...")
    t2a = run_scan(sc, pc, i_nh + 1, i_co + 1, [3.6, 2.8, 2.25, 1.85, 1.55], chrg=0)
    print(f"  Step 2 TSa = {t2a['barrier_kcal']} kcal/mol @ {t2a['ts_r_ang']} Å")
    print("Scanning Monomorine I Step 2 TSb (C...OMs cleavage)...")
    t2b = run_scan(sc, np.array(t2a["end_coords"]), i_co + 1, i_oms + 1, [1.50, 1.85, 2.25, 2.75], chrg=0)
    print(f"  Step 2 TSb = {t2b['barrier_kcal']} kcal/mol @ {t2b['ts_r_ang']} Å")

    # Exact reaction energies
    e_mono = run_xtb_opt("CCCCC1CC[C@@H]2CCC[C@H](C)N12")
    e_ind = run_xtb_opt("C[C@H]1CCC[C@H]2CCCN21")
    e_hi = run_xtb_opt("I")
    e_bui = run_xtb_opt("CCCCI")
    de1 = round((e_mono + e_hi - e_ind - e_bui) * HARTREE_TO_KCAL, 2)
    e_cycl = run_xtb_opt(s_cycl)
    e_msoh = run_xtb_opt("CS(=O)(=O)O")
    de2 = round((e_ind + e_msoh - e_cycl) * HARTREE_TO_KCAL, 2)
    print(f"Exact dE_rxn (kcal/mol): step1={de1}, step2={de2}")

    out = {
        "drug": "Monomorine I",
        "method": "GFN2-xTB (ALPB DMSO)",
        "native_electron_events": native_states,
        "step1_alkylation": {"bonds": bonds1, "tsa": t1a, "tsb": t1b, "delta_e_rxn_kcal": de1},
        "step2_cyclization": {"bonds": bc, "tsa": t2a, "tsb": t2b, "delta_e_rxn_kcal": de2},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE:", OUT_JSON)


if __name__ == "__main__":
    main()
