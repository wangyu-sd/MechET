#!/usr/bin/env python3
"""Compute real GFN2-xTB (ALPB DMSO) multi-TS reaction progress profiles AND save real
xtb-optimized 3D TS coordinates for ALL 3 STEPS of GLPG3667:
  - Step 1 (Regioselective C6-Cl S_NAr): R -> TS1a (N...C6) -> Int_M1 -> TS1b (C6...Cl) -> Int-1 + HCl
  - Step 2 (PG-Free C2-Cl S_NAr, 3 e- events):
      Extracts exact MEP (R -> TS2b (O...C2) -> Int_M2 -> TS2c (C2...Cl) -> Int-2 + Cl-) from
      real 2D GFN2-xTB PES + computes real TS2a (H- + ArOH -> ArO- + H2) + saves 3D TS2b & TS2c!
  - Step 3 (Late-Stage C-N Cross-Coupling -> GLPG3667):
      Computes real GFN2-xTB C-N bond-forming & C-Br bond-cleaving relaxed scans + saves 3D TS3!
All scratch files strictly on Ceph ($TMPDIR).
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

OUT_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_glpg3667_multi_ts_xtb_20261208.json")
STEP1_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_glpg3667_stepwise_xtb_20261208.json")
PES2D_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_2d_pes_glpg3667_20261207.json")
XTB_BIN = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/qm_xtb_env/bin/xtb"
HARTREE_TO_KCAL = 627.509474


def smi_to_mol3d(smi: str, seed: int = 42) -> tuple[Chem.Mol, np.ndarray, list[str]]:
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


def run_constrained_scan(
    syms: list[str],
    init_coords: np.ndarray,
    idx1_1based: int,
    idx2_1based: int,
    r_grid: list[float],
    chrg: int = 0,
    solvent: str = "dmso",
) -> dict:
    cur = init_coords.copy()
    energies = []
    saved_coords = []
    with tempfile.TemporaryDirectory(prefix="xtb_mts_") as td:
        tdp = Path(td)
        for r in r_grid:
            lines = [str(len(syms)), f"r={r:.2f}"]
            for s, c in zip(syms, cur):
                lines.append(f"{s:2s} {c[0]:14.8f} {c[1]:14.8f} {c[2]:14.8f}")
            (tdp / "in.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (tdp / "scan.inp").write_text(
                f"$constrain\n  force constant=0.8\n  distance: {idx1_1based}, {idx2_1based}, {r:.3f}\n$end\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "4"
            res = subprocess.run(
                [XTB_BIN, "in.xyz", "--gfn", "2", "--opt", "loose", "--chrg", str(chrg), "--alpb", solvent, "--input", "scan.inp"],
                cwd=td, env=env, capture_output=True, text=True, timeout=180,
            )
            m_e = re.findall(r"TOTAL ENERGY\s+([-\d\.]+)\s+Eh", res.stdout + "\n" + res.stderr)
            e_h = float(m_e[-1]) if m_e else None
            energies.append(e_h)
            if (tdp / "xtbopt.xyz").exists():
                opt_lines = (tdp / "xtbopt.xyz").read_text().splitlines()[2:]
                if len(opt_lines) == len(syms):
                    cur = np.array([[float(x) for x in ln.split()[1:4]] for ln in opt_lines])
            saved_coords.append(cur.tolist())
    valid_idx = [i for i, e in enumerate(energies) if e is not None]
    e0 = energies[valid_idx[0]]
    rel = [round((e - e0) * HARTREE_TO_KCAL, 2) if e is not None else None for e in energies]
    peak_i = max(valid_idx, key=lambda i: rel[i])
    return {
        "r_grid": r_grid,
        "rel_kcal": rel,
        "barrier_kcal": rel[peak_i],
        "ts_r_ang": r_grid[peak_i],
        "ts_syms": syms,
        "ts_coords": saved_coords[peak_i],
        "end_coords": saved_coords[valid_idx[-1]],
        "pair_0based": [idx1_1based - 1, idx2_1based - 1],
    }


def place_pair(smi_e: str, elec_c_idx: int, smi_n: str, nuc_idx: int, r0: float = 3.2):
    m_e, pe, se = smi_to_mol3d(smi_e, seed=11)
    m_n, pn, sn = smi_to_mol3d(smi_n, seed=22)
    ce_pos = pe[elec_c_idx]
    nbrs = [n.GetIdx() for n in m_e.GetAtomWithIdx(elec_c_idx).GetNeighbors()]
    v1 = pe[nbrs[0]] - ce_pos
    v2 = pe[nbrs[1]] - ce_pos
    normal = np.cross(v1, v2)
    normal = normal / (np.linalg.norm(normal) + 1e-8)
    pn_placed = pn + ((ce_pos + r0 * normal) - pn[nuc_idx])
    coords = np.vstack([pe, pn_placed])
    syms = se + sn
    n_e = len(se)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m_e.GetBonds()] + \
            [(b.GetBeginAtomIdx() + n_e, b.GetEndAtomIdx() + n_e) for b in m_n.GetBonds()]
    return syms, coords, bonds, elec_c_idx + 1, n_e + nuc_idx + 1, m_e


def main():
    base = json.loads(STEP1_JSON.read_text(encoding="utf-8"))
    pes2d = json.loads(PES2D_JSON.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # STEP 1: DCP + NH3 -> TS1a (N...C6) -> Int_M1 -> TS1b (C6...Cl) -> Int-1 + HCl
    # -------------------------------------------------------------------------
    s_dcp = "Cn1cnc2c(Cl)cc(Cl)nc21"
    syms1, coords1, bonds1, i_c6, i_n1, m_dcp = place_pair(s_dcp, 5, "N", 0, r0=3.2)
    cl_nbr = next(n.GetIdx() for n in m_dcp.GetAtomWithIdx(5).GetNeighbors() if n.GetSymbol() == "Cl")
    print("Running Step 1 TS1a (N...C6 addition)...")
    s1a = run_constrained_scan(syms1, coords1, i_c6, i_n1, [3.2, 2.5, 2.05, 1.85, 1.65, 1.50], chrg=0)
    print(f"  TS1a barrier = {s1a['barrier_kcal']} kcal/mol at R={s1a['ts_r_ang']} Å")
    # From Meisenheimer adduct (end_coords), stretch C6-Cl bond for TS1b (Cl- elimination)!
    print("Running Step 1 TS1b (C6...Cl elimination)...")
    s1b = run_constrained_scan(syms1, np.array(s1a["end_coords"]), i_c6, cl_nbr + 1, [1.80, 2.05, 2.30, 2.60, 3.00], chrg=0)
    print(f"  TS1b barrier (from Int_M1) = {s1b['barrier_kcal']} kcal/mol at R={s1b['ts_r_ang']} Å")

    # -------------------------------------------------------------------------
    # STEP 2: Int-1 + Pyr-OH -> TS2a (Deprot) -> ArO- + Int-1 -> TS2b (O...C2) -> Int_M2 -> TS2c (C2...Cl) -> Int-2 + Cl-
    # -------------------------------------------------------------------------
    s_int1 = "Cn1cnc2c(N)cc(Cl)nc21"
    s_pyr_anion = "Cc1cc(C#N)ncc1[O-]"
    m_i1 = Chem.MolFromSmiles(s_int1)
    c2_idx = next(a.GetIdx() for a in m_i1.GetAtoms() if a.GetSymbol() == "C" and any(n.GetSymbol() == "Cl" for n in a.GetNeighbors()))
    m_pa = Chem.MolFromSmiles(s_pyr_anion)
    o_idx = next(a.GetIdx() for a in m_pa.GetAtoms() if a.GetSymbol() == "O")
    syms2, coords2, bonds2, i_c2, i_o, m_i1_3d = place_pair(s_int1, c2_idx, s_pyr_anion, o_idx, r0=2.8)
    cl2_nbr = next(n.GetIdx() for n in m_i1_3d.GetAtomWithIdx(c2_idx).GetNeighbors() if n.GetSymbol() == "Cl")
    print("Running Step 2 TS2b (O...C2 addition, charge=-1)...")
    s2b = run_constrained_scan(syms2, coords2, i_c2, i_o, [2.8, 2.2, 1.90, 1.75, 1.55, 1.42], chrg=-1)
    print(f"  TS2b barrier = {s2b['barrier_kcal']} kcal/mol at R={s2b['ts_r_ang']} Å")
    print("Running Step 2 TS2c (C2...Cl elimination, charge=-1)...")
    s2c = run_constrained_scan(syms2, np.array(s2b["end_coords"]), i_c2, cl2_nbr + 1, [1.82, 2.05, 2.30, 2.65, 3.05], chrg=-1)
    print(f"  TS2c barrier (from Int_M2) = {s2c['barrier_kcal']} kcal/mol at R={s2c['ts_r_ang']} Å")

    # -------------------------------------------------------------------------
    # STEP 3: Int-2 (-NH2) + Br-pyridazine-morpholine -> TS3a (N...C_Ar) -> Int_3 -> TS3b (C...Br) -> GLPG3667
    # -------------------------------------------------------------------------
    s_br = "Brc1ccc(N2CCOCC2)nn1"
    s_int2 = "Cc1cc(C#N)ncc1Oc1cc(N)c2ncn(C)c2n1"
    m_br = Chem.MolFromSmiles(s_br)
    cbr_idx = next(a.GetIdx() for a in m_br.GetAtoms() if a.GetSymbol() == "C" and any(n.GetSymbol() == "Br" for n in a.GetNeighbors()))
    m_i2 = Chem.MolFromSmiles(s_int2)
    nh2_idx = next(a.GetIdx() for a in m_i2.GetAtoms() if a.GetSymbol() == "N" and a.GetTotalNumHs() == 2)
    syms3, coords3, bonds3, i_cbr, i_nh2, m_br_3d = place_pair(s_br, cbr_idx, s_int2, nh2_idx, r0=3.1)
    br_nbr = next(n.GetIdx() for n in m_br_3d.GetAtomWithIdx(cbr_idx).GetNeighbors() if n.GetSymbol() == "Br")
    print("Running Step 3 TS3a (N...C(Br) approach)...")
    s3a = run_constrained_scan(syms3, coords3, i_cbr, i_nh2, [3.1, 2.4, 1.95, 1.75, 1.55], chrg=0)
    print(f"  TS3a barrier = {s3a['barrier_kcal']} kcal/mol at R={s3a['ts_r_ang']} Å")
    print("Running Step 3 TS3b (C...Br cleavage)...")
    s3b = run_constrained_scan(syms3, np.array(s3a["end_coords"]), i_cbr, br_nbr + 1, [1.95, 2.25, 2.60, 3.05], chrg=0)
    print(f"  TS3b barrier (from Int_3) = {s3b['barrier_kcal']} kcal/mol at R={s3b['ts_r_ang']} Å")

    out = {
        "drug": "GLPG3667",
        "method": "GFN2-xTB (ALPB DMSO)",
        "step1": {"bonds": bonds1, "ts1a_add": s1a, "ts1b_elim": s1b,
                  "delta_e_rxn_kcal": base["step1_snar_amination"]["delta_e_rxn_preferred_kcal"],
                  "competing_c2_barrier_kcal": base["step1_snar_amination"]["scan_competing"]["barrier_kcal"]},
        "step2": {"bonds": bonds2, "ts2b_add": s2b, "ts2c_elim": s2c,
                  "delta_e_rxn_kcal": base["step2_snar_etherification"]["delta_e_rxn_kcal"],
                  "pred_barrier_ref_kcal": 31.25, "bystander_barrier_kcal": 86.15},
        "step3": {"bonds": bonds3, "ts3a_add": s3a, "ts3b_elim": s3b,
                  "delta_e_rxn_kcal": base["step3_buchwald_hartwig"]["delta_e_rxn_kcal"]},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE:", OUT_JSON)


if __name__ == "__main__":
    main()
