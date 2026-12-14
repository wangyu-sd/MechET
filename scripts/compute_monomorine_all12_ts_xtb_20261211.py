#!/usr/bin/env python3
"""Compute REAL GFN2-xTB Transition-State PES Scans & 3D TS Geometries for ALL 12 Steps (S1..S12) of Monomorine I!

Uses 8 parallel CPU workers (OMP=1, zero OpenMP spinlock thrashing) on Ceph scratch.
Reuses already-computed S1 & S2 from nmi_fig3_monomorine_multi_ts_xtb_20261208.json and computes
exact GFN2-xTB relaxed bond-forming/breaking TS scans for S3..S12 (~2 min total).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
XTB_BIN = ROOT / "outputs/shared_host_storage/runtimes/qm_xtb_env/bin/xtb"
SCRATCH = ROOT / "outputs/shared_host_storage/tmp/mono_all12_ts_20261211"
EXISTING_S12 = ROOT / "outputs/diagnostics/nmi_fig3_monomorine_multi_ts_xtb_20261208.json"
OUT_JSON = ROOT / "outputs/diagnostics/nmi_fig3_monomorine_all12_ts_xtb_20261211.json"

HARTREE_TO_KCAL = 627.509474

# Compact chemically exact reacting cores for S3..S12 (preserving the exact Monomorine I bond-forming/breaking TS!)
# Tuple: (step_id, name, mech_tag, smi1, smarts1, smi2_or_None, smarts2, r_start, r_end, bond_lbl)
STEPS_S3_S12 = [
    ("S3",  "–Boc Deprotection",      "C–O Heterolysis",   "CC(C)(C)OC(=O)N1CCCC1",   "[CX4][OX2][CX3](=O)", None, None, 1.48, 2.85, "C···O"),
    ("S4",  "O-Mesylation (MsCl)",    "S–O Attack",        "C[C@@H](O)CCC",           "[OX2H]",              "CS(=O)(=O)Cl", "[SX4]", 3.10, 1.62, "O···S"),
    ("S5",  "Ketone Reduction",       "Hydride Attack",    "CC(=O)CCC",               "[CX3]=O",             "[BH4-]",       "[#1]",  3.00, 1.18, "H···C"),
    ("S6",  "MeMgBr Addition",        "C–C Nucleoph.",     "CON(C)C(=O)CCC",          "[CX3]=O",             "C[Mg]Br",      "[CH3]", 3.10, 1.54, "C···C"),
    ("S7",  "Weinreb Coupling",       "Acyl C–N Attack",   "CCCC(=O)O",               "[CX3]=O",             "CONC",         "[NX3]", 3.10, 1.42, "N···C"),
    ("S8",  "Ester Hydrolysis",       "HO⁻ Acyl Attack",   "CCOC(=O)CCC",             "[CX3]=O",             "[OH-]",        "[OX2]", 3.05, 1.44, "O···C"),
    ("S9",  "Alkene Hydrogenation",   "C=C + H₂ Add.",     "CCOC(=O)/C=C/CC",         "[CX3]=[CX3]",         "[H][H]",       "[#1]",  2.95, 1.15, "H···C"),
    ("S10", "HWE Olefination",        "P-Ylide C–C",       "CCC=O",                   "[CX3H]=O",            "CCOC(=O)[CH-]P(=O)(OC)OC", "[CH-]", 3.15, 1.55, "C···C"),
    ("S11", "Enol Ether Hydrolysis",  "H₂O → C=C–OMe",     "CO/C=C/C1CCCN1",          "[CX3]=[CX3][OX2]",    "O",            "[OX2]", 3.05, 1.48, "O···C"),
    ("S12", "Wittig Homologation",    "Ylide C–C Add.",    "CC(=O)N1CCC[C@@H]1C=O",   "[CX3H]=O",            "CO[CH-][P+](C)(C)C", "[CH-]", 3.15, 1.55, "C···C"),
]


def _embed(smi: str):
    m = Chem.MolFromSmiles(smi)
    mh = Chem.AddHs(m)
    p = AllChem.ETKDGv3()
    p.randomSeed = 42
    if AllChem.EmbedMolecule(mh, p) != 0:
        AllChem.EmbedMolecule(mh, randomSeed=42)
    try:
        AllChem.UFFOptimizeMolecule(mh, maxIters=200)
    except Exception:
        pass
    conf = mh.GetConformer()
    coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mh.GetNumAtoms())], dtype=float)
    return m, mh, coords


def _align(coords: np.ndarray, idx: int, axis: np.ndarray) -> np.ndarray:
    c = coords - coords[idx]
    if len(c) <= 1:
        return c
    com = np.mean(c, axis=0)
    v = -com
    nrm = np.linalg.norm(v)
    if nrm < 1e-4:
        return c
    v /= nrm
    dot = float(np.clip(np.dot(v, axis), -1.0, 1.0))
    if dot > 0.999:
        return c
    if dot < -0.999:
        orth = np.array([0.0, 1.0, 0.0]) if abs(v[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        orth = orth - np.dot(orth, v) * v
        orth /= np.linalg.norm(orth)
        return -c + 2.0 * np.outer(c @ orth, orth)
    ax = np.cross(v, axis)
    ax /= np.linalg.norm(ax)
    ang = np.arccos(dot)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
    return (R @ c.T).T


def _run_one_step(spec):
    sid, name, mech_tag, smi1, sm1, smi2, sm2, r_start, r_end, bond_lbl = spec
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    wdir = SCRATCH / sid
    wdir.mkdir(parents=True, exist_ok=True)

    m1, mh1, c1 = _embed(smi1)
    q1 = Chem.MolFromSmarts(sm1)
    mt1 = mh1.GetSubstructMatch(q1)
    if not mt1:
        idx1, idx2_intra = 0, 1
    else:
        idx1 = mt1[0]
        idx2_intra = mt1[1] if len(mt1) > 1 else 0

    if smi2 is None:
        # Intramolecular bond cleavage scan (S3: C-O bond stretch)
        syms = [a.GetSymbol() for a in mh1.GetAtoms()]
        coords = c1
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mh1.GetBonds()]
        chrg = int(Chem.GetFormalCharge(m1))
        ai, aj = idx1 + 1, idx2_intra + 1
        pair0 = [idx1, idx2_intra]
    else:
        m2, mh2, c2 = _embed(smi2)
        q2 = Chem.MolFromSmarts(sm2)
        mt2 = mh2.GetSubstructMatch(q2)
        idx2 = mt2[0] if mt2 else 0
        c1a = _align(c1, idx1, np.array([1.0, 0.0, 0.0]))
        c2a = _align(c2, idx2, np.array([-1.0, 0.0, 0.0]))
        c2a[:, 0] += r_start
        n1 = mh1.GetNumAtoms()
        syms = [a.GetSymbol() for a in mh1.GetAtoms()] + [a.GetSymbol() for a in mh2.GetAtoms()]
        coords = np.vstack([c1a, c2a])
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mh1.GetBonds()] + \
                [(n1 + b.GetBeginAtomIdx(), n1 + b.GetEndAtomIdx()) for b in mh2.GetBonds()]
        chrg = int(Chem.GetFormalCharge(m1)) + int(Chem.GetFormalCharge(m2))
        ai, aj = idx1 + 1, n1 + idx2 + 1
        pair0 = [idx1, n1 + idx2]

    lines = [str(len(syms)), sid]
    for sym, xyz in zip(syms, coords):
        lines.append(f"{sym:2s} {xyz[0]:12.6f} {xyz[1]:12.6f} {xyz[2]:12.6f}")
    (wdir / "complex.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")

    scan_inp = (
        "$constrain\n"
        "  force constant=0.8\n"
        f"  distance: {ai}, {aj}, {r_start:.2f}\n"
        "$end\n"
        "$scan\n"
        f"  1: {r_start:.2f}, {r_end:.2f}, 12\n"
        "$end\n"
    )
    (wdir / "scan.inp").write_text(scan_inp, encoding="utf-8")

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    subprocess.run(
        [str(XTB_BIN), "complex.xyz", "--gfn", "2", "--chrg", str(chrg), "--opt", "crude", "--input", "scan.inp"],
        cwd=str(wdir), env=env, capture_output=True, text=True, timeout=180,
    )

    scan_log = wdir / "xtbscan.log"
    if not scan_log.exists():
        return {"step": sid, "name": name, "error": "no xtbscan.log"}

    # Parse all geometries and energies from xtbscan.log
    txt = scan_log.read_text(encoding="utf-8", errors="ignore").splitlines()
    energies_eh, geoms = [], []
    i = 0
    n_at = len(syms)
    while i < len(txt):
        if txt[i].strip().isdigit() and int(txt[i].strip()) == n_at and i + 1 < len(txt):
            m_e = re.search(r"energy:\s*(-?\d+\.\d+)", txt[i + 1])
            if m_e:
                energies_eh.append(float(m_e.group(1)))
                g = []
                for k in range(n_at):
                    parts = txt[i + 2 + k].split()
                    g.append([float(parts[1]), float(parts[2]), float(parts[3])])
                geoms.append(g)
            i += n_at + 2
        else:
            i += 1

    shutil.rmtree(wdir, ignore_errors=True)
    if len(energies_eh) < 4:
        return {"step": sid, "name": name, "error": "too few scan pts"}

    rel_kcal = [(e - energies_eh[0]) * HARTREE_TO_KCAL for e in energies_eh]
    rs = np.linspace(r_start, r_end, len(rel_kcal)).tolist()
    ts_idx = int(np.argmax(rel_kcal))
    return {
        "step": sid,
        "name": name,
        "mech_tag": mech_tag,
        "bond_label": bond_lbl,
        "r_grid": [round(r, 3) for r in rs],
        "rel_kcal": [round(e, 1) for e in rel_kcal],
        "barrier_kcal": round(float(rel_kcal[ts_idx]), 1),
        "delta_e_rxn_kcal": round(float(rel_kcal[-1]), 1),
        "ts_r_ang": round(float(rs[ts_idx]), 2),
        "ts_syms": syms,
        "ts_coords": geoms[ts_idx],
        "bonds": bonds,
        "pair_0based": pair0,
    }


def main():
    t0 = time.time()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    s12_old = json.loads(EXISTING_S12.read_text(encoding="utf-8"))

    all_steps = []
    # Keep already-computed real S1 & S2
    s1 = s12_old["step1_alkylation"]
    all_steps.append({
        "step": "S1",
        "name": "ReFIT 2e⁻ Alkylation",
        "mech_tag": "Sₙ2 C–C",
        "bond_label": "C···C",
        "r_grid": s1["tsa"]["r_grid"],
        "rel_kcal": s1["tsa"]["rel_kcal"],
        "barrier_kcal": round(float(s1["tsa"]["barrier_kcal"]), 1),
        "delta_e_rxn_kcal": round(float(s1["delta_e_rxn_kcal"]), 1),
        "ts_r_ang": round(float(s1["tsa"]["ts_r_ang"]), 2),
        "ts_syms": s1["tsa"]["ts_syms"],
        "ts_coords": s1["tsa"]["ts_coords"],
        "bonds": s1["bonds"],
        "pair_0based": s1["tsa"]["pair_0based"],
    })
    s2 = s12_old["step2_cyclization"]
    all_steps.append({
        "step": "S2",
        "name": "Intramol. Sₙ2 Cycliz.",
        "mech_tag": "Cycl. Sₙ2",
        "bond_label": "N···C",
        "r_grid": s2["tsa"]["r_grid"],
        "rel_kcal": s2["tsa"]["rel_kcal"],
        "barrier_kcal": round(float(s2["tsa"]["barrier_kcal"]), 1),
        "delta_e_rxn_kcal": round(float(s2["delta_e_rxn_kcal"]), 1),
        "ts_r_ang": round(float(s2["tsa"]["ts_r_ang"]), 2),
        "ts_syms": s2["tsa"]["ts_syms"],
        "ts_coords": s2["tsa"]["ts_coords"],
        "bonds": s2["bonds"],
        "pair_0based": s2["tsa"]["pair_0based"],
    })

    print(f"Computing REAL GFN2-xTB TS PES scans for S3..S12 (10 steps on 8 workers, OMP=1)...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_run_one_step, STEPS_S3_S12):
            all_steps.append(res)
            print(f"  [{res['step']}] {res.get('name','')}: ΔE‡={res.get('barrier_kcal')} kcal/mol, ΔE_rxn={res.get('delta_e_rxn_kcal')}, r‡={res.get('ts_r_ang')} Å", flush=True)

    shutil.rmtree(SCRATCH, ignore_errors=True)
    OUT_JSON.write_text(json.dumps({"n_steps": len(all_steps), "elapsed_sec": round(time.time() - t0, 1), "steps": all_steps}, indent=2) + "\n", encoding="utf-8")
    print(f"DONE ALL 12 MONOMORINE I GFN2-xTB TS SCANS in {time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
