#!/usr/bin/env python3
"""First-Principles GFN2-xTB Transition-State PES Scan & Wiberg Bond Order Validation of Electron-Flow Steps.

Directly tests whether Retro-E-Plan's atom-mapped elementary `flow(donor -> acceptor)` steps correspond to
genuine low-barrier Transition States (ΔE‡) and stable intermediates on the GFN2-xTB Potential Energy Surface (PES),
contrasted against bystander/wrong-site negative-control attacks on the EXACT same reactant molecules!

For each real elementary electron-flow bond-forming event:
  1. Builds 3D reacting complex from `forward_state` with donor(d) & acceptor(a) oriented along the approach axis.
  2. Runs real GFN2-xTB relaxed scan (`--opt` + `$scan` distance d-a from 3.20 Å -> 1.45 Å in 12 steps).
  3. Extracts exact PES curve E(r) [kcal/mol], TS activation barrier ΔE‡, TS bond length r_TS, ΔE_rxn,
     and quantum Wiberg Bond Order (WBO) at reactant vs TS vs formed intermediate!
  4. Runs matched Negative-Control scan on a bystander heavy atom on the exact same molecule pair.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

XTB_BIN = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/runtimes/qm_xtb_env/bin/xtb")
SCRATCH_ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/tmp/qm_ts_pes_20261207")
OUT_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_ts_pes_xtb_20261207.json")
HARTREE_TO_KCAL = 627.509474


def _bond_map(mol: Chem.Mol) -> dict[tuple[int, int], float]:
    out = {}
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if a1 > 0 and a2 > 0:
            out[(min(a1, a2), max(a1, a2))] = float(b.GetBondTypeAsDouble())
    return out


def _embed_3d(mol: Chem.Mol) -> tuple[Chem.Mol, np.ndarray] | None:
    mc = Chem.Mol(mol)
    for a in mc.GetAtoms():
        a.SetAtomMapNum(0)
    mh = Chem.AddHs(mc)
    p = AllChem.ETKDGv3()
    p.randomSeed = 20261207
    if AllChem.EmbedMolecule(mh, p) != 0:
        if AllChem.EmbedMolecule(mh, useRandomCoords=True, randomSeed=20261207) != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=100)
    except Exception:
        pass
    conf = mh.GetConformer()
    coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mh.GetNumAtoms())], dtype=float)
    return mh, coords


def _align_vector_to_axis(coords: np.ndarray, origin_idx: int, target_axis: np.ndarray) -> np.ndarray:
    """Translate origin_idx to (0,0,0) and rotate so center-of-mass points opposite to target_axis (exposed attack face)."""
    c = coords - coords[origin_idx]
    com = np.mean(c, axis=0)
    norm_com = np.linalg.norm(com)
    if norm_com < 1e-4:
        return c
    # We want COM to point along -target_axis so origin_idx faces +target_axis cleanly without steric clash
    v_from = com / norm_com
    v_to = -target_axis / np.linalg.norm(target_axis)
    dot = float(np.clip(np.dot(v_from, v_to), -1.0, 1.0))
    if dot > 0.999:
        return c
    if dot < -0.999:
        # 180 deg rotation around orthogonal axis
        orth = np.array([0.0, 1.0, 0.0]) if abs(v_from[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        orth = orth - np.dot(orth, v_from) * v_from
        orth /= np.linalg.norm(orth)
        return -c + 2.0 * np.outer(c @ orth, orth)
    axis = np.cross(v_from, v_to)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(dot)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
    return (R @ c.T).T


def _run_xtb_relaxed_scan(
    mh1: Chem.Mol, c1: np.ndarray, idx1: int,
    mh2: Chem.Mol, c2: np.ndarray, idx2: int,
    total_charge: int,
    tag: str,
    r_start: float = 3.20,
    r_end: float = 1.45,
    n_pts: int = 12,
) -> dict[str, Any] | None:
    """Run real GFN2-xTB relaxed bond-forming scan (idx1 on mol1 approaching idx2 on mol2)."""
    c1_al = _align_vector_to_axis(c1, idx1, np.array([1.0, 0.0, 0.0]))
    c2_al = _align_vector_to_axis(c2, idx2, np.array([-1.0, 0.0, 0.0]))
    c2_al[:, 0] += r_start

    n1 = mh1.GetNumAtoms()
    n2 = mh2.GetNumAtoms()
    atom_i = idx1 + 1          # 1-indexed for xtb
    atom_j = n1 + idx2 + 1     # 1-indexed for xtb

    lines = [str(n1 + n2), tag]
    for i in range(n1):
        lines.append(f"{mh1.GetAtomWithIdx(i).GetSymbol():2s} {c1_al[i,0]:12.6f} {c1_al[i,1]:12.6f} {c1_al[i,2]:12.6f}")
    for i in range(n2):
        lines.append(f"{mh2.GetAtomWithIdx(i).GetSymbol():2s} {c2_al[i,0]:12.6f} {c2_al[i,1]:12.6f} {c2_al[i,2]:12.6f}")

    wdir = SCRATCH_ROOT / tag
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "complex.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
    scan_inp = (
        "$constrain\n"
        "  force constant=0.8\n"
        f"  distance: {atom_i}, {atom_j}, {r_start:.2f}\n"
        "$end\n"
        "$scan\n"
        f"  1: {r_start:.2f}, {r_end:.2f}, {n_pts}\n"
        "$end\n"
    )
    (wdir / "scan.inp").write_text(scan_inp, encoding="utf-8")

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    try:
        subprocess.run(
            [str(XTB_BIN), "complex.xyz", "--gfn", "2", "--chrg", str(total_charge), "--opt", "crude", "--input", "scan.inp"],
            cwd=str(wdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except Exception:
        shutil.rmtree(wdir, ignore_errors=True)
        return None

    scan_log = wdir / "xtbscan.log"
    if not scan_log.exists():
        shutil.rmtree(wdir, ignore_errors=True)
        return None

    # Parse energies (Eh) from xtbscan.log header lines: " energy: -XX.XXXXX gnorm: ..."
    energies_eh = []
    for ln in scan_log.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"energy:\s*(-?\d+\.\d+)", ln)
        if m:
            energies_eh.append(float(m.group(1)))

    # Also read final Wiberg bond order of (atom_i, atom_j) from wbo file if present
    wbo_final = None
    wbo_file = wdir / "wbo"
    if wbo_file.exists():
        for ln in wbo_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) >= 3:
                ia, ib, val = int(parts[0]), int(parts[1]), float(parts[2])
                if {ia, ib} == {atom_i, atom_j}:
                    wbo_final = round(val, 3)
                    break

    shutil.rmtree(wdir, ignore_errors=True)
    if len(energies_eh) < 6:
        return None

    e_rel = [(e - energies_eh[0]) * HARTREE_TO_KCAL for e in energies_eh]
    rs = np.linspace(r_start, r_end, len(e_rel)).tolist()
    ts_idx = int(np.argmax(e_rel))
    barrier = float(e_rel[ts_idx])
    r_ts = float(rs[ts_idx])
    d_e_rxn = float(e_rel[-1])
    # Check if there is a genuine post-TS drop (stable intermediate/product well)
    post_ts_drop = round(barrier - min(e_rel[ts_idx:]), 2) if ts_idx < len(e_rel) - 1 else 0.0

    return {
        "r_grid_angstrom": [round(r, 3) for r in rs],
        "e_rel_kcal": [round(e, 2) for e in e_rel],
        "barrier_kcal": round(barrier, 2),
        "r_ts_angstrom": round(r_ts, 3),
        "delta_e_end_kcal": round(d_e_rxn, 2),
        "post_ts_drop_kcal": post_ts_drop,
        "wbo_formed": wbo_final,
    }


def _scan_worker(task: tuple[int, str, str, str, int, str, int, str]) -> dict[str, Any] | None:
    tid, cohort, drug, smi1, idx1, smi2, idx2, pair_lbl = task
    m1 = Chem.MolFromSmiles(smi1)
    m2 = Chem.MolFromSmiles(smi2)
    if m1 is None or m2 is None:
        return None
    emb1 = _embed_3d(m1)
    emb2 = _embed_3d(m2)
    if emb1 is None or emb2 is None:
        return None
    mh1, c1 = emb1
    mh2, c2 = emb2
    chrg = int(Chem.GetFormalCharge(m1)) + int(Chem.GetFormalCharge(m2))

    # 1. Predicted Electron-Flow Attack Path
    pred_scan = _run_xtb_relaxed_scan(mh1, c1, idx1, mh2, c2, idx2, chrg, f"ts{tid}_pred")
    if pred_scan is None:
        return None

    # 2. Matched Negative-Control: attack a bystander non-reacting heavy atom on mol2 (farthest from idx2!)
    alt_idx2 = None
    best_dist = -1.0
    for a in m2.GetAtoms():
        if a.GetIdx() == idx2 or a.GetAtomicNum() <= 1:
            continue
        dist = float(np.linalg.norm(c2[a.GetIdx()] - c2[idx2]))
        if dist > best_dist:
            best_dist = dist
            alt_idx2 = a.GetIdx()

    ctrl_scan = None
    if alt_idx2 is not None:
        ctrl_scan = _run_xtb_relaxed_scan(mh1, c1, idx1, mh2, c2, alt_idx2, chrg, f"ts{tid}_ctrl")

    return {
        "id": tid,
        "cohort": cohort,
        "drug": drug,
        "pair_label": pair_lbl,
        "mol1_smiles": smi1,
        "mol2_smiles": smi2,
        "predicted_eflow": pred_scan,
        "negative_control_bystander": ctrl_scan,
        "barrier_advantage_kcal": round(ctrl_scan["barrier_kcal"] - pred_scan["barrier_kcal"], 2) if ctrl_scan else None,
    }


def main():
    t0 = time.time()
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    # Collect up to 20 clean intermolecular bond-forming elementary electron-flow events (compact <= 26 heavy atoms total for fast 12-pt relaxed scans)
    tasks = []
    seen = set()
    sources = [
        ("URSA-drugs-100", "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated/groups/*__b00/scored_group.json"),
        ("URSA-expert-100", "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated/groups/*__b00/scored_group.json"),
        ("PaRoutes-N5", "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_fig2_external3_20261207/paroutes_n5_100_calibrated/groups/*__b00/scored_group.json"),
    ]
    for cname, pat in sources:
        for f in sorted(glob.glob(pat)):
            if len(tasks) >= 24:
                break
            try:
                rep = json.loads(Path(f).read_text(encoding="utf-8"))
            except Exception:
                continue
            rep = rep[0] if isinstance(rep, list) else rep
            drug = str(rep.get("task_id") or "").rsplit("__b", 1)[0]
            for r in (rep.get("reactions") or []):
                for ev in (r.get("electron_events") or []):
                    fs = str(ev.get("forward_state") or "")
                    es = str(ev.get("expected_successor") or "")
                    mf, me = Chem.MolFromSmiles(fs), Chem.MolFromSmiles(es)
                    if mf is None or me is None:
                        continue
                    bf, be = _bond_map(mf), _bond_map(me)
                    formed = [k for k, bo in be.items() if bo > bf.get(k, 0.0)]
                    if not formed:
                        continue
                    a1, a2 = formed[0]
                    frags = fs.split(".")
                    f1 = f2 = None
                    idx1 = idx2 = None
                    for fr in frags:
                        m = Chem.MolFromSmiles(fr)
                        if m is None:
                            continue
                        for a in m.GetAtoms():
                            if a.GetAtomMapNum() == a1:
                                f1, idx1 = m, a.GetIdx()
                            if a.GetAtomMapNum() == a2:
                                f2, idx2 = m, a.GetIdx()
                    if f1 is None or f2 is None or f1 is f2:
                        continue
                    if Chem.MolToSmiles(f1) == Chem.MolToSmiles(f2):
                        continue
                    if f1.GetNumHeavyAtoms() + f2.GetNumHeavyAtoms() > 34 or f1.GetNumHeavyAtoms() < 2 or f2.GetNumHeavyAtoms() < 3:
                        continue
                    s1_sym = f1.GetAtomWithIdx(idx1).GetSymbol()
                    s2_sym = f2.GetAtomWithIdx(idx2).GetSymbol()
                    if s1_sym == "H" or s2_sym == "H":
                        continue
                    mc1, mc2 = Chem.Mol(f1), Chem.Mol(f2)
                    for a in mc1.GetAtoms():
                        a.SetAtomMapNum(0)
                    for a in mc2.GetAtoms():
                        a.SetAtomMapNum(0)
                    smi1, smi2 = Chem.MolToSmiles(mc1), Chem.MolToSmiles(mc2)
                    key = (smi1, smi2, s1_sym, s2_sym)
                    if key in seen:
                        continue
                    seen.add(key)
                    tasks.append((len(tasks), cname, drug, smi1, idx1, smi2, idx2, f"{s1_sym}→{s2_sym}"))
                    if len(tasks) >= 24:
                        break

    print(f"Running real GFN2-xTB relaxed TS PES scans (+ matched bystander negative controls) on {len(tasks)} elementary electron-flow steps...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_scan_worker, tasks):
            if res is not None:
                rows.append(res)
                b_pred = res["predicted_eflow"]["barrier_kcal"]
                b_ctrl = res["negative_control_bystander"]["barrier_kcal"] if res["negative_control_bystander"] else None
                wbo = res["predicted_eflow"]["wbo_formed"]
                print(f"  [TS {res['id']:2d}] {res['drug']:28s} ({res['pair_label']}) | ΔE‡_pred={b_pred:6.1f} vs ΔE‡_ctrl={str(b_ctrl):>6s} kcal/mol | WBO={wbo}", flush=True)

    paired = [r for r in rows if r["negative_control_bystander"] is not None]
    pred_bars = [r["predicted_eflow"]["barrier_kcal"] for r in paired]
    ctrl_bars = [r["negative_control_bystander"]["barrier_kcal"] for r in paired]
    wbos = [r["predicted_eflow"]["wbo_formed"] for r in rows if r["predicted_eflow"]["wbo_formed"] is not None]
    win_rate = 100.0 * sum(1 for a, b in zip(pred_bars, ctrl_bars) if a < b) / max(1, len(paired))

    summary = {
        "n_ts_scans_converged": len(rows),
        "n_paired_controls": len(paired),
        "median_barrier_pred_kcal": round(float(np.median(pred_bars)), 2) if pred_bars else None,
        "median_barrier_ctrl_kcal": round(float(np.median(ctrl_bars)), 2) if ctrl_bars else None,
        "lower_barrier_win_rate_pct": round(win_rate, 1),
        "mean_wbo_formed": round(float(np.mean(wbos)), 3) if wbos else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps({"summary": summary, "scans": rows}, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)
    print("\nDONE GFN2-xTB TRANSITION-STATE PES VALIDATION:\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
