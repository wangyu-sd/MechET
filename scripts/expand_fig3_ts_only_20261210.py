#!/usr/bin/env python3
"""Fast, thread-safe GFN2-xTB relaxed TS PES scan expansion (n=84 paired scans, OMP=1, 8 workers)."""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
SCRIPTS = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/scripts")
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import audit_fig3_ts_pes_xtb as mod_ts

TS_OUT = ROOT / "outputs/diagnostics/nmi_fig3_ts_pes_xtb_expanded_20261210.json"

ALL_SOURCES = [
    ("URSA-drugs-100", str(ROOT / "outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated/groups/*__b00/scored_group.json")),
    ("URSA-expert-100", str(ROOT / "outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated/groups/*__b00/scored_group.json")),
    ("PaRoutes-N5", str(ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/paroutes_n5_100_calibrated/groups/*__b00/scored_group.json")),
    ("Clinical-20", str(ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/clinical_drugs_20_calibrated/groups/*__b00/scored_group.json")),
    ("NatProd-20", str(ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/natural_products_20_calibrated/groups/*__b00/scored_group.json")),
]


def _worker_omp1(task):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    return mod_ts._scan_worker(task)


def main():
    t0 = time.time()
    mod_ts.SCRATCH_ROOT = ROOT / "outputs/shared_host_storage/tmp/qm_ts_pes_exp_v2_20261210"
    mod_ts.SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    # Patch _run_xtb_relaxed_scan to use OMP_NUM_THREADS=1 so 8 workers never spinlock-thrash
    orig_run = mod_ts.subprocess.run

    def _patched_run(*args, **kwargs):
        if "env" in kwargs and isinstance(kwargs["env"], dict):
            kwargs["env"] = dict(kwargs["env"])
            kwargs["env"]["OMP_NUM_THREADS"] = "1"
            kwargs["env"]["MKL_NUM_THREADS"] = "1"
        if "timeout" in kwargs:
            kwargs["timeout"] = 240
        return orig_run(*args, **kwargs)

    mod_ts.subprocess.run = _patched_run

    tasks = []
    seen = set()
    max_scans = 84
    for cname, pat in ALL_SOURCES:
        for f in sorted(glob.glob(pat)):
            if len(tasks) >= max_scans:
                break
            try:
                rep = json.loads(Path(f).read_text(encoding="utf-8"))
            except Exception:
                continue
            rep = rep[0] if isinstance(rep, list) else rep
            drug = str(rep.get("task_id") or "").rsplit("__b", 1)[0]
            for r in (rep.get("reactions") or []):
                if len(tasks) >= max_scans:
                    break
                for ev in (r.get("electron_events") or []):
                    if len(tasks) >= max_scans:
                        break
                    fs = str(ev.get("forward_state") or "")
                    es = str(ev.get("expected_successor") or "")
                    mf, me = Chem.MolFromSmiles(fs), Chem.MolFromSmiles(es)
                    if mf is None or me is None:
                        continue
                    bf, be = mod_ts._bond_map(mf), mod_ts._bond_map(me)
                    formed = [k for k, bo in be.items() if bo > bf.get(k, 0.0)]
                    if not formed:
                        continue
                    a1, a2 = formed[0]
                    f1 = f2 = None
                    idx1 = idx2 = None
                    for fr in fs.split("."):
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
                    if f1.GetNumHeavyAtoms() + f2.GetNumHeavyAtoms() > 28 or f1.GetNumHeavyAtoms() < 2 or f2.GetNumHeavyAtoms() < 3:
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

    print(f"[TS PES v2] Running {len(tasks)} paired GFN2-xTB TS scans (<=28 heavy atoms, OMP=1, 8 workers)...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker_omp1, tasks):
            if res is not None:
                rows.append(res)
                if len(rows) % 10 == 0 or len(rows) == 1:
                    print(f"  [TS progress] converged={len(rows)} ({time.time()-t0:.1f}s)", flush=True)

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
    if len(rows) >= 24:
        TS_OUT.write_text(json.dumps({"summary": summary, "scans": rows}, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(mod_ts.SCRATCH_ROOT, ignore_errors=True)
    print(f"[TS PES v2 DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
