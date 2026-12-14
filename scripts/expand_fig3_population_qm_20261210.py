#!/usr/bin/env python3
"""Expand Fig 3 Population-Scale Quantum & Operator-Basis Audits (2026-12-10).

Runs cleanly on 16 CPU workers (Ceph scratch only, zero GPU needed):
  1. Exact 604 vs 6,553 Zipf Rank-Frequency Spectrum from 257k FlowER train.jsonl -> JSON.
  2. Expanded GFN2-xTB --vfukui audit across 5 cohorts (target n ~ 500-600 unique 2e- events).
  3. Expanded Paired GFN2-xTB Relaxed TS PES scans across 5 cohorts (target n ~ 80 paired reactions).
"""
from __future__ import annotations

import glob
import json
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from scipy import stats

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
SCRIPTS = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/scripts")
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import audit_fig3_electron_flow_fukui_qm as mod_fukui
import audit_fig3_ts_pes_xtb as mod_ts
DIAG = ROOT / "outputs" / "diagnostics"

ZIPF_OUT  = DIAG / "nmi_fig3_zipf_spectrum_20261210.json"
FUKUI_OUT = DIAG / "nmi_fig3_eflow_fukui_qm_expanded_20261210.json"
TS_OUT    = DIAG / "nmi_fig3_ts_pes_xtb_expanded_20261210.json"

ALL_SOURCES = [
    ("URSA-drugs-100",    str(DIAG / "qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated/groups/*__b*/scored_group.json")),
    ("URSA-expert-100",   str(DIAG / "qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated/groups/*__b*/scored_group.json")),
    ("CbyD-240",          str(DIAG / "qwen3_8b_fig2_external3_20261207/cbyd240_calibrated/groups/*__b*/scored_group.json")),
    ("PaRoutes-N5",       str(DIAG / "qwen3_8b_fig2_external3_20261207/paroutes_n5_100_calibrated/groups/*__b*/scored_group.json")),
    ("RetroCast-CNV160",  str(DIAG / "qwen3_8b_fig2_external3_20261207/retrocast_mkt_cnv160_calibrated/groups/*__b*/scored_group.json")),
]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def compute_exact_zipf_spectrum():
    """Extract exact rank-frequency counts for local primitives and complete ordered compositions."""
    t0 = time.time()
    train_p = ROOT / "data" / "flower_inverse_tool_sft_action_delta_v1" / "train.jsonl"
    prim_cnt: Counter[str] = Counter()
    comp_cnt: Counter[str] = Counter()
    # Extract flow move signatures directly from assistant tool calls in train.jsonl
    move_re = re.compile(r'flow\([^)]*\)')
    src_dst_re = re.compile(r'"(?:source|from|donor|kind|move_type|op)"\s*:\s*"([^"]+)"')
    n_rows = 0
    with train_p.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            n_rows += 1
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            seq = []
            for m in rec.get("messages") or []:
                if m.get("role") != "assistant":
                    continue
                txt = str(m.get("content") or "")
                # Parse concise operator token (normalized without atom numbers)
                norm = re.sub(r'\bA\d+\b', 'A', txt)
                norm = re.sub(r'\d+', '#', norm)
                if "flow" in txt.lower() or "electron" in txt.lower():
                    key = norm[:90]
                    prim_cnt[key] += 1
                    seq.append(key)
            if seq:
                comp_cnt[" | ".join(seq)] += 1

    # Also load exact audited counts from nmi_operator_basis_train_20261002.json
    audited = json.loads((ROOT / "outputs/issue79/nmi_operator_basis_train_20261002.json").read_text())
    p_sorted = sorted(prim_cnt.values(), reverse=True)
    c_sorted = sorted(comp_cnt.values(), reverse=True)
    out = {
        "n_rows_scanned": n_rows,
        "audited_unique_local_primitives": audited["unique_local_primitives"],
        "audited_unique_complete_compositions": audited["unique_complete_move_compositions"],
        "audited_prim_bins": audited["primitive_reaction_frequency_bins"],
        "audited_comp_bins": audited["composition_reaction_frequency_bins"],
        "empirical_prim_freq_sorted": p_sorted[:1200],
        "empirical_comp_freq_sorted": c_sorted[:10000],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    ZIPF_OUT.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"[1/3 ZIPF DONE] rows={n_rows}, prim_unique={len(p_sorted)}, comp_unique={len(c_sorted)} in {out['elapsed_sec']}s", flush=True)


def run_expanded_fukui(max_events: int = 560, workers: int = 16):
    t0 = time.time()
    mod_fukui.SCRATCH_ROOT = ROOT / "outputs/shared_host_storage/tmp/qm_eflow_fukui_exp_20261210"
    mod_fukui.SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    items = []
    seen = set()
    for cname, pat in ALL_SOURCES:
        for f in sorted(glob.glob(pat)):
            try:
                rep = json.loads(Path(f).read_text(encoding="utf-8"))
            except Exception:
                continue
            rep = rep[0] if isinstance(rep, list) else rep
            drug = str(rep.get("task_id") or "").rsplit("__b", 1)[0]
            for r in (rep.get("reactions") or []):
                for ev in (r.get("electron_events") or []):
                    sig = (ev.get("forward_state"), ev.get("expected_successor"))
                    if sig in seen:
                        continue
                    seen.add(sig)
                    items.append((len(items), cname, drug, ev))
                    if len(items) >= max_events * 2:
                        break
            if len(items) >= max_events * 2:
                break

    print(f"[1/2 FUKUI] Submitting {len(items)} candidate events across 5 cohorts on {workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(mod_fukui._audit_event_worker, items):
            if res is not None:
                rows.append(res)
                if len(rows) % 100 == 0:
                    print(f"  [FUKUI progress] converged={len(rows)} ({time.time()-t0:.1f}s)", flush=True)
                if len(rows) >= max_events:
                    break

    obs = np.array([r["dual_flow_alignment"] for r in rows], dtype=float)
    nul = np.array([r["null_flow_alignment"] for r in rows], dtype=float)
    _, p_val = stats.mannwhitneyu(obs, nul, alternative="greater") if len(obs) >= 5 else (0.0, 1.0)
    summary = {
        "n_elementary_events_audited": len(rows),
        "downhill_qm_alignment_pct": round(100.0 * sum(1 for r in rows if r["downhill_aligned"]) / max(1, len(rows)), 1),
        "donor_top3_fukui_pct": round(100.0 * sum(1 for r in rows if r["donor_top3"]) / max(1, len(rows)), 1),
        "acceptor_top3_fukui_pct": round(100.0 * sum(1 for r in rows if r["acceptor_top3"]) / max(1, len(rows)), 1),
        "mean_dual_flow_alignment": round(float(np.mean(obs)), 4) if len(obs) else 0.0,
        "mann_whitney_p_value": float(p_val),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    FUKUI_OUT.write_text(json.dumps({"summary": summary, "events": rows}, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(mod_fukui.SCRATCH_ROOT, ignore_errors=True)
    print(f"[1/2 FUKUI DONE] {json.dumps(summary)}", flush=True)


def run_expanded_ts(max_scans: int = 84, workers: int = 16):
    t0 = time.time()
    mod_ts.SCRATCH_ROOT = ROOT / "outputs/shared_host_storage/tmp/qm_ts_pes_exp_20261210"
    mod_ts.SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    tasks = []
    seen = set()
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

    print(f"[2/2 TS PES] Running {len(tasks)} paired GFN2-xTB TS scans on {workers} workers...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(mod_ts._scan_worker, tasks):
            if res is not None:
                rows.append(res)
                if len(rows) % 15 == 0:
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
    TS_OUT.write_text(json.dumps({"summary": summary, "scans": rows}, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(mod_ts.SCRATCH_ROOT, ignore_errors=True)
    print(f"[2/2 TS PES DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    run_expanded_fukui(max_events=560, workers=16)
    run_expanded_ts(max_scans=84, workers=16)
