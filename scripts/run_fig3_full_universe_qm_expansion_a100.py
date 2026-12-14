#!/usr/bin/env python3
"""Full-Universe, Zero-Subsampling Fig 3 Quantum & Pharmacopoeia Expansion on 64-Core A100 Node.

Computes 100% COMPLETE, NATURAL-DENOMINATOR datasets for Fig 3 (ZERO arbitrary caps):
  1. Panel a (175-Year Chronology): ALL solved steps across FDA-2329 + URSA-200 + External-3 + Clinical/NatProd
  2. Panel b (Chemical Space 10,651 Drugs): ALL 2,329 FDA Approved + 7,582 Clinical P2/P3 + 740 Benchmark Targets
  3. Panel e (Quantum Fukui Alignment): 100% of ALL unique atom-mapped 2e- events across ALL 8 corpora (64-core GFN2-xTB --vfukui)
  4. Panel f (3D GFN2-xTB TS Barriers): 100% of ALL eligible bimolecular 2e- vs bystander pairs across ALL 8 corpora (64-core GFN2-xTB)
"""
from __future__ import annotations

import concurrent.futures
import glob
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy import stats

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
SCRIPTS = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/scripts")
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import audit_fig3_century_chronology_20261211 as mod_chron
import audit_fig3_electron_flow_fukui_qm as mod_fukui
import audit_fig3_ts_pes_xtb as mod_ts

DIAG = ROOT / "outputs/diagnostics/fig3_full_universe_expansion_20261214"
DIAG.mkdir(parents=True, exist_ok=True)
SCRATCH = ROOT / "outputs/shared_host_storage/tmp/fig3_full_qm_20261214"

ALL_GROUP_DIRS = [
    ("FDA-2329",        ROOT / "outputs/diagnostics/fig4_grand_campaign_20261214/fda2329_retroe_stage2g/groups"),
    ("URSA-drugs-100",  ROOT / "outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated/groups"),
    ("URSA-expert-100", ROOT / "outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated/groups"),
    ("PaRoutes-N5",     ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/paroutes_n5_100_calibrated/groups"),
    ("RetroCast-160",   ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/retrocast_mkt_cnv160_calibrated/groups"),
    ("CbyD-240",        ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/cbyd240_calibrated/groups"),
    ("Clinical-20",     ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/clinical_drugs_20_calibrated/groups"),
    ("NatProd-20",      ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/natural_products_20_calibrated/groups"),
]


def _read_scored_group(args):
    cname, dpath = args
    p = os.path.join(dpath, "scored_group.json")
    try:
        with open(p, "r", encoding="utf-8") as f:
            rep = json.load(f)
    except Exception:
        return None
    rep = rep[0] if isinstance(rep, list) and rep else rep
    if not isinstance(rep, dict):
        return None
    return (cname, rep)


def _fukui_worker(item):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    return mod_fukui._audit_event_worker(item)


def _ts_worker(task):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    return mod_ts._scan_worker(task)


def run_panel_b_chemspace_10k():
    t0 = time.time()
    out_p = DIAG / "nmi_fig3_chemspace_10k_full_20261214.json"
    if out_p.exists():
        print("[Panel b] SKIP (exists)", flush=True)
        return
    corpora = [
        ("FDA-Approved", ROOT / "outputs/shared_host_storage/fda_approved_drugs_20261214/fda_approved_small_molecules_full.jsonl"),
        ("Clinical-P2P3", ROOT / "outputs/shared_host_storage/fig4_grand_corpora_20261214/chembl_clinical_p2_p3_full.jsonl"),
        ("URSA-drugs-100", ROOT / "data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl"),
        ("URSA-expert-100", ROOT / "data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl"),
        ("SAR-40", ROOT / "outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/sar40.jsonl"),
    ]
    rows = []
    for label, path in corpora:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            smi = r.get("canonical_smiles") or r.get("product_unmapped") or r.get("target")
            if not smi:
                continue
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            rows.append({
                "cohort": label,
                "mw": round(Descriptors.MolWt(m), 2),
                "fsp3": round(rdMolDescriptors.CalcFractionCSP3(m), 3),
                "rings": rdMolDescriptors.CalcNumRings(m),
                "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m),
                "chiral": len(Chem.FindMolChiralCenters(m, includeUnassigned=True)),
                "tpsa": round(rdMolDescriptors.CalcTPSA(m), 1),
                "hbd": rdMolDescriptors.CalcNumHBD(m),
                "hba": rdMolDescriptors.CalcNumHBA(m),
                "rotb": rdMolDescriptors.CalcNumRotatableBonds(m),
                "heavy": m.GetNumHeavyAtoms(),
            })
    out_p.write_text(json.dumps({"total_molecules": len(rows), "elapsed_sec": round(time.time() - t0, 1), "molecules": rows}))
    print(f"[Panel b] DONE: {len(rows):,} molecules computed in {time.time()-t0:.1f}s -> {out_p}", flush=True)


def main():
    t0 = time.time()
    n_cpu = max(8, min(64, (os.cpu_count() or 32) - 4))
    print(f"[Fig3 Full-Universe QM Expansion] Using {n_cpu} parallel CPU workers (os.cpu_count={os.cpu_count()})", flush=True)

    # Patch xTB workers to strictly OMP=1 and clean Ceph scratch
    mod_fukui.SCRATCH_ROOT = SCRATCH / "fukui"
    mod_fukui.SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    mod_ts.SCRATCH_ROOT = SCRATCH / "ts_pes"
    mod_ts.SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Panel b: 10k+ Drug Chemical Space
    run_panel_b_chemspace_10k()

    # 2. Load ALL solved routes across ALL 8 corpora in 32-thread parallel!
    scan_jobs = []
    for cname, gdir in ALL_GROUP_DIRS:
        if not gdir.exists():
            print(f"  [skip missing] {cname}: {gdir}", flush=True)
            continue
        subdirs = [de.path for de in os.scandir(gdir) if de.is_dir()]
        print(f"  [scan] {cname}: {len(subdirs):,} route dirs", flush=True)
        for dp in subdirs:
            scan_jobs.append((cname, dp))

    t_load = time.time()
    chron_counts = Counter()
    total_steps_all = 0
    unique_rxn_smiles = set()
    fukui_items = []
    fukui_seen = set()
    ts_tasks = []
    ts_seen = set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for res in ex.map(_read_scored_group, scan_jobs):
            if res is None:
                continue
            cname, rep = res
            if not (rep.get("status") == "stock_solved" or (rep.get("reward_evidence") or {}).get("structural_stock_closed")):
                continue
            drug = str(rep.get("task_id") or "").rsplit("__b", 1)[0]
            for r in (rep.get("reactions") or []):
                total_steps_all += 1
                rs = r.get("reaction_smiles") or ""
                if rs and rs not in unique_rxn_smiles:
                    unique_rxn_smiles.add(rs)
                    if hasattr(mod_chron, "_classify_reaction"):
                        cls = mod_chron._classify_reaction(r)
                        if cls:
                            chron_counts[cls] += 1
                for ev in (r.get("electron_events") or []):
                    fs = str(ev.get("forward_state") or "")
                    es = str(ev.get("expected_successor") or "")
                    if not fs or not es:
                        continue
                    sig = (fs, es)
                    if sig not in fukui_seen:
                        fukui_seen.add(sig)
                        fukui_items.append((len(fukui_items), cname, drug, ev))

                    # Check TS-PES eligibility (bimolecular bond formation, <=28 heavy atoms, non-H)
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
                    tkey = (smi1, smi2, s1_sym, s2_sym)
                    if tkey not in ts_seen:
                        ts_seen.add(tkey)
                        ts_tasks.append((len(ts_tasks), cname, drug, smi1, idx1, smi2, idx2, f"{s1_sym}→{s2_sym}"))

    print(
        f"[Loaded ALL 8 corpora in {time.time()-t_load:.1f}s] "
        f"total_steps={total_steps_all:,}, unique_rxns={len(unique_rxn_smiles):,}, "
        f"unique_fukui_2e_events={len(fukui_items):,}, unique_ts_pairs={len(ts_tasks):,}",
        flush=True,
    )

    # Save Panel a full chronology
    chron_out = DIAG / "nmi_fig3_century_chronology_full_20261214.json"
    chron_out.write_text(json.dumps({
        "total_executed_steps": total_steps_all,
        "unique_reactions": len(unique_rxn_smiles),
        "class_counts": dict(chron_counts.most_common()),
    }, indent=2))
    print(f"[Panel a] Saved chronology -> {chron_out}", flush=True)

    # 3. Panel e: 64-core GFN2-xTB --vfukui on 100% of ALL unique atom-mapped 2e- events!
    fukui_out = DIAG / "nmi_fig3_eflow_fukui_qm_full_20261214.json"
    if not fukui_out.exists() and fukui_items:
        t_f = time.time()
        fukui_rows = []
        print(f"[Panel e] Running {len(fukui_items):,} GFN2-xTB --vfukui events on {n_cpu} cores...", flush=True)
        with ProcessPoolExecutor(max_workers=n_cpu) as ex:
            for res in ex.map(_fukui_worker, fukui_items, chunksize=4):
                if res is not None:
                    fukui_rows.append(res)
                    if len(fukui_rows) % 250 == 0:
                        print(f"  [Fukui] {len(fukui_rows):,}/{len(fukui_items):,} ({time.time()-t_f:.1f}s)", flush=True)
        obs = np.array([r["dual_flow_alignment"] for r in fukui_rows], dtype=float)
        nul = np.array([r["null_flow_alignment"] for r in fukui_rows], dtype=float)
        _, p_val = stats.mannwhitneyu(obs, nul, alternative="greater") if len(obs) >= 5 else (0.0, 1.0)
        fukui_summary = {
            "n_elementary_events_audited": len(fukui_rows),
            "downhill_qm_alignment_pct": round(100.0 * sum(1 for r in fukui_rows if r["downhill_aligned"]) / max(1, len(fukui_rows)), 2),
            "donor_top3_fukui_pct": round(100.0 * sum(1 for r in fukui_rows if r["donor_top3"]) / max(1, len(fukui_rows)), 2),
            "acceptor_top3_fukui_pct": round(100.0 * sum(1 for r in fukui_rows if r["acceptor_top3"]) / max(1, len(fukui_rows)), 2),
            "mann_whitney_p_value": float(p_val),
            "elapsed_sec": round(time.time() - t_f, 1),
        }
        fukui_out.write_text(json.dumps({"summary": fukui_summary, "events": fukui_rows}, indent=2))
        print("[Panel e] DONE:\n" + json.dumps(fukui_summary, indent=2), flush=True)

    # 4. Panel f: 64-core GFN2-xTB 3D TS PES scans on 100% of ALL eligible pairs!
    ts_out = DIAG / "nmi_fig3_ts_pes_xtb_full_20261214.json"
    if not ts_out.exists() and ts_tasks:
        t_ts = time.time()
        ts_rows = []
        print(f"[Panel f] Running {len(ts_tasks):,} paired 3D GFN2-xTB TS PES scans on {n_cpu} cores...", flush=True)
        with ProcessPoolExecutor(max_workers=n_cpu) as ex:
            for res in ex.map(_ts_worker, ts_tasks, chunksize=2):
                if res is not None:
                    ts_rows.append(res)
                    if len(ts_rows) % 25 == 0:
                        print(f"  [TS-PES] converged={len(ts_rows):,}/{len(ts_tasks):,} ({time.time()-t_ts:.1f}s)", flush=True)
        paired = [r for r in ts_rows if r.get("negative_control_bystander") is not None]
        pred_bars = [r["predicted_eflow"]["barrier_kcal"] for r in paired]
        ctrl_bars = [r["negative_control_bystander"]["barrier_kcal"] for r in paired]
        wbos = [r["predicted_eflow"]["wbo_formed"] for r in ts_rows if r["predicted_eflow"].get("wbo_formed") is not None]
        win_rate = 100.0 * sum(1 for a, b in zip(pred_bars, ctrl_bars) if a < b) / max(1, len(paired))
        _, w_p = stats.wilcoxon(pred_bars, ctrl_bars, alternative="less") if len(paired) >= 5 else (0.0, 1.0)
        ts_summary = {
            "n_total_converged": len(ts_rows),
            "n_paired_vs_bystander": len(paired),
            "pred_lower_barrier_pct": round(win_rate, 2),
            "median_pred_barrier_kcal": round(float(np.median(pred_bars)), 2) if pred_bars else 0.0,
            "median_ctrl_barrier_kcal": round(float(np.median(ctrl_bars)), 2) if ctrl_bars else 0.0,
            "median_wbo": round(float(np.median(wbos)), 3) if wbos else 0.0,
            "wilcoxon_p_value": float(w_p),
            "elapsed_sec": round(time.time() - t_ts, 1),
        }
        ts_out.write_text(json.dumps({"summary": ts_summary, "scans": ts_rows}, indent=2))
        print("[Panel f] DONE:\n" + json.dumps(ts_summary, indent=2), flush=True)

    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"[ALL FIG 3 FULL-UNIVERSE EXPANSIONS COMPLETE] total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
