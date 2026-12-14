#!/usr/bin/env python3
"""Full-scale parallel ChemCensor-DB-U3, FG-incompatibility, PG-free, ATC & temporal audit on all 2,329 FDA drugs."""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rdkit import Chem

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics/fig4_grand_campaign_20261214"
FDA_META = ROOT / "outputs/shared_host_storage/fda_approved_drugs_20261214/fda_approved_small_molecules_full.jsonl"
DB_PATH = ROOT / "outputs/shared_host_storage/ursa_data/ChemCensor-DB-U3.sqlite"
OUT_JSON = DIAG / "fda2329_grand_chemcensor_audit_20261214.json"
OUT_RXN_CACHE = DIAG / "fda2329_chemcensor_rxn_cache_20261214.json"

ARMS = {
    "Retro-E-Plan (Co-Evolved)": DIAG / "fda2329_retroe_stage2g/groups",
    "Pure RetroChimera+Retro*": DIAG / "fda2329_pure_rc_retrostar/groups",
}

FG_SMARTS = {
    "Free Amine": "[NX3;H2,H1;!$(NC=O);!$(NS=O)]",
    "Phenol / OH": "[OX2H][c,C]",
    "Aldehyde / Ketone": "[CX3](=O)[#6,#1]",
    "Ester / Amide": "[CX3](=O)[OX2,NX3]",
    "Acetal / Ketal": "[CX4]([OX2])([OX2])",
    "Michael Acceptor": "[CX3]=[CX3]-[CX3]=O",
    "Epoxide / Aziridine": "[OX2,NX3]1[CX4][CX4]1",
    "Heteroaryl Halide": "[c;r5,r6][F,Cl,Br,I]",
    "Carboxylic Acid": "[CX3](=O)[OX2H1]",
    "Sulfonamide / Sulfone": "[SX4](=O)(=O)[#7,#6]",
}

PG_SMARTS = {
    "Boc": "CC(C)(C)OC(=O)[#7,#8]",
    "Cbz": "O=C(OCc1ccccc1)[#7,#8]",
    "Fmoc": "O=C(OCC1c2ccccc2-c2ccccc12)[#7]",
    "Silyl_PG": "[Si]([#6])([#6])([#6])[OX2]",
    "THP_MOM": "[OX2][CH2,CH1]([OX2])[#6]",
    "Tosyl_Mesyl": "[SX4](=O)(=O)([#7,#8])[c,C]",
}

_WORKER_CENSOR = None


def _init_worker(db_path_str: str):
    global _WORKER_CENSOR
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    from chemcensor import ChemCensor, ChemCensorConfig
    _WORKER_CENSOR = ChemCensor(db_path=db_path_str, config=ChemCensorConfig(use_cpu=True))


def _score_chunk(rxn_list: list[str]) -> list[tuple[str, bool, bool]]:
    res = []
    for rs in rxn_list:
        try:
            ev = _WORKER_CENSOR.evaluate(rs)
            s1 = bool(ev.select(False))
            s2 = bool(ev.select(True))
        except Exception:
            s1, s2 = False, False
        res.append((rs, s1, s2))
    return res


def load_top_k_routes(groups_dir: Path, top_k: int = 4) -> dict[str, list[dict[str, Any]]]:
    def _read_one(dir_path: str):
        p = os.path.join(dir_path, "scored_group.json")
        try:
            with open(p, "r") as f:
                data = json.load(f)
        except Exception:
            return []
        entries = data if isinstance(data, list) else data.get("routes", [])
        parent_name = os.path.basename(dir_path)
        items = []
        for e in entries:
            if not (
                e.get("status") == "stock_solved"
                or (e.get("reward_evidence") or {}).get("structural_stock_closed")
            ):
                continue
            tid = str(e.get("task_id") or parent_name).split("__b")[0]
            ev = e.get("reward_evidence") or {}
            cost = float(ev.get("triple_gate_cost", 1e9))
            rxns = e.get("reactions") or []
            rxn_list = []
            n_elec_steps = 0
            for rx in rxns:
                rs = rx.get("reaction_smiles")
                if not rs and rx.get("precursors") and rx.get("product"):
                    rs = ".".join(rx["precursors"]) + ">>" + rx["product"]
                if rs:
                    rxn_list.append(rs)
                if rx.get("electron_events"):
                    n_elec_steps += 1
            if not rxn_list:
                continue
            items.append((tid, {
                "cost": cost,
                "n_steps": len(rxn_list),
                "rxn_smiles": rxn_list,
                "n_elec_steps": n_elec_steps,
                "leaves": e.get("stock_leaves") or [],
            }))
        return items

    subdirs = [de.path for de in os.scandir(groups_dir) if de.is_dir()]
    per_drug: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for batch in ex.map(_read_one, subdirs):
            for tid, item in batch:
                per_drug[tid].append(item)
    out = {}
    for tid, rts in per_drug.items():
        rts.sort(key=lambda x: (x["cost"], x["n_steps"]))
        out[tid] = rts[:top_k]
    return out


def detect_pg_churn(target_smi: str, rxn_smiles_list: list[str], pg_mols: dict[str, Any]) -> bool:
    """True if an intermediate introduces a protecting group absent in the final target."""
    t_mol = Chem.MolFromSmiles(target_smi)
    if t_mol is None:
        return False
    target_pgs = {k for k, p in pg_mols.items() if t_mol.HasSubstructMatch(p)}
    for rs in rxn_smiles_list:
        if ">>" not in rs:
            continue
        lhs, rhs = rs.split(">>", 1)
        for side in (lhs, rhs):
            for frag in side.split("."):
                m = Chem.MolFromSmiles(frag)
                if m is None:
                    continue
                for k, p in pg_mols.items():
                    if k not in target_pgs and m.HasSubstructMatch(p):
                        return True
    return False


def main():
    t0 = time.time()
    fda_rows = [json.loads(l) for l in FDA_META.read_text().splitlines() if l.strip()]
    meta_by_tid = {}
    fg_mols = {k: Chem.MolFromSmarts(v) for k, v in FG_SMARTS.items()}
    pg_mols = {k: Chem.MolFromSmarts(v) for k, v in PG_SMARTS.items()}

    for idx, r in enumerate(fda_rows):
        tid = f"fda_{idx:04d}_{r['chembl_id']}"
        mol = Chem.MolFromSmiles(r["canonical_smiles"])
        fgs = [k for k, p in fg_mols.items() if mol is not None and mol.HasSubstructMatch(p)]
        r["task_id"] = tid
        r["fgs"] = fgs
        meta_by_tid[tid] = r

    routes_cache = DIAG / "fda2329_top4_routes_cache_20261214.json"
    if routes_cache.exists():
        arm_routes = json.loads(routes_cache.read_text())
        uniq_rxns = {
            rs
            for rmap in arm_routes.values()
            for rts in rmap.values()
            for rt in rts
            for rs in rt["rxn_smiles"]
        }
        print(f"[load-cache] loaded {len(uniq_rxns):,} unique rxns from {routes_cache}", flush=True)
    else:
        arm_routes = {}
        uniq_rxns: set[str] = set()
        for name, gdir in ARMS.items():
            t_a = time.time()
            rmap = load_top_k_routes(gdir, top_k=4)
            arm_routes[name] = rmap
            for rts in rmap.values():
                for rt in rts:
                    uniq_rxns.update(rt["rxn_smiles"])
            print(f"[load] {name}: {len(rmap)} solved drugs ({time.time()-t_a:.1f}s)", flush=True)
        routes_cache.write_text(json.dumps(arm_routes))

    # Load existing cache if any
    rxn_scores: dict[str, dict[str, bool]] = {}
    if OUT_RXN_CACHE.exists():
        try:
            rxn_scores = json.loads(OUT_RXN_CACHE.read_text())
        except Exception:
            rxn_scores = {}

    todo = sorted(uniq_rxns - set(rxn_scores.keys()))
    print(f"[ChemCensor-DB-U3] total unique rxns={len(uniq_rxns):,}, cached={len(rxn_scores):,}, to_score={len(todo):,}", flush=True)

    if todo:
        n_workers = 4
        chunk_size = 50
        chunks = [todo[i : i + chunk_size] for i in range(0, len(todo), chunk_size)]
        done_cnt = 0
        with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(str(DB_PATH),)) as pool:
            for chunk_res in pool.imap_unordered(_score_chunk, chunks):
                for rs, s1, s2 in chunk_res:
                    rxn_scores[rs] = {"solv1": s1, "solv2": s2}
                done_cnt += len(chunk_res)
                if done_cnt % 500 < len(chunk_res) or done_cnt == len(todo):
                    print(f"  ChemCensor scored {done_cnt:,}/{len(todo):,} ({time.time()-t0:.1f}s)", flush=True)
                    if done_cnt % 2000 < len(chunk_res):
                        OUT_RXN_CACHE.write_text(json.dumps(rxn_scores))
        OUT_RXN_CACHE.write_text(json.dumps(rxn_scores))

    # Evaluate per-drug metrics for both arms (B<=4 protocol: pick highest-ranked Solv-2 route if any, else top-1)
    per_arm_drug_res: dict[str, dict[str, dict[str, Any]]] = {}
    arm_summaries = {}

    for name, rmap in arm_routes.items():
        dres = {}
        n_solved = 0
        n_s1 = 0
        n_s2 = 0
        n_pg_free = 0
        n_elec_routes = 0
        steps_list = []
        rxn_s1_cnt = 0
        rxn_s2_cnt = 0
        rxn_tot = 0

        for tid, meta in meta_by_tid.items():
            rts = rmap.get(tid, [])
            if not rts:
                dres[tid] = {"solved": False, "solv1": False, "solv2": False, "pg_free": False, "n_steps": None}
                continue
            n_solved += 1
            best_rt = None
            for rt in rts:
                s2_ok = all(rxn_scores.get(rs, {}).get("solv2", False) for rs in rt["rxn_smiles"])
                if s2_ok:
                    best_rt = rt
                    break
            if best_rt is None:
                for rt in rts:
                    s1_ok = all(rxn_scores.get(rs, {}).get("solv1", False) for rs in rt["rxn_smiles"])
                    if s1_ok:
                        best_rt = rt
                        break
            if best_rt is None:
                best_rt = rts[0]

            s1_ok = all(rxn_scores.get(rs, {}).get("solv1", False) for rs in best_rt["rxn_smiles"])
            s2_ok = all(rxn_scores.get(rs, {}).get("solv2", False) for rs in best_rt["rxn_smiles"])
            pg_churn = detect_pg_churn(meta["canonical_smiles"], best_rt["rxn_smiles"], pg_mols)
            pg_free = not pg_churn
            if s1_ok:
                n_s1 += 1
            if s2_ok:
                n_s2 += 1
            if pg_free:
                n_pg_free += 1
            if best_rt["n_elec_steps"] > 0:
                n_elec_routes += 1
            steps_list.append(best_rt["n_steps"])
            for rs in best_rt["rxn_smiles"]:
                rxn_tot += 1
                if rxn_scores.get(rs, {}).get("solv1", False):
                    rxn_s1_cnt += 1
                if rxn_scores.get(rs, {}).get("solv2", False):
                    rxn_s2_cnt += 1
            dres[tid] = {
                "solved": True,
                "solv1": s1_ok,
                "solv2": s2_ok,
                "pg_free": pg_free,
                "n_steps": best_rt["n_steps"],
                "n_elec_steps": best_rt["n_elec_steps"],
            }

        per_arm_drug_res[name] = dres
        n_total = len(meta_by_tid)
        non_stock_tids = [t for t, m in meta_by_tid.items() if not m["in_pr109_stock"]]
        recent_tids = [t for t, m in meta_by_tid.items() if (m.get("first_approval") or 0) >= 2015]
        arm_summaries[name] = {
            "n_total": n_total,
            "solved": n_solved,
            "solved_pct": round(100.0 * n_solved / n_total, 2),
            "solv1_drugs": n_s1,
            "solv1_pct": round(100.0 * n_s1 / n_total, 2),
            "solv2_drugs": n_s2,
            "solv2_pct": round(100.0 * n_s2 / n_total, 2),
            "pg_free_among_solved_pct": round(100.0 * n_pg_free / max(1, n_solved), 2),
            "elec_mechanistic_routes": n_elec_routes,
            "mean_steps": round(sum(steps_list) / max(1, len(steps_list)), 3),
            "rxn_level_total": rxn_tot,
            "rxn_level_solv1_pct": round(100.0 * rxn_s1_cnt / max(1, rxn_tot), 2),
            "rxn_level_solv2_pct": round(100.0 * rxn_s2_cnt / max(1, rxn_tot), 2),
            "non_stock_928_solved_pct": round(100.0 * sum(1 for t in non_stock_tids if dres[t]["solved"]) / len(non_stock_tids), 2),
            "non_stock_928_solv2_pct": round(100.0 * sum(1 for t in non_stock_tids if dres[t]["solv2"]) / len(non_stock_tids), 2),
            "recent_2015_336_solved_pct": round(100.0 * sum(1 for t in recent_tids if dres[t]["solved"]) / len(recent_tids), 2),
            "recent_2015_336_solv2_pct": round(100.0 * sum(1 for t in recent_tids if dres[t]["solv2"]) / len(recent_tids), 2),
        }

    # Paired McNemar on Solv-2 across all 2,329 FDA drugs
    a_name = "Retro-E-Plan (Co-Evolved)"
    b_name = "Pure RetroChimera+Retro*"
    a_wins = sum(1 for t in meta_by_tid if per_arm_drug_res[a_name][t]["solv2"] and not per_arm_drug_res[b_name][t]["solv2"])
    b_wins = sum(1 for t in meta_by_tid if per_arm_drug_res[b_name][t]["solv2"] and not per_arm_drug_res[a_name][t]["solv2"])
    mcnemar_chi2 = ((abs(a_wins - b_wins) - 1) ** 2) / max(1, (a_wins + b_wins))

    # ATC-14 breakdown
    atc_table = {}
    for atc_code in sorted({c for m in meta_by_tid.values() for c in (m["atc_level1"] or ["Unclassified"])}):
        tids = [t for t, m in meta_by_tid.items() if atc_code in (m["atc_level1"] or ["Unclassified"])]
        atc_table[atc_code] = {
            "n": len(tids),
            "retroe_solv2_pct": round(100.0 * sum(1 for t in tids if per_arm_drug_res[a_name][t]["solv2"]) / len(tids), 2),
            "rc_solv2_pct": round(100.0 * sum(1 for t in tids if per_arm_drug_res[b_name][t]["solv2"]) / len(tids), 2),
        }

    # FG-Incompatibility breakdown
    fg_table = {}
    for fg in FG_SMARTS:
        tids = [t for t, m in meta_by_tid.items() if fg in m["fgs"]]
        if not tids:
            continue
        fg_table[fg] = {
            "n": len(tids),
            "retroe_solv2_pct": round(100.0 * sum(1 for t in tids if per_arm_drug_res[a_name][t]["solv2"]) / len(tids), 2),
            "rc_solv2_pct": round(100.0 * sum(1 for t in tids if per_arm_drug_res[b_name][t]["solv2"]) / len(tids), 2),
        }

    # Temporal era breakdown
    eras = [
        ("<=1979", lambda y: y is not None and y <= 1979),
        ("1980-1999", lambda y: y is not None and 1980 <= y <= 1999),
        ("2000-2014", lambda y: y is not None and 2000 <= y <= 2014),
        ("2015-2025", lambda y: y is not None and y >= 2015),
    ]
    temporal_table = {}
    for elabel, fn in eras:
        tids = [t for t, m in meta_by_tid.items() if fn(m.get("first_approval"))]
        temporal_table[elabel] = {
            "n": len(tids),
            "retroe_solved_pct": round(100.0 * sum(1 for t in tids if per_arm_drug_res[a_name][t]["solved"]) / max(1, len(tids)), 2),
            "rc_solved_pct": round(100.0 * sum(1 for t in tids if per_arm_drug_res[b_name][t]["solved"]) / max(1, len(tids)), 2),
            "retroe_solv2_pct": round(100.0 * sum(1 for t in tids if per_arm_drug_res[a_name][t]["solv2"]) / max(1, len(tids)), 2),
            "rc_solv2_pct": round(100.0 * sum(1 for t in tids if per_arm_drug_res[b_name][t]["solv2"]) / max(1, len(tids)), 2),
        }

    out = {
        "total_unique_rxns_scored": len(uniq_rxns),
        "elapsed_seconds": round(time.time() - t0, 1),
        "arm_summaries": arm_summaries,
        "paired_mcnemar_solv2": {"retroe_only": a_wins, "rc_only": b_wins, "chi2": round(mcnemar_chi2, 3)},
        "temporal_era_table": temporal_table,
        "atc14_table": atc_table,
        "fg_incompatibility_table": fg_table,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
