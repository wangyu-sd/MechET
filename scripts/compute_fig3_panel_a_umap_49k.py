#!/usr/bin/env python3
"""Compute Full-Universe Reaction-Level DRFP UMAP + Statistical Descriptors (n=49,110 unique reactions / 158,375 steps).

Zero subsampling. Extracts every unique executed reaction across all solved corpora
(FDA-2329, URSA-drugs-100, URSA-expert-100, PaRoutes-N5, RetroCast-160, CbyD-240),
classifies into the 12 emergent named reaction families (1850-2025, 0 templates),
computes 512-dim signed Morgan count reaction difference fingerprints (DRFP-style),
molecular/mechanistic statistical descriptors, and 2D UMAP manifold coordinates.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, AllChem, rdMolDescriptors
from sklearn.decomposition import PCA
import umap

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
SCRIPTS = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/scripts")
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import audit_fig3_century_chronology_20261211 as mod_chron

OUT_DIR = ROOT / "outputs/diagnostics/fig3_full_universe_expansion_20261214"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_NPZ = OUT_DIR / "nmi_fig3_panel_a_umap_49k_20261214.npz"
OUT_JSON = OUT_DIR / "nmi_fig3_panel_a_umap_49k_summary_20261214.json"

ALL_GROUP_DIRS = [
    ("FDA-2329",        ROOT / "outputs/diagnostics/fig4_grand_campaign_20261214/fda2329_retroe_stage2g/groups"),
    ("URSA-drugs-100",  ROOT / "outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated/groups"),
    ("URSA-expert-100", ROOT / "outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated/groups"),
    ("PaRoutes-N5",     ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/paroutes_n5_100_calibrated/groups"),
    ("RetroCast-160",   ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/retrocast_mkt_cnv160_calibrated/groups"),
    ("CbyD-240",        ROOT / "outputs/diagnostics/qwen3_8b_fig2_external3_20261207/cbyd240_calibrated/groups"),
]

FAMILY_NAMES = [x[0] for x in mod_chron.LANDMARKS]
FAMILY_TO_IDX = {name: i for i, name in enumerate(FAMILY_NAMES)}
FAMILY_META = {
    name: {"year": yr, "nobel": nobel, "desc": desc}
    for name, yr, nobel, desc in mod_chron.LANDMARKS
}

FP_DIM = 512


def _read_scored_group(dpath: str):
    p = os.path.join(dpath, "scored_group.json")
    try:
        with open(p, "r", encoding="utf-8") as f:
            rep = json.load(f)
    except Exception:
        return None
    rep = rep[0] if isinstance(rep, list) and rep else rep
    if not isinstance(rep, dict):
        return None
    if not (rep.get("status") == "stock_solved" or (rep.get("reward_evidence") or {}).get("structural_stock_closed")):
        return None
    out = []
    for r in (rep.get("reactions") or []):
        rs = r.get("reaction_smiles") or ""
        if not rs or ">>" not in rs:
            continue
        n2e = len(r.get("electron_events") or [])
        out.append((rs, n2e))
    return out


def _morgan_count_vec(mol, nbits: int = FP_DIM) -> np.ndarray:
    v = np.zeros(nbits, dtype=np.float32)
    if mol is None:
        return v
    fp = AllChem.GetHashedMorganFingerprint(mol, radius=2, nBits=nbits)
    for k, val in fp.GetNonzeroElements().items():
        v[k] = float(val)
    return v


def _featurize_chunk(chunk):
    """Process a chunk of (rs, exec_cnt, mean_n2e) in a worker process."""
    n = len(chunk)
    fps = np.zeros((n, FP_DIM), dtype=np.float32)
    fam_idx = np.full(n, -1, dtype=np.int16)
    exec_cnt = np.zeros(n, dtype=np.int32)
    mean_n2e = np.zeros(n, dtype=np.float32)
    prod_mw = np.zeros(n, dtype=np.float32)
    prod_heavy = np.zeros(n, dtype=np.float32)
    prod_fsp3 = np.zeros(n, dtype=np.float32)
    prod_hetero = np.zeros(n, dtype=np.float32)
    prod_rings = np.zeros(n, dtype=np.float32)
    delta_heavy = np.zeros(n, dtype=np.float32)
    valid = np.zeros(n, dtype=np.bool_)

    for i, (rs, cnt, n2e) in enumerate(chunk):
        parts = rs.split(">>")
        if len(parts) != 2:
            continue
        lhs, rhs = parts[0].strip(), parts[1].strip()
        if not lhs or not rhs:
            continue
        prec_smis = [s for s in lhs.split(".") if s]
        mp = Chem.MolFromSmiles(rhs)
        mr = Chem.MolFromSmiles(lhs)
        if mp is None or mr is None:
            continue

        cls = mod_chron.classify_reaction(rhs, prec_smis)
        fam_idx[i] = FAMILY_TO_IDX.get(cls, -1) if cls else -1
        exec_cnt[i] = cnt
        mean_n2e[i] = n2e

        # Reaction difference fingerprint (DRFP-style)
        fps[i] = _morgan_count_vec(mp) - _morgan_count_vec(mr)

        # Statistical chemical descriptors
        prod_mw[i] = float(Descriptors.MolWt(mp))
        ph = float(mp.GetNumHeavyAtoms())
        prod_heavy[i] = ph
        prod_fsp3[i] = float(rdMolDescriptors.CalcFractionCSP3(mp))
        prod_hetero[i] = float(rdMolDescriptors.CalcNumHeteroatoms(mp))
        prod_rings[i] = float(rdMolDescriptors.CalcNumRings(mp))

        # Convergent fragment gain: product heavy - max reactant heavy
        max_rh = 0.0
        for ps in prec_smis:
            pm = Chem.MolFromSmiles(ps)
            if pm is not None:
                h = float(pm.GetNumHeavyAtoms())
                if h > max_rh:
                    max_rh = h
        delta_heavy[i] = ph - max_rh
        valid[i] = True

    return (
        valid, fps, fam_idx, exec_cnt, mean_n2e,
        prod_mw, prod_heavy, prod_fsp3, prod_hetero, prod_rings, delta_heavy
    )


def main():
    t0 = time.time()
    scan_dirs = []
    for cname, gdir in ALL_GROUP_DIRS:
        if not gdir.exists():
            continue
        subdirs = [de.path for de in os.scandir(gdir) if de.is_dir()]
        print(f"[scan] {cname}: {len(subdirs):,} route dirs", flush=True)
        scan_dirs.extend(subdirs)

    rxn_exec = Counter()
    rxn_n2e_sum = defaultdict(float)
    total_steps = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for res in ex.map(_read_scored_group, scan_dirs):
            if not res:
                continue
            for rs, n2e in res:
                total_steps += 1
                rxn_exec[rs] += 1
                rxn_n2e_sum[rs] += n2e

    items = [(rs, cnt, rxn_n2e_sum[rs] / cnt) for rs, cnt in rxn_exec.items()]
    print(f"[loaded in {time.time()-t0:.1f}s] total_steps={total_steps:,}, unique_rxns={len(items):,}", flush=True)

    # Parallel featurization
    t1 = time.time()
    n_workers = max(4, min(24, (os.cpu_count() or 16) - 2))
    chunk_size = max(200, (len(items) + n_workers - 1) // n_workers)
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for r in ex.map(_featurize_chunk, chunks):
            results.append(r)

    valid = np.concatenate([r[0] for r in results])
    fps = np.concatenate([r[1] for r in results])[valid]
    fam_idx = np.concatenate([r[2] for r in results])[valid]
    exec_cnt = np.concatenate([r[3] for r in results])[valid]
    mean_n2e = np.concatenate([r[4] for r in results])[valid]
    prod_mw = np.concatenate([r[5] for r in results])[valid]
    prod_heavy = np.concatenate([r[6] for r in results])[valid]
    prod_fsp3 = np.concatenate([r[7] for r in results])[valid]
    prod_hetero = np.concatenate([r[8] for r in results])[valid]
    prod_rings = np.concatenate([r[9] for r in results])[valid]
    delta_heavy = np.concatenate([r[10] for r in results])[valid]

    print(f"[featurized {len(fps):,} valid rxns in {time.time()-t1:.1f}s] running PCA(40) -> UMAP(2D)...", flush=True)

    # Normalize & PCA(40) -> UMAP(2D)
    t2 = time.time()
    norms = np.linalg.norm(fps, axis=1, keepdims=True)
    fps_norm = np.divide(fps, np.maximum(norms, 1e-6))
    pca = PCA(n_components=40, random_state=42)
    X_pca = pca.fit_transform(fps_norm).astype(np.float32)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.18,
        metric="cosine",
        random_state=42,
        low_memory=True,
        verbose=False,
    )
    coords = reducer.fit_transform(X_pca).astype(np.float32)
    print(f"[UMAP DONE in {time.time()-t2:.1f}s] shape={coords.shape}", flush=True)

    # Save compressed NPZ
    np.savez_compressed(
        OUT_NPZ,
        umap_x=coords[:, 0],
        umap_y=coords[:, 1],
        fam_idx=fam_idx,
        exec_cnt=exec_cnt,
        mean_n2e=mean_n2e,
        prod_mw=prod_mw,
        prod_heavy=prod_heavy,
        prod_fsp3=prod_fsp3,
        prod_hetero=prod_hetero,
        prod_rings=prod_rings,
        delta_heavy=delta_heavy,
    )

    # Compute per-family exact summary stats
    fam_stats = []
    for idx, name in enumerate(FAMILY_NAMES):
        mask = fam_idx == idx
        if not np.any(mask):
            continue
        w = exec_cnt[mask].astype(np.float64)
        fam_stats.append({
            "idx": idx,
            "name": name,
            "year": FAMILY_META[name]["year"],
            "nobel": FAMILY_META[name]["nobel"],
            "desc": FAMILY_META[name]["desc"],
            "n_unique": int(mask.sum()),
            "n_executed": int(w.sum()),
            "umap_cx": float(np.median(coords[mask, 0])),
            "umap_cy": float(np.median(coords[mask, 1])),
            "mean_mw": float(np.mean(prod_mw[mask])),
            "median_mw": float(np.median(prod_mw[mask])),
            "iqr_mw": [float(np.percentile(prod_mw[mask], 25)), float(np.percentile(prod_mw[mask], 75))],
            "mean_heavy": float(np.mean(prod_heavy[mask])),
            "mean_fsp3": float(np.mean(prod_fsp3[mask])),
            "median_fsp3": float(np.median(prod_fsp3[mask])),
            "iqr_fsp3": [float(np.percentile(prod_fsp3[mask], 25)), float(np.percentile(prod_fsp3[mask], 75))],
            "mean_hetero": float(np.mean(prod_hetero[mask])),
            "mean_rings": float(np.mean(prod_rings[mask])),
            "mean_delta_heavy": float(np.mean(delta_heavy[mask])),
            "mean_n2e": float(np.mean(mean_n2e[mask])),
        })

    summary = {
        "total_executed_steps": int(total_steps),
        "total_unique_reactions": int(len(fps)),
        "classified_unique_reactions": int((fam_idx >= 0).sum()),
        "classified_executed_steps": int(exec_cnt[fam_idx >= 0].sum()),
        "pca_explained_var_40": float(np.sum(pca.explained_variance_ratio_)),
        "elapsed_sec": round(time.time() - t0, 1),
        "families": fam_stats,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"[SAVED] {OUT_NPZ} & {OUT_JSON} (total {time.time()-t0:.1f}s)", flush=True)
    for fs in sorted(fam_stats, key=lambda x: -x["n_executed"]):
        print(
            f"  {fs['name']:24s} | exec={fs['n_executed']:6,d} | uniq={fs['n_unique']:5,d} | "
            f"MW={fs['mean_mw']:5.1f} | Fsp3={fs['mean_fsp3']:.3f} | dHA={fs['mean_delta_heavy']:+4.1f} | "
            f"2e={fs['mean_n2e']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
