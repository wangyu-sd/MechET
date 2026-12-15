#!/usr/bin/env python3
"""Build the Clean v2 Unified Multi-Domain Stage-2 Post-Training Dataset for Retro-E-Plan.

Applies every scientific & software-engineering quality gate from the 3-expert audit:
  1. Quarantines forward-only %ee datasets without ground-truth chiral product SMILES
     (`asymmetric_art`, `asymmetric_hydrogenation`) so the model never retrosynthesizes
     starting alkenes or BINOL ligands.
  2. Filters out degenerate identity reactions (`reactants == products`), open-shell
     radical target fragments (`has_radicals=True`), and micro-fragments (`MW < 100`)
     from retrosynthesis tree targets.
  3. Filters Rhea biocatalysis reactions to clean, neutral, drug-like organic targets
     (excluding ATP/ADP/AMP/NAD(P)(H)/CoA/phosphate cofactors & physiological ions).
  4. Ingests all 99 real unsolved FDA physics-boundary drug targets (bridged cages,
     macrocycles >= 12, poly-chiral/glycosides) from the FDA-2329 pharmacopoeia audit.
  5. Guarantees non-empty `task_id` and active 4-domain schema alignment.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

DEFAULT_CORPORA_ROOT = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/frontier_reaction_corpora_20261215"
)
DEFAULT_STAGE2F_ROOTS = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/data/rl_high_quality_20261206/stage2f_frontier_hard_curriculum.jsonl"
)
DEFAULT_FDA_META = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/fda_approved_drugs_20261214/fda_approved_small_molecules_full.jsonl"
)
DEFAULT_V20_CACHE = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig4_grand_campaign_20261214/fda2329_fig4_v20_plot_cache.json"
)
DEFAULT_OUT_DIR = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261215_v3"
)

# Substructure/formula tokens for biochemical cofactors & inorganic phosphates to exclude from Rhea targets
_COFACTOR_SMARTS = [
    Chem.MolFromSmarts("c1nc(N)c2ncn([C@@H]3O[C@H](COP(=O)(O)OP(=O))C(O)C3O)c2n1"),  # ADP/ATP/NAD adenine-diphosphate
    Chem.MolFromSmarts("P(=O)(O)OP(=O)"),  # pyrophosphate / nucleoside polyphosphate
]


def _is_cofactor_or_charged_salt(mol: Chem.Mol) -> bool:
    if Chem.GetFormalCharge(mol) != 0:
        return True
    if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
        return True
    for pat in _COFACTOR_SMARTS:
        if pat is not None and mol.HasSubstructMatch(pat):
            return True
    return False


def _strip_map_and_canon(smiles: str) -> Optional[str]:
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _major_product(smiles: str, *, reject_charged: bool = False) -> Optional[str]:
    frags = [f.strip() for f in smiles.split(".") if f.strip()]
    best_smi: Optional[str] = None
    best_heavy = -1
    for f in frags:
        mol = Chem.MolFromSmiles(f)
        if mol is None:
            continue
        if reject_charged and _is_cofactor_or_charged_salt(mol):
            continue
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy > best_heavy:
            best_heavy = n_heavy
            for a in mol.GetAtoms():
                a.SetAtomMapNum(0)
            best_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return best_smi


def _mol_stats(smiles: str) -> Optional[Dict[str, Any]]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < 5:
        return None
    mw = round(float(Descriptors.MolWt(mol)), 1)
    fsp3 = round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3)
    n_rings = mol.GetRingInfo().NumRings()
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    has_rad = any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms())
    return {
        "mw": mw,
        "fsp3": fsp3,
        "n_heavy": n_heavy,
        "n_rings": n_rings,
        "n_chiral": n_chiral,
        "has_radicals": has_rad,
    }


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _split_rxn(rxn: str) -> tuple[str, str, str]:
    parts = rxn.strip().split(">")
    if len(parts) == 3:
        return parts[0].strip(), parts[1].strip(), parts[2].strip()
    if len(parts) == 2:
        return parts[0].strip(), "", parts[1].strip()
    return rxn.strip(), "", ""


def build_dataset(
    corpora_root: Path,
    stage2f_roots: Path,
    fda_meta_jsonl: Path,
    v20_cache_json: Path,
    out_dir: Path,
    *,
    max_per_external_source: int = 8000,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    domain_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    filtered_stats: Counter[str] = Counter()

    def _add(rec: Dict[str, Any]) -> bool:
        key = (rec["domain"], rec["target"])
        if key in seen_keys:
            filtered_stats["duplicate"] += 1
            return False
        seen_keys.add(key)
        records.append(rec)
        domain_counts[rec["domain"]] += 1
        source_counts[rec["source"]] += 1
        return True

    # 1. Multistep Tree Curriculum (6,600 hard targets)
    if stage2f_roots.is_file():
        with stage2f_roots.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tgt = _strip_map_and_canon(str(row.get("target", "")))
                if not tgt:
                    continue
                row["task_id"] = str(row.get("task_id") or f"stage2f_{idx}")
                row["target"] = tgt
                row["domain"] = "multistep_tree"
                row["task_type"] = "multi_step_tree"
                row["electron_mode"] = "polar_2e"
                row["source"] = str(row.get("source", "stage2f_curriculum"))
                _add(row)

    # 2a. chemselml_radical_ch (closed-shell site-selective radical-arene C-H additions, MW >= 100)
    chemsel_csv = corpora_root / "asymmetric_chemselml" / "DataSet" / "Canonicalized_SMILES_Reactions_input_data.csv"
    if chemsel_csv.is_file():
        added = 0
        with chemsel_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                if added >= max_per_external_source:
                    break
                r, reag, p = _split_rxn(row.get("rxn") or "")
                tgt = _major_product(row.get("Product_smi") or p)
                r_clean = _strip_map_and_canon(r)
                if not tgt or not r_clean or tgt == r_clean:
                    filtered_stats["chemselml_invalid_or_identity"] += 1
                    continue
                st = _mol_stats(tgt)
                if not st or st["has_radicals"] or st["mw"] < 100.0:
                    filtered_stats["chemselml_radical_or_small"] += 1
                    continue
                if _add(
                    {
                        "task_id": f"retroe_chemselml:{idx}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": reag,
                        "product_smiles": tgt,
                        "domain": "elementary_1e_2e",
                        "task_type": "elementary_1e_2e",
                        "electron_mode": "unified_1e_2e",
                        "allow_external_set": True,
                        "source": "chemselml_radical_ch",
                        "stratum": 3,
                        "barrier_kcal": _safe_float(row.get("Output")),
                        **st,
                    }
                ):
                    added += 1

    # 2b. radical_1e_hat_bde (closed-shell products only, MW >= 100, non-identity)
    hat_csv = corpora_root / "radical_1e_hat_bde" / "data" / "reactivity_database_mapped.csv"
    if hat_csv.is_file():
        added = 0
        with hat_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                if added >= max_per_external_source:
                    break
                r, reag, p = _split_rxn(row.get("rxn_smiles") or "")
                tgt = _major_product(p)
                r_clean = _strip_map_and_canon(r)
                p_clean = _strip_map_and_canon(p)
                if not tgt or not r_clean or not p_clean or r_clean == p_clean:
                    filtered_stats["hat_invalid_or_identity"] += 1
                    continue
                st = _mol_stats(tgt)
                if not st or st["has_radicals"] or st["mw"] < 100.0:
                    filtered_stats["hat_radical_or_small"] += 1
                    continue
                if _add(
                    {
                        "task_id": f"retroe_hat_bde:{row.get('rxn_id', idx)}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": reag,
                        "product_smiles": p_clean,
                        "domain": "elementary_1e_2e",
                        "task_type": "elementary_1e_2e",
                        "electron_mode": "unified_1e_2e",
                        "allow_external_set": False,
                        "source": "radical_1e_hat_bde",
                        "stratum": 3,
                        "barrier_kcal": _safe_float(row.get("DG_TS")),
                        **st,
                    }
                ):
                    added += 1

    # 2c. atom_mapped_radical_polar_ea (e2sn2 + rad6re, closed-shell non-identity products with MW >= 100)
    for fname, src_tag in (("e2sn2.csv", "e2sn2_polar"), ("rad6re.csv", "rad6re_1e")):
        fpath = corpora_root / "atom_mapped_radical_polar_ea" / "data" / fname
        if not fpath.is_file():
            continue
        added = 0
        with fpath.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                if added >= max_per_external_source:
                    break
                r, reag, p = _split_rxn(row.get("AAM") or row.get("rxn_smiles") or "")
                tgt = _major_product(p)
                r_clean = _strip_map_and_canon(r)
                p_clean = _strip_map_and_canon(p)
                if not tgt or not r_clean or not p_clean or r_clean == p_clean:
                    filtered_stats[f"{src_tag}_invalid_or_identity"] += 1
                    continue
                st = _mol_stats(tgt)
                if not st or st["has_radicals"] or st["mw"] < 100.0:
                    filtered_stats[f"{src_tag}_radical_or_small"] += 1
                    continue
                if _add(
                    {
                        "task_id": f"retroe_{src_tag}:{idx}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": reag,
                        "product_smiles": p_clean,
                        "domain": "elementary_1e_2e",
                        "task_type": "elementary_1e_2e",
                        "electron_mode": "unified_1e_2e",
                        "allow_external_set": False,
                        "source": f"atom_mapped_{src_tag}",
                        "stratum": 3,
                        "barrier_kcal": _safe_float(row.get("dh") or row.get("ea")),
                        **st,
                    }
                ):
                    added += 1

    # 3. asymmetric_catalysis: ONLY real product-bearing Pd electro-oxidative C-H olefination
    # (asymmetric_art & asymmetric_hydrogenation are quarantined because they lack product SMILES)
    electro_csv = corpora_root / "asymmetric_electro_ch" / "datasets" / "dataset.csv"
    if electro_csv.is_file():
        with electro_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                tgt = _major_product(row.get("Product") or "")
                biaryl = (row.get("Biaryl") or "").strip()
                olefin = (row.get("Olefin") or "").strip()
                r_clean = _strip_map_and_canon(".".join(x for x in (biaryl, olefin) if x))
                cat = ".".join(x for x in ((row.get("Catalyst") or "").strip(), (row.get("TDG") or "").strip()) if x)
                if not tgt or not r_clean or tgt == r_clean:
                    continue
                st = _mol_stats(tgt)
                if not st or st["has_radicals"]:
                    continue
                _add(
                    {
                        "task_id": f"retroe_asym_electro_ch:{idx}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": cat,
                        "product_smiles": tgt,
                        "domain": "asymmetric_catalysis",
                        "task_type": "endpoint_frontier",
                        "electron_mode": "unified_1e_2e",
                        "allow_external_set": True,
                        "has_tetrahedral_chiral": st["n_chiral"] > 0,
                        "source": "asymmetric_electro_ch",
                        "stratum": 4,
                        "ee_percent": _safe_float(row.get("ee") or row.get("ee/%")),
                        **st,
                    }
                )

    # 3b. AHO (12,619 literature asymmetric hydrogenation reactions) — STRICTLY atom-conserved (+H2) + explicit R/S!
    aho_csv = corpora_root / "aho_asymmetric_hydrogenation" / "AHO-Dataset" / "aho_dataset.csv"
    if aho_csv.is_file():
        added = 0
        with aho_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                if added >= max_per_external_source:
                    break
                r_raw = (row.get("Reactant SMILES") or "").strip()
                p_raw = (row.get("Product SMILES") or "").strip()
                if not r_raw or not p_raw:
                    continue
                m_r = Chem.MolFromSmiles(r_raw + ".[H][H]")
                m_p = Chem.MolFromSmiles(p_raw)
                if m_r is None or m_p is None:
                    filtered_stats["aho_invalid_smiles"] += 1
                    continue
                try:
                    c_r = Counter(a.GetSymbol() for a in Chem.AddHs(m_r).GetAtoms())
                    c_p = Counter(a.GetSymbol() for a in Chem.AddHs(m_p).GetAtoms())
                except Exception:
                    filtered_stats["aho_invalid_smiles"] += 1
                    continue
                if c_r != c_p:
                    filtered_stats["aho_not_atom_conserved"] += 1
                    continue
                # Require explicit R/S tetrahedral chiral center on product!
                explicit_chiral = Chem.FindMolChiralCenters(m_p, includeUnassigned=False)
                if not explicit_chiral:
                    filtered_stats["aho_no_explicit_chiral"] += 1
                    continue
                tgt = _strip_map_and_canon(p_raw)
                r_clean = _strip_map_and_canon(r_raw + ".[H][H]")
                if not tgt or not r_clean:
                    continue
                st = _mol_stats(tgt)
                if not st or st["has_radicals"]:
                    continue
                cat_parts = [
                    (row.get("Metal") or "").strip(),
                    (row.get("Ligand SMILES") or "").strip(),
                    (row.get("Solvent SMILES") or "").strip(),
                ]
                reag = ".".join(x for x in cat_parts if x)
                if _add(
                    {
                        "task_id": f"retroe_aho:{idx}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": reag,
                        "product_smiles": tgt,
                        "domain": "asymmetric_catalysis",
                        "task_type": "endpoint_frontier",
                        "electron_mode": "unified_1e_2e",
                        "allow_external_set": False,
                        "atom_conserved": True,
                        "has_tetrahedral_chiral": True,
                        "source": "aho_asymmetric_hydrogenation",
                        "stratum": 4,
                        "ee_percent": _safe_float(row.get("ee")),
                        **st,
                    }
                ):
                    added += 1

    # 3c. ochem_data/CN (Doyle Buchwald-Hartwig Pd-catalyzed C-N cross-coupling, yield >= 50%)
    cn_csv = corpora_root / "ochem_data" / "CN" / "rxns" / "smiles.csv"
    if cn_csv.is_file():
        added = 0
        with cn_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                if added >= 2000:
                    break
                yld = _safe_float(row.get("yield"))
                if yld is not None and yld < 50.0:
                    filtered_stats["ochem_cn_low_yield"] += 1
                    continue
                ah = (row.get("aryl_halide_smiles") or "").strip()
                prod = (row.get("product_smiles") or "").strip()
                tgt = _strip_map_and_canon(prod)
                # Doyle Buchwald-Hartwig couples aryl halide + 4-methylaniline (Cc1ccc(N)cc1)
                r_clean = _strip_map_and_canon(f"{ah}.Cc1ccc(N)cc1") if ah else None
                if not tgt or not r_clean or tgt == r_clean:
                    continue
                st = _mol_stats(tgt)
                if not st or st["has_radicals"]:
                    continue
                cat = ".".join(
                    x for x in ((row.get("ligand_smiles") or "").strip(), (row.get("base_smiles") or "").strip())
                    if x and x.lower() != "none"
                )
                if _add(
                    {
                        "task_id": f"retroe_ochem_cn:{idx}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": cat,
                        "product_smiles": tgt,
                        "domain": "biocatalysis_and_hard",
                        "task_type": "endpoint_frontier",
                        "electron_mode": "unified_1e_2e",
                        "allow_external_set": False,
                        "source": "ochem_buchwald_hartwig_cn",
                        "stratum": 3,
                        "yield_percent": yld,
                        **st,
                    }
                ):
                    added += 1

    # 4a. Rhea balanced enzymatic reactions (neutral drug-like organics, excluding cofactors/ions)
    rhea_tsv = corpora_root / "rhea" / "rhea-reaction-smiles.tsv"
    if rhea_tsv.is_file():
        added = 0
        with rhea_tsv.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if added >= max_per_external_source:
                    break
                parts = line.strip().split("\t")
                if len(parts) < 2 or ">" not in parts[1]:
                    continue
                rhea_id, rxn = parts[0].strip(), parts[1].strip()
                r, reag, p = _split_rxn(rxn)
                tgt = _major_product(p, reject_charged=True)
                r_clean = _strip_map_and_canon(r)
                p_clean = _strip_map_and_canon(p)
                if not tgt or not r_clean or not p_clean or r_clean == p_clean:
                    filtered_stats["rhea_invalid_charged_or_identity"] += 1
                    continue
                st = _mol_stats(tgt)
                if not st or st["has_radicals"] or not (120.0 <= st["mw"] <= 800.0):
                    filtered_stats["rhea_mw_or_radical"] += 1
                    continue
                # Route chiral neutral Rhea reactions into asymmetric_catalysis when they have >=2 chiral centers
                dom = "asymmetric_catalysis" if st["n_chiral"] >= 2 else "biocatalysis_and_hard"
                if _add(
                    {
                        "task_id": f"retroe_rhea:{rhea_id or idx}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": reag,
                        "product_smiles": p_clean,
                        "domain": dom,
                        "task_type": "endpoint_frontier",
                        "electron_mode": "polar_2e",
                        "allow_external_set": False,
                        "source": "rhea_chiral_biocatalysis" if dom == "asymmetric_catalysis" else "rhea_biocatalysis",
                        "stratum": 4 if dom == "asymmetric_catalysis" else 3,
                        **st,
                    }
                ):
                    added += 1

    # 4b. Ingest ALL 99 real unsolved FDA physics-boundary targets (cages, macrocycles, poly-chiral)
    if fda_meta_jsonl.is_file() and v20_cache_json.is_file():
        meta_by_cid: Dict[str, str] = {}
        with fda_meta_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                cid = str(r.get("chembl_id") or r.get("cid") or "")
                smi = str(r.get("canonical_smiles") or r.get("smiles") or "")
                if cid and smi:
                    meta_by_cid[cid] = smi
        v20 = json.loads(v20_cache_json.read_text(encoding="utf-8"))
        for drug in v20.get("drugs") or []:
            tier = drug.get("re_tier")
            # In v20 cache, re_tier == 0 (or None) denotes unsolved FDA drugs (99 total)
            if tier is not None and int(tier) > 0:
                continue
            cid = str(drug.get("cid") or "")
            smi = meta_by_cid.get(cid, "")
            tgt = _strip_map_and_canon(smi)
            if not tgt:
                continue
            st = _mol_stats(tgt)
            if not st:
                continue
            _add(
                {
                    "task_id": f"retroe_fda_unsolved:{cid}",
                    "target": tgt,
                    "domain": "biocatalysis_and_hard",
                    "task_type": "multi_step_tree",
                    "electron_mode": "unified_1e_2e",
                    "source": "fda_unsolved_physics_boundary",
                    "stratum": 4,
                    **st,
                }
            )

    out_jsonl = out_dir / "retro_e_stage2_unified_curriculum.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "version": "v3_audited_with_aho_ochem_fda99",
        "total_records": len(records),
        "output_jsonl": str(out_jsonl),
        "domain_counts": dict(domain_counts),
        "source_counts": dict(source_counts),
        "filtered_stats": dict(filtered_stats),
        "recommended_wave0_weights": {
            "multistep_tree": 0.50,
            "elementary_1e_2e": 0.25,
            "asymmetric_catalysis": 0.15,
            "biocatalysis_and_hard": 0.10,
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpora-root", type=Path, default=DEFAULT_CORPORA_ROOT)
    ap.add_argument("--stage2f-roots", type=Path, default=DEFAULT_STAGE2F_ROOTS)
    ap.add_argument("--fda-meta-jsonl", type=Path, default=DEFAULT_FDA_META)
    ap.add_argument("--v20-cache-json", type=Path, default=DEFAULT_V20_CACHE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-per-external-source", type=int, default=8000)
    args = ap.parse_args()
    summary = build_dataset(
        args.corpora_root,
        args.stage2f_roots,
        args.fda_meta_jsonl,
        args.v20_cache_json,
        args.out_dir,
        max_per_external_source=args.max_per_external_source,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
