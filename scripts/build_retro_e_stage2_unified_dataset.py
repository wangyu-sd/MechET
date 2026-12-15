#!/usr/bin/env python3
"""Build the Unified Multi-Domain Stage-2 Post-Training Dataset for Retro-E-Plan.

Integrates real deployed Ceph corpora across all 5 Stage-2 domains:
  1. multistep_tree:        Stage-2f frontier hard multi-step retrosynthesis curriculum (6,600)
  2. elementary_1e_2e:      radical_1e_hat_bde + atom_mapped_radical_polar_ea (rad6re, e2sn2)
                            + asymmetric_chemselml (radical-arene site-selective C-H)
  3. asymmetric_catalysis:  asymmetric_art (ART_ind + hydrogenation) + asymmetric_electro_ch (Pd C-H)
  4. biocatalysis_and_hard: Rhea balanced enzymatic reactions (drug-like organic filter)
                            + 99 unsolved FDA physics-boundary targets (cages, macrocycles, poly-chiral)
  5. ord_frontier:          Optional ORD / RMechDB / PMechDB drop-in records

Outputs a clean, RDKit-verified, deduplicated JSONL + summary manifest on shared Ceph storage.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

DEFAULT_CORPORA_ROOT = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/frontier_reaction_corpora_20261215"
)
DEFAULT_STAGE2F_ROOTS = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/data/rl_high_quality_20261206/stage2f_frontier_hard_curriculum.jsonl"
)
DEFAULT_DEEP_AUDIT = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig4_grand_campaign_20261214/fig45_deep_mechanisms_audit_20261215.json"
)
DEFAULT_OUT_DIR = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261215"
)


def _strip_map_and_canon(smiles: str) -> Optional[str]:
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _major_product(smiles: str) -> Optional[str]:
    frags = [f.strip() for f in smiles.split(".") if f.strip()]
    best_smi: Optional[str] = None
    best_heavy = -1
    for f in frags:
        mol = Chem.MolFromSmiles(f)
        if mol is None:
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
    if n_heavy < 4:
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
    deep_audit_json: Path,
    out_dir: Path,
    *,
    max_per_external_source: int = 8000,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    domain_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    def _add(rec: Dict[str, Any]) -> bool:
        key = (rec["domain"], rec["target"])
        if key in seen_keys:
            return False
        seen_keys.add(key)
        records.append(rec)
        domain_counts[rec["domain"]] += 1
        source_counts[rec["source"]] += 1
        return True

    # 1. Multistep Tree Curriculum (existing 6,600 hard targets)
    if stage2f_roots.is_file():
        with stage2f_roots.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tgt = _strip_map_and_canon(str(row.get("target", "")))
                if not tgt:
                    continue
                row["target"] = tgt
                row["domain"] = "multistep_tree"
                row["task_type"] = "multi_step_tree"
                row["electron_mode"] = "polar_2e"
                row["source"] = str(row.get("source", "stage2f_curriculum"))
                _add(row)

    # 2a. radical_1e_hat_bde (1e- HAT with DFT DG_TS)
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
                if not tgt or not r_clean:
                    continue
                st = _mol_stats(tgt)
                if not st:
                    continue
                if _add(
                    {
                        "task_id": f"retroe_hat_bde:{row.get('rxn_id', idx)}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": reag,
                        "product_smiles": _strip_map_and_canon(p) or tgt,
                        "domain": "elementary_1e_2e",
                        "task_type": "elementary_1e_2e",
                        "electron_mode": "unified_1e_2e",
                        "source": "radical_1e_hat_bde",
                        "stratum": 3,
                        "barrier_kcal": _safe_float(row.get("DG_TS")),
                        **st,
                    }
                ):
                    added += 1

    # 2b. atom_mapped_radical_polar_ea (rad6re + e2sn2)
    for fname, src_tag in (("rad6re.csv", "rad6re_1e"), ("e2sn2.csv", "e2sn2_polar")):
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
                if not tgt or not r_clean:
                    continue
                st = _mol_stats(tgt)
                if not st:
                    continue
                if _add(
                    {
                        "task_id": f"retroe_{src_tag}:{idx}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": reag,
                        "product_smiles": _strip_map_and_canon(p) or tgt,
                        "domain": "elementary_1e_2e",
                        "task_type": "elementary_1e_2e",
                        "electron_mode": "unified_1e_2e",
                        "source": f"atom_mapped_{src_tag}",
                        "stratum": 3,
                        "barrier_kcal": _safe_float(row.get("dh") or row.get("ea")),
                        **st,
                    }
                ):
                    added += 1

    # 2c. asymmetric_chemselml (site-selective radical-arene C-H additions with DFT barrier)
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
                if not tgt or not r_clean:
                    continue
                st = _mol_stats(tgt)
                if not st:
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
                        "source": "chemselml_radical_ch",
                        "stratum": 3,
                        "barrier_kcal": _safe_float(row.get("Output")),
                        **st,
                    }
                ):
                    added += 1

    # 3a. asymmetric_electro_ch (Pd electro-oxidative atroposelective C-H olefination)
    electro_csv = corpora_root / "asymmetric_electro_ch" / "datasets" / "dataset.csv"
    if electro_csv.is_file():
        with electro_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                tgt = _major_product(row.get("Product") or "")
                biaryl = (row.get("Biaryl") or "").strip()
                olefin = (row.get("Olefin") or "").strip()
                r_clean = _strip_map_and_canon(".".join(x for x in (biaryl, olefin) if x))
                cat = ".".join(x for x in ((row.get("Catalyst") or "").strip(), (row.get("TDG") or "").strip()) if x)
                if not tgt or not r_clean:
                    continue
                st = _mol_stats(tgt)
                if not st:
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
                        "source": "asymmetric_electro_ch",
                        "stratum": 4,
                        "ee_percent": _safe_float(row.get("ee") or row.get("ee/%")),
                        **st,
                    }
                )

    # 3b. asymmetric_art (alkene + chiral ligand + substrate -> %ee)
    art_csv = corpora_root / "asymmetric_art" / "dataset" / "ART_ind.csv"
    if art_csv.is_file():
        with art_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                alkene = (row.get("alkene") or "").strip()
                sub = (row.get("substrate") or "").strip()
                lig = (row.get("ligand") or "").strip()
                tgt = _major_product(alkene)
                r_clean = _strip_map_and_canon(".".join(x for x in (alkene, sub) if x))
                if not tgt or not r_clean:
                    continue
                st = _mol_stats(tgt)
                if not st:
                    continue
                _add(
                    {
                        "task_id": f"retroe_asym_art:{idx}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": lig,
                        "product_smiles": "",
                        "domain": "asymmetric_catalysis",
                        "task_type": "endpoint_frontier",
                        "electron_mode": "unified_1e_2e",
                        "source": "asymmetric_art",
                        "stratum": 4,
                        "ee_percent": _safe_float(row.get("ee")),
                        **st,
                    }
                )

    # 3c. asymmetric_art hydrogenation
    hydro_csv = corpora_root / "asymmetric_art" / "dataset" / "Asymmetric_hydrogenation_reaction.csv"
    if hydro_csv.is_file():
        with hydro_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                smi = (row.get("smiles") or "").strip()
                tgt = _major_product(smi)
                if not tgt:
                    continue
                st = _mol_stats(tgt)
                if not st:
                    continue
                _add(
                    {
                        "task_id": f"retroe_asym_hydro:{idx}",
                        "target": tgt,
                        "reactants_smiles": _strip_map_and_canon(smi) or tgt,
                        "reagent_smiles": "",
                        "product_smiles": "",
                        "domain": "asymmetric_catalysis",
                        "task_type": "endpoint_frontier",
                        "electron_mode": "unified_1e_2e",
                        "source": "asymmetric_hydrogenation",
                        "stratum": 4,
                        "ee_percent": _safe_float(row.get("ee")),
                        **st,
                    }
                )

    # 4a. Rhea balanced enzymatic reactions (drug-like organic filter)
    rhea_tsv = corpora_root / "rhea" / "rhea-reaction-smiles.tsv"
    if rhea_tsv.is_file():
        added = 0
        with rhea_tsv.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if added >= max_per_external_source:
                    break
                parts = line.strip().split("\t")
                if len(parts) < 2 or ">>" not in parts[1]:
                    continue
                rhea_id, rxn = parts[0].strip(), parts[1].strip()
                r, reag, p = _split_rxn(rxn)
                tgt = _major_product(p)
                r_clean = _strip_map_and_canon(r)
                if not tgt or not r_clean:
                    continue
                st = _mol_stats(tgt)
                if not st or not (100.0 <= st["mw"] <= 850.0):
                    continue
                if _add(
                    {
                        "task_id": f"retroe_rhea:{rhea_id or idx}",
                        "target": tgt,
                        "reactants_smiles": r_clean,
                        "reagent_smiles": reag,
                        "product_smiles": _strip_map_and_canon(p) or tgt,
                        "domain": "biocatalysis_and_hard",
                        "task_type": "endpoint_frontier",
                        "electron_mode": "polar_2e",
                        "source": "rhea_biocatalysis",
                        "stratum": 3,
                        **st,
                    }
                ):
                    added += 1

    # 4b. Unsolved FDA physics-boundary targets from deep mechanism audit (if present)
    if deep_audit_json.is_file():
        audit = json.loads(deep_audit_json.read_text(encoding="utf-8"))
        unsolved_block = audit.get("unsolved_2e_physics_boundaries") or {}
        for cat_name, items in (unsolved_block.get("examples_by_category") or {}).items():
            if not isinstance(items, list):
                continue
            for idx, item in enumerate(items):
                smi = item.get("smiles") if isinstance(item, dict) else str(item)
                tgt = _strip_map_and_canon(smi)
                if not tgt:
                    continue
                st = _mol_stats(tgt)
                if not st:
                    continue
                _add(
                    {
                        "task_id": f"retroe_fda_boundary:{cat_name}:{idx}",
                        "target": tgt,
                        "domain": "biocatalysis_and_hard",
                        "task_type": "multi_step_tree",
                        "electron_mode": "unified_1e_2e",
                        "source": f"fda_unsolved_{cat_name}",
                        "stratum": 4,
                        **st,
                    }
                )

    out_jsonl = out_dir / "retro_e_stage2_unified_curriculum.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "total_records": len(records),
        "output_jsonl": str(out_jsonl),
        "domain_counts": dict(domain_counts),
        "source_counts": dict(source_counts),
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
    ap.add_argument("--deep-audit-json", type=Path, default=DEFAULT_DEEP_AUDIT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-per-external-source", type=int, default=8000)
    args = ap.parse_args()
    summary = build_dataset(
        args.corpora_root,
        args.stage2f_roots,
        args.deep_audit_json,
        args.out_dir,
        max_per_external_source=args.max_per_external_source,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
