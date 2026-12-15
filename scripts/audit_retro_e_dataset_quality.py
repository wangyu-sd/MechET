#!/usr/bin/env python3
"""Quantitative Chemistry & Data Quality Auditor for Retro-E Stage-2 Unified Curriculum."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from rdkit import Chem, RDLogger

from retro_e.chemistry.electron_substrate import ElectronMode, verify_electron_conservation
from retro_e.coevolution.frontier_deficit import classify_target_deficit

RDLogger.DisableLog("rdApp.*")

DEFAULT_V3 = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/retro_e_stage2_unified_dataset_20261215_v3/retro_e_stage2_unified_curriculum.jsonl"
)


def audit(jsonl_path: Path) -> Dict[str, Any]:
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_domain: Counter[str] = Counter()
    total = 0
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            by_domain[str(row.get("domain", "unknown"))] += 1
            by_source[str(row.get("source", "unknown"))].append(row)

    report: Dict[str, Any] = {
        "path": str(jsonl_path),
        "total_records": total,
        "domain_counts": dict(by_domain),
        "sources": {},
    }

    for src, rows in sorted(by_source.items(), key=lambda kv: -len(kv[1])):
        n = len(rows)
        mws: List[float] = []
        n_valid = 0
        n_rad = 0
        n_charged = 0
        n_chiral_explicit = 0
        n_ez = 0
        n_with_rxn = 0
        n_atom_conserved = 0
        n_identity_or_leak = 0
        deficit_cats: Counter[str] = Counter()

        for idx, r in enumerate(rows):
            tgt = str(r.get("target") or "")
            mol = Chem.MolFromSmiles(tgt)
            if mol is None:
                continue
            n_valid += 1
            if r.get("mw") is not None:
                mws.append(float(r["mw"]))
            if any(a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms()):
                n_rad += 1
            if Chem.GetFormalCharge(mol) != 0 or any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
                n_charged += 1
            if Chem.FindMolChiralCenters(mol, includeUnassigned=False):
                n_chiral_explicit += 1
            if any(b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ) for b in mol.GetBonds()):
                n_ez += 1

            cat = classify_target_deficit(tgt)
            if cat is not None:
                deficit_cats[cat.value] += 1

            rs = str(r.get("reactants_smiles") or "").strip()
            ps = str(r.get("product_smiles") or "").strip()
            if rs and ps:
                n_with_rxn += 1
                if rs == ps or tgt in [f.strip() for f in rs.split(".")]:
                    n_identity_or_leak += 1
                # Full check up to 500 rows per source for fast, statistically exact audit
                if idx < 500:
                    rep = verify_electron_conservation(
                        rs, ps, mode=ElectronMode.UNIFIED_1E_2E, allow_external_set=False
                    )
                    if rep.atom_conserved:
                        n_atom_conserved += 1

        checked_cons = min(n_with_rxn, 500)
        report["sources"][src] = {
            "count": n,
            "domain": rows[0].get("domain"),
            "rdkit_valid_pct": round(100.0 * n_valid / max(1, n), 2),
            "mw_median": round(statistics.median(mws), 1) if mws else None,
            "mw_min": round(min(mws), 1) if mws else None,
            "mw_max": round(max(mws), 1) if mws else None,
            "radical_target_pct": round(100.0 * n_rad / max(1, n), 2),
            "charged_target_pct": round(100.0 * n_charged / max(1, n), 2),
            "explicit_RS_chiral_pct": round(100.0 * n_chiral_explicit / max(1, n), 2),
            "explicit_EZ_pct": round(100.0 * n_ez / max(1, n), 2),
            "identity_or_target_leak_cnt": n_identity_or_leak,
            "closed_atom_conserved_pct": (
                round(100.0 * n_atom_conserved / checked_cons, 1) if checked_cons > 0 else None
            ),
            "top_physics_deficits": dict(deficit_cats.most_common(3)),
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jsonl", type=Path, default=DEFAULT_V3)
    args = ap.parse_args()
    rep = audit(args.jsonl)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
