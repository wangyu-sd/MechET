#!/usr/bin/env python3
"""Build Stage-2f Frontier Hard Curriculum (strictly decontaminated against ALL eval benchmarks).

Combines:
  1. Real-literature total synthesis & drug targets from `cbyd_rl_train_decontaminated.jsonl`
     (2 <= reference_lls <= 6 targets + curated mid-stage milestone intermediates with MW 220..520)
  2. High-competing-FG, multi-ring, drug-like OOD targets from `pr109_route_standard_20261116/training.jsonl`
     (MW 280..580, >=3 competing functional groups, >=2 rings, non-stock)

Decontamination:
  Removes exact canonical SMILES AND 14-char InChIKey connectivity-block overlap with:
    - frozen_r1_r2_20261013/all_targets.jsonl (URSA-drugs-100, URSA-expert-100, PaRoutes-N5, RetroCast-MKT-CNV160)
    - cbyd_stratified_240.jsonl
    - steerable_sar_40.jsonl
    - reference_1084_full_target_lock_20261121.json
    - clean_valid.jsonl
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
OUT_DIR = ROOT / "data/rl_high_quality_20261206"
OUT_JSONL = OUT_DIR / "stage2f_frontier_hard_curriculum.jsonl"
OUT_MANIFEST = OUT_DIR / "stage2f_frontier_hard_curriculum_manifest.json"

STOCK_PATH = ROOT / "data/external_routes/target_only_multistep_v2_20261105_01/stock.txt"
CBYD_RL_PATH = ROOT / "data/rl_high_quality_20261124/cbyd_rl_train_decontaminated.jsonl"
PR109_TRAIN_PATH = ROOT / "data/external_routes/pr109_route_standard_20261116/training.jsonl"

PROTECTED_FILES = [
    ROOT / "data/route_benchmarks/frozen_r1_r2_20261013/all_targets.jsonl",
    ROOT / "outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/cbyd_stratified_240.jsonl",
    ROOT / "outputs/diagnostics/nmi_day34_eval_suite_20261124/frozen_elevation_panels/steerable_sar_40.jsonl",
    ROOT / "outputs/diagnostics/retroe_pr117_autoresearch_20261121/run-20261121T201833-RxzzqSNC/reference_1084_full_target_lock_20261121.json",
    ROOT / "outputs/diagnostics/pr116_joint_20261118/clean_valid.jsonl",
]

# Functional-group SMARTS for competing-FG stress scoring
FG_SMARTS = [
    Chem.MolFromSmarts("[OX2H][#6;!$(C=[O,S,N])]"),   # alcohol
    Chem.MolFromSmarts("[OX2H]c1ccccc1"),             # phenol
    Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O)]"),       # primary/secondary amine
    Chem.MolFromSmarts("[CX3](=O)[OX2H]"),            # carboxylic acid
    Chem.MolFromSmarts("[CX3](=O)[OX2][#6]"),         # ester
    Chem.MolFromSmarts("[CX3](=O)[NX3]"),             # amide
    Chem.MolFromSmarts("[CX3](=O)[#6]"),              # ketone/aldehyde
    Chem.MolFromSmarts("[#6][F,Cl,Br,I]"),            # halide
    Chem.MolFromSmarts("[SX4](=O)(=O)[NX3,OX2,#6]"),  # sulfonamide/sulfone
    Chem.MolFromSmarts("[CX2]#N"),                    # nitrile
    Chem.MolFromSmarts("[$([NX3](=O)=O)]"),           # nitro
    Chem.MolFromSmarts("[BX3]"),                      # boronate/boronic acid
    Chem.MolFromSmarts("[Si]"),                       # silyl PG
    Chem.MolFromSmarts("[n;r5,r6]"),                  # heteroaromatic N
]


def canon_and_key(smi: str) -> tuple[str, str, Chem.Mol] | None:
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    try:
        ik14 = MolToInchiKey(mol)[:14]
    except Exception:
        ik14 = ""
    return can, ik14, mol


def fg_count(mol: Chem.Mol) -> int:
    return sum(1 for pat in FG_SMARTS if pat is not None and mol.HasSubstructMatch(pat))


def load_protected() -> tuple[set[str], set[str]]:
    prot_smi: set[str] = set()
    prot_ik14: set[str] = set()
    for path in PROTECTED_FILES:
        if not path.exists():
            print(f"[WARN] protected file missing: {path}")
            continue
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else (data.get("targets") or data.get("rows") or list(data.values()))
            for item in items:
                if isinstance(item, str):
                    res = canon_and_key(item)
                elif isinstance(item, dict):
                    s = item.get("target") or item.get("smiles") or item.get("product_unmapped") or item.get("canonical_smiles") or ""
                    res = canon_and_key(s)
                    if item.get("inchikey"):
                        prot_ik14.add(str(item["inchikey"])[:14])
                else:
                    res = None
                if res:
                    prot_smi.add(res[0])
                    if res[1]:
                        prot_ik14.add(res[1])
        else:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for k in ("target", "smiles", "product_unmapped", "source_product_smiles", "canonical_smiles"):
                    if row.get(k):
                        res = canon_and_key(str(row[k]))
                        if res:
                            prot_smi.add(res[0])
                            if res[1]:
                                prot_ik14.add(res[1])
                        break
                if row.get("inchikey"):
                    prot_ik14.add(str(row["inchikey"])[:14])
    return prot_smi, prot_ik14


def main() -> None:
    rng = random.Random(20261206)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stock = {line.strip() for line in STOCK_PATH.read_text(encoding="utf-8").splitlines() if line.strip()}
    prot_smi, prot_ik14 = load_protected()
    print(f"Loaded stock={len(stock)}, protected_smi={len(prot_smi)}, protected_ik14={len(prot_ik14)}")

    seen_smi: set[str] = set()
    seen_ik14: set[str] = set()
    cbyd_rows: list[dict] = []
    pr109_rows: list[dict] = []
    removed_protected = 0

    # 1. CbyD real-literature targets (2 <= LLS <= 6) + curated mid-stage milestone intermediates
    for line in CBYD_RL_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        lls = int(row.get("reference_lls") or 0)
        src_id = str(row.get("source_id") or row.get("task_id") or "cbyd")

        # Full target if realistically solvable in RL budget (2 <= LLS <= 6)
        if 2 <= lls <= 6:
            res = canon_and_key(str(row.get("target") or ""))
            if res is not None:
                can, ik14, mol = res
                if can in prot_smi or (ik14 and ik14 in prot_ik14):
                    removed_protected += 1
                elif can not in stock and can not in seen_smi and (not ik14 or ik14 not in seen_ik14):
                    mw = Descriptors.MolWt(mol)
                    if 180.0 <= mw <= 580.0:
                        seen_smi.add(can)
                        if ik14:
                            seen_ik14.add(ik14)
                        cbyd_rows.append({
                            "task_id": f"stage2f_cbyd_target:{src_id}",
                            "target": can,
                            "stratum": max(2, min(4, lls)),
                            "source": "cbyd_target",
                            "fg_count": fg_count(mol),
                            "fsp3": round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
                            "mw": round(mw, 1),
                        })

        # Mid-stage milestone intermediates from deeper total syntheses (real frontier scaffolds!)
        mils = row.get("milestone_intermediates") or []
        for idx, msmi in enumerate(mils):
            res = canon_and_key(str(msmi))
            if res is None:
                continue
            can, ik14, mol = res
            if can in prot_smi or (ik14 and ik14 in prot_ik14):
                removed_protected += 1
                continue
            if can in stock or can in seen_smi or (ik14 and ik14 in seen_ik14):
                continue
            mw = Descriptors.MolWt(mol)
            rings = rdMolDescriptors.CalcNumRings(mol)
            fgs = fg_count(mol)
            if 220.0 <= mw <= 520.0 and (rings >= 2 or fgs >= 3):
                seen_smi.add(can)
                if ik14:
                    seen_ik14.add(ik14)
                cbyd_rows.append({
                    "task_id": f"stage2f_cbyd_mid:{src_id}_m{idx}",
                    "target": can,
                    "stratum": 3,
                    "source": "cbyd_milestone",
                    "fg_count": fgs,
                    "fsp3": round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
                    "mw": round(mw, 1),
                })

    rng.shuffle(cbyd_rows)
    cbyd_selected = cbyd_rows[:2200]
    print(f"CbyD frontier candidates={len(cbyd_rows)}, selected={len(cbyd_selected)}")

    # 2. Hard PR109 drug-like multi-FG, multi-ring targets (stream & sample up to 4400)
    pr109_lines = PR109_TRAIN_PATH.read_text(encoding="utf-8").splitlines()
    rng.shuffle(pr109_lines)
    for line in pr109_lines:
        if len(pr109_rows) >= 4400:
            break
        if not line.strip():
            continue
        row = json.loads(line)
        res = canon_and_key(str(row.get("target") or ""))
        if res is None:
            continue
        can, ik14, mol = res
        if can in prot_smi or (ik14 and ik14 in prot_ik14):
            removed_protected += 1
            continue
        if can in stock or can in seen_smi or (ik14 and ik14 in seen_ik14):
            continue
        mw = Descriptors.MolWt(mol)
        if not (280.0 <= mw <= 580.0):
            continue
        rings = rdMolDescriptors.CalcNumRings(mol)
        if not (2 <= rings <= 5):
            continue
        fgs = fg_count(mol)
        if fgs < 3:
            continue
        seen_smi.add(can)
        if ik14:
            seen_ik14.add(ik14)
        pr109_rows.append({
            "task_id": f"stage2f_pr109_hard:{row.get('task_id', len(pr109_rows))}",
            "target": can,
            "stratum": 3 if fgs >= 4 else 2,
            "source": "pr109_hard_fg",
            "fg_count": fgs,
            "fsp3": round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
            "mw": round(mw, 1),
        })

    print(f"PR109 hard-FG selected={len(pr109_rows)}")

    # Interleave 1 CbyD : 2 PR109 so every RL round sees balanced frontier literature + hard drug-like targets
    merged: list[dict] = []
    ic, ip = 0, 0
    while ic < len(cbyd_selected) or ip < len(pr109_rows):
        if ic < len(cbyd_selected):
            merged.append(cbyd_selected[ic])
            ic += 1
        for _ in range(2):
            if ip < len(pr109_rows):
                merged.append(pr109_rows[ip])
                ip += 1

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(OUT_JSONL.read_bytes()).hexdigest()
    manifest = {
        "output": str(OUT_JSONL),
        "total_targets": len(merged),
        "cbyd_frontier_targets": len(cbyd_selected),
        "pr109_hard_fg_targets": len(pr109_rows),
        "removed_protected_overlaps": removed_protected,
        "mean_fg_count": round(sum(r["fg_count"] for r in merged) / max(1, len(merged)), 2),
        "mean_fsp3": round(sum(r["fsp3"] for r in merged) / max(1, len(merged)), 3),
        "mean_mw": round(sum(r["mw"] for r in merged) / max(1, len(merged)), 1),
        "protected_files": [str(p) for p in PROTECTED_FILES],
        "sha256": sha,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("DONE:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
