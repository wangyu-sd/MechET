"""Generate zero-leakage RetroChimera strategy hints for ReFIT-OPSD training targets.

Strictly excludes ANY molecule matching any public test set (URSA-drugs-100, URSA-expert-100,
CbyD-240, SAR-40, Ref-1084) by BOTH canonical SMILES and InChIKey.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import time

from rdkit import Chem
from retrochimera.inference import RetroChimeraModel
from syntheseus.interface.molecule import Molecule


def _canon_and_ik(smi: str) -> tuple[str, str]:
    m = Chem.MolFromSmiles(str(smi or "").strip())
    if m is None:
        return "", ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    cs = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    try:
        ik = Chem.MolToInchiKey(m)
    except Exception:
        ik = ""
    return cs, ik


def _load_forbidden_test_sets() -> tuple[set[str], set[str]]:
    test_paths = [
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_drugs100/targets.jsonl"),
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ursa_expert100/targets.jsonl"),
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/cbyd240/targets.jsonl"),
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/sar40/targets.jsonl"),
        Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/route_benchmarks/frozen_r1_r2_20261013/ref1084/targets.jsonl"),
    ]
    forb_smi: set[str] = set()
    forb_ik: set[str] = set()
    for p in test_paths:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            smi = r.get("target") or r.get("smiles") or r.get("product_unmapped") or ""
            cs, ik = _canon_and_ik(smi)
            if cs:
                forb_smi.add(cs)
            if ik:
                forb_ik.add(ik)
    return forb_smi, forb_ik


def main():
    t0 = time.time()
    forb_smi, forb_ik = _load_forbidden_test_sets()
    print(f"[Audit] Loaded forbidden public test molecules: {len(forb_smi)} SMILES, {len(forb_ik)} InChIKeys", flush=True)

    stock_path = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/external_routes/pr109_reaction_standard_20261116/stock.txt")
    stock = {_canon_and_ik(l.strip().split()[0])[0] for l in stock_path.read_text().splitlines() if l.strip()}

    roots_path = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/submissions/pr116_adaptive_finish_pr18_4h20_20261120_01/training_schedule.jsonl")
    roots = []
    for line in roots_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if int(r.get("stratum", 2)) < 2:
            continue
        cs, ik = _canon_and_ik(r.get("target") or r.get("smiles") or "")
        if not cs or cs in stock:
            continue
        roots.append((cs, ik))

    # Match exact train_qwen3_8b_refitpo_v3.py shuffle order (seed=17) so all 128 rounds (2,048 targets) are covered!
    rng = random.Random(17)
    rng.shuffle(roots)

    clean_targets: list[str] = []
    seen: set[str] = set()
    n_excluded = 0
    for cs, ik in roots:
        if cs in seen:
            continue
        if cs in forb_smi or (ik and ik in forb_ik):
            n_excluded += 1
            continue
        seen.add(cs)
        clean_targets.append(cs)
        if len(clean_targets) >= 2200:
            break

    print(f"[Audit] Selected {len(clean_targets)} clean training targets (excluded {n_excluded} test overlaps)", flush=True)

    model = RetroChimeraModel(
        model_dir="/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/native",
        device="cpu",
    )
    out_path = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/data/retrochimera_hints_train_clean_20261130.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    bs = 16
    with out_path.open("w", encoding="utf-8") as sink:
        for start in range(0, len(clean_targets), bs):
            batch = clean_targets[start : start + bs]
            mols = [Molecule(s) for s in batch]
            try:
                preds = model(mols, num_results=1)
            except Exception as exc:
                print(f"[Warn] batch {start} error: {exc}", flush=True)
                continue
            for smi, rxns in zip(batch, preds):
                if not rxns:
                    continue
                precs = sorted({_canon_and_ik(r.smiles)[0] for r in rxns[0].reactants if r.smiles})
                precs = [p for p in precs if p]
                if not precs:
                    continue
                sink.write(json.dumps({"target": smi, "precursors": ".".join(precs)}) + "\n")
                written += 1
            sink.flush()
            if (start // bs) % 10 == 0:
                print(f"  progress: {min(start+bs, len(clean_targets))}/{len(clean_targets)}, written={written}, elapsed={time.time()-t0:.1f}s", flush=True)

    print(f"DONE RetroChimera clean hints -> {out_path} ({written} hints in {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
