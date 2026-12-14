"""Persistent zero-leakage RetroChimera Macro-Reaction Feasibility Scorer Worker.

Runs inside the RetroChimera venv (openai4s-retro-overlay-new/bin/python) and serves
JSON-lines requests over stdin/stdout:
  Request:  {"reactions": [{"product": "...", "precursors": ["...", "..."]}, ...]}
  Response: {"scores": [0.95, 0.20, ...], "cache_size": 123, "elapsed_ms": 45.2}

Never touches ChemCensor; caches RetroChimera Top-15 predictions per canonical product SMILES.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import sys
import time
from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from retrochimera.inference import RetroChimeraModel
from syntheseus.interface.molecule import Molecule


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi or "").strip())
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def _fp(smi: str):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)


def _set_similarity(precs_a: list[str], precs_b: list[str], fp_cache: dict[str, Any]) -> float:
    sa = sorted({p for p in precs_a if p})
    sb = sorted({p for p in precs_b if p})
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    # Compute symmetric best-match Morgan Tanimoto similarity between precursor sets
    def _get_fp(s: str):
        if s not in fp_cache:
            fp_cache[s] = _fp(s)
        return fp_cache[s]
    fps_a = [_get_fp(s) for s in sa]
    fps_b = [_get_fp(s) for s in sb]
    fps_a = [f for f in fps_a if f is not None]
    fps_b = [f for f in fps_b if f is not None]
    if not fps_a or not fps_b:
        return 0.0
    s_ab = sum(max(DataStructs.TanimotoSimilarity(fa, fb) for fb in fps_b) for fa in fps_a) / len(fps_a)
    s_ba = sum(max(DataStructs.TanimotoSimilarity(fb, fa) for fa in fps_a) for fb in fps_b) / len(fps_b)
    return 0.5 * (s_ab + s_ba)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=str,
        default="/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/native",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--top-k", type=int, default=15)
    args = parser.parse_args()

    used_device = args.device
    with redirect_stdout(sys.stderr):
        try:
            model = RetroChimeraModel(model_dir=args.model_dir, device=used_device)
        except Exception as exc:
            print(f"[Warn] RetroChimera failed on {used_device} ({exc}); falling back to cpu", file=sys.stderr, flush=True)
            used_device = "cpu"
            model = RetroChimeraModel(model_dir=args.model_dir, device="cpu")
    prod_cache: dict[str, list[list[str]]] = {}
    fp_cache: dict[str, Any] = {}
    print(json.dumps({"ready": "retrochimera_macro_scorer_v1", "device": used_device, "top_k": args.top_k}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        t0 = time.time()
        req = json.loads(line)
        rxns = req.get("reactions") or []
        need_prods: list[str] = []
        parsed: list[tuple[str, list[str]]] = []
        for r in rxns:
            pc = _canon(r.get("product") or "")
            prs = [_canon(p) for p in (r.get("precursors") or [])]
            prs = [p for p in prs if p]
            parsed.append((pc, prs))
            if pc and pc not in prod_cache and pc not in need_prods:
                need_prods.append(pc)

        if need_prods:
            bs = 16
            for i in range(0, len(need_prods), bs):
                batch = need_prods[i : i + bs]
                mols = [Molecule(s) for s in batch]
                try:
                    with redirect_stdout(sys.stderr):
                        preds = model(mols, num_results=int(args.top_k))
                except Exception:
                    preds = [[] for _ in batch]
                for smi, cand_list in zip(batch, preds):
                    c_sets = []
                    for rxn in cand_list or []:
                        cs = sorted({_canon(x.smiles) for x in rxn.reactants if x.smiles})
                        cs = [x for x in cs if x]
                        if cs:
                            c_sets.append(cs)
                    prod_cache[smi] = c_sets

        scores: list[float] = []
        for pc, prs in parsed:
            if not pc or not prs:
                scores.append(0.15)
                continue
            cands = prod_cache.get(pc) or []
            if not cands:
                scores.append(0.35)
                continue
            best_sim = max(_set_similarity(prs, cs, fp_cache) for cs in cands)
            scores.append(round(float(best_sim), 4))

        print(
            json.dumps({
                "scores": scores,
                "cache_size": len(prod_cache),
                "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
            }),
            flush=True,
        )


if __name__ == "__main__":
    main()
