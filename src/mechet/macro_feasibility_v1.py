"""Zero-Leakage RetroChimera Macro-Reaction Feasibility Scorer (Pure In-Process, Zero Subprocess/IPC).

Loads RetroChimeraModel directly in-process on Rank 0 by appending the meteor-compatible
overlay site-packages directory, with in-memory canonical product caching.
Never touches ChemCensor.
"""
from __future__ import annotations

import sys
import time
from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

DEFAULT_RC_OVERLAY_SITE = "/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/runtime/openai4s-retro-overlay-new/lib/python3.11/site-packages"
DEFAULT_RC_MODEL_DIR = "/aaa/fionafyang/buddy1/whaleywang/MechET/artifacts/pr115_retrochimera_teacher_20261119/native"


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

    def _get_fp(s: str):
        if s not in fp_cache:
            fp_cache[s] = _fp(s)
        return fp_cache[s]

    fps_a = [f for f in (_get_fp(s) for s in sa) if f is not None]
    fps_b = [f for f in (_get_fp(s) for s in sb) if f is not None]
    if not fps_a or not fps_b:
        return 0.0
    s_ab = sum(max(DataStructs.TanimotoSimilarity(fa, fb) for fb in fps_b) for fa in fps_a) / len(fps_a)
    s_ba = sum(max(DataStructs.TanimotoSimilarity(fb, fa) for fa in fps_a) for fb in fps_b) / len(fps_b)
    return 0.5 * (s_ab + s_ba)


class RetroChimeraMacroScorer:
    """In-process cached RetroChimera Top-15 macro-reaction feasibility scorer."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        top_k: int = 15,
        model_dir: str = DEFAULT_RC_MODEL_DIR,
        overlay_site: str = DEFAULT_RC_OVERLAY_SITE,
    ):
        if overlay_site and overlay_site not in sys.path:
            sys.path.append(overlay_site)
        from retrochimera.inference import RetroChimeraModel
        from syntheseus.interface.molecule import Molecule

        self._Molecule = Molecule
        self.top_k = int(top_k)
        self.device = str(device)
        t0 = time.time()
        try:
            self.model = RetroChimeraModel(model_dir=str(model_dir), device=self.device)
        except Exception as exc:
            print(f"[RetroChimeraMacroScorer] fallback to cpu after {self.device} error: {exc}", flush=True)
            self.device = "cpu"
            self.model = RetroChimeraModel(model_dir=str(model_dir), device="cpu")
        self.prod_cache: dict[str, list[list[str]]] = {}
        self.fp_cache: dict[str, Any] = {}
        print(
            f"[RetroChimeraMacroScorer] READY in-process (device={self.device}, top_k={self.top_k}, load={time.time()-t0:.1f}s)",
            flush=True,
        )

    def score_reactions(self, reactions: list[dict[str, Any]]) -> list[float]:
        if not reactions:
            return []
        need_prods: list[str] = []
        parsed: list[tuple[str, list[str]]] = []
        for r in reactions:
            pc = _canon(r.get("product") or "")
            prs = [p for p in (_canon(x) for x in (r.get("precursors") or [])) if p]
            parsed.append((pc, prs))
            if pc and pc not in self.prod_cache and pc not in need_prods:
                need_prods.append(pc)

        if need_prods:
            bs = 16
            for i in range(0, len(need_prods), bs):
                batch = need_prods[i : i + bs]
                mols = [self._Molecule(s) for s in batch]
                try:
                    preds = self.model(mols, num_results=self.top_k)
                except Exception:
                    preds = [[] for _ in batch]
                for smi, cand_list in zip(batch, preds):
                    c_sets = []
                    for rxn in cand_list or []:
                        cs = sorted({x for x in (_canon(m.smiles) for m in rxn.reactants if m.smiles) if x})
                        if cs:
                            c_sets.append(cs)
                    self.prod_cache[smi] = c_sets

        scores: list[float] = []
        for pc, prs in parsed:
            if not pc or not prs:
                scores.append(0.15)
                continue
            cands = self.prod_cache.get(pc) or []
            if not cands:
                scores.append(0.35)
                continue
            best_sim = max(_set_similarity(prs, cs, self.fp_cache) for cs in cands)
            scores.append(round(float(best_sim), 4))
        return scores

    def close(self):
        pass
