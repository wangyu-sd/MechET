"""Product-only graph inputs and post-generation precursor scoring."""

from __future__ import annotations

import math

from rdkit import Chem

from .benchmarks.reaction_tasks import canonical_side
from .models.grounded_graph import GroundedGraph, build_grounded_graph
from .models.pr17_forward_adapter import CharVocab


MAX_TARGET_CHARACTERS = 224


def make_product_graph(products: tuple[str, ...]) -> GroundedGraph:
    """Build a private-map graph from products alone, with no answer alignment."""
    if not products or any(not isinstance(item, str) or not item or "." in item
                           for item in products):
        raise ValueError("product molecule multiset invalid")
    for smiles in products:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError("product molecule cannot be parsed")
        if any(atom.GetAtomMapNum() for atom in molecule.GetAtoms()):
            raise ValueError("product input must not carry atom maps")
    canonical = canonical_side(".".join(products))
    molecule = Chem.MolFromSmiles(".".join(canonical))
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError("canonical product cannot be parsed")
    for index, atom in enumerate(molecule.GetAtoms(), start=1):
        atom.SetAtomMapNum(index)
    mapped = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    return build_grounded_graph(mapped, None)


def build_vocab(train_targets: list[str]) -> CharVocab:
    if not train_targets or any(
            not isinstance(target, str) or not target
            or len(target) > MAX_TARGET_CHARACTERS for target in train_targets):
        raise ValueError("retro training target exceeds 224-character cap or is empty")
    return CharVocab("".join(sorted(set("p" + "".join(train_targets)))))


def score_precursor_beam(
    candidates: tuple[tuple[str, bool, float], ...],
    reference: tuple[str, ...],
) -> dict:
    """Score raw beam ranks after generation without reranking or compaction."""
    if not candidates or len(candidates) > 10 or not reference:
        raise ValueError("retro beam or reference invalid")
    target = canonical_side(".".join(reference))
    if not target:
        raise ValueError("retro reference invalid")
    scored: list[dict] = []
    first_rank: dict[tuple[str, ...], int] = {}
    previous = math.inf
    for rank, item in enumerate(candidates, start=1):
        if (len(item) != 3 or not isinstance(item[0], str)
                or type(item[1]) is not bool or not isinstance(item[2], (int, float))
                or not math.isfinite(item[2]) or item[2] > previous):
            raise ValueError("retro beam candidate or rank order invalid")
        raw, ended, logprob = item
        previous = logprob
        canonical = None
        if ended and raw:
            try:
                canonical = canonical_side(raw)
            except (ValueError, RuntimeError):
                pass
        duplicate = first_rank.get(canonical) if canonical else None
        if canonical and duplicate is None:
            first_rank[canonical] = rank
        scored.append({
            "rank": rank,
            "prediction": raw,
            "eos_terminated": ended,
            "log_probability": logprob,
            "parse_valid": canonical is not None,
            "canonical_precursors": list(canonical) if canonical else None,
            "duplicate_of_rank": duplicate,
            "exact": canonical == target,
        })
    return {
        "candidates": scored,
        "top_k_exact": {
            f"top{k}": any(item["exact"] for item in scored[:k])
            for k in (1, 3, 5, 10)
        },
    }
