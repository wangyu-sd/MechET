"""Map-free changed-environment fingerprints for PR17 S4."""

from __future__ import annotations

from bisect import bisect_right
import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_EDGES = (0.2, 0.4, 0.6, 0.8)


def _side_counts(smiles: str) -> dict[int, int]:
    if not isinstance(smiles, str) or not smiles or any(not part for part in smiles.split('.')):
        raise ValueError('reaction side is empty or malformed')
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError('reaction side cannot be parsed')
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    return dict(_MORGAN.GetCountFingerprint(molecule).GetNonzeroElements())


def reaction_difference_bits(source: str, target: str) -> np.ndarray:
    """Mark folded Morgan environments whose counts change across a reaction."""
    before = _side_counts(source)
    after = _side_counts(target)
    result = np.zeros(2048, dtype=np.uint8)
    for bit in before.keys() | after.keys():
        if before.get(bit, 0) != after.get(bit, 0):
            result[bit] = 1
    return result


def tanimoto_max(query: np.ndarray, gallery: np.ndarray, gallery_ids: list[str]) -> tuple[float, str]:
    """Direct exact reference search; zero vectors receive similarity zero."""
    if (query.ndim != 1 or gallery.ndim != 2 or gallery.shape[1] != query.size or
            gallery.shape[0] == 0 or len(gallery_ids) != gallery.shape[0] or
            len(set(gallery_ids)) != len(gallery_ids) or
            not all(isinstance(value, str) and value for value in gallery_ids) or
            not np.isin(query, (0, 1)).all() or not np.isin(gallery, (0, 1)).all()):
        raise ValueError('invalid reaction novelty query/gallery')
    query_bool = query.astype(bool, copy=False)
    best_score = -1.0
    best_id = ''
    for candidate, exposure_id in zip(gallery, gallery_ids, strict=True):
        candidate_bool = candidate.astype(bool, copy=False)
        union = int(np.logical_or(query_bool, candidate_bool).sum())
        score = (float(np.logical_and(query_bool, candidate_bool).sum()) / union
                 if union else 0.0)
        if score > best_score or score == best_score and exposure_id < best_id:
            best_score, best_id = score, exposure_id
    return best_score, best_id


def similarity_bin(value: float) -> int:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError('similarity outside [0,1]')
    return bisect_right(_EDGES, value)
