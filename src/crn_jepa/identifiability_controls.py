"""Leakage-safe inputs for the Phase-4 observed-future controls."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import random

import numpy as np

import rdkit
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .model_inputs import event_to_view
from .future_identifiability import _state_chemistry_profile
from .schema import ElectronEvent, ReactionState, Species


_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
_HORIZONS = (1, 2, 4)


def _fingerprint(state: ReactionState, species: Mapping[str, Species]) -> tuple[float, ...]:
    smiles = ".".join(sorted(
        species[instance.species_id].canonical_smiles
        for instance in state.species for _ in range(instance.count)
    ))
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid state chemistry: {state.state_id}")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    bits = set(_MORGAN.GetFingerprint(molecule).GetOnBits())
    return tuple(float(bit in bits) for bit in range(256))


def _action_features(event: ElectronEvent) -> dict[str, float]:
    view = event_to_view(event)
    result = {
        f"action_family_{view.event_family}": 1.0,
        f"action_direction_{view.direction.value}": 1.0,
        "action_move_count": float(len(view.moves)),
    }
    for move in view.moves:
        for key, value in (
            (f"action_move_{move.move_type}", 1.0),
            ("action_electron_delta", float(move.electron_delta)),
            ("action_charge_delta", float(move.charge_delta)),
            ("action_radical_delta", float(move.radical_delta)),
        ):
            result[key] = result.get(key, 0.0) + value
        for role in ("source", "sink"):
            code = getattr(move, f"{role}_site_code")
            if code is not None:
                key = f"action_{role}_site_bucket_{int(code) % 64}"
                result[key] = result.get(key, 0.0) + 1.0
                key = f"action_{role}_site_present"
                result[key] = result.get(key, 0.0) + 1.0
    return result


def _window_key(row: Mapping) -> tuple[str, str, int, int]:
    return (
        str(row["split"]), str(row["reaction_id"]),
        int(row["segment_index"]), int(row["start_index"]),
    )


def build_control_examples(
    windows: Iterable[Mapping],
    states: Mapping[str, ReactionState],
    species: Mapping[str, Species],
    events: Mapping[str, ElectronEvent],
) -> tuple[dict, ...]:
    """Pair every observed future with its verified exact first successor."""
    if rdkit.__version__ != "2024.09.6":
        raise ValueError("D1 requires RDKit 2024.09.6")
    rows = tuple(windows)
    immediate = {}
    for row in rows:
        if int(row["horizon"]) == 1:
            key = _window_key(row)
            target = str(row["target_state_id"])
            if key in immediate and immediate[key] != target:
                raise ValueError("conflicting immediate successor")
            immediate[key] = target
    fingerprints: dict[str, tuple[float, ...]] = {}

    def fp(state_id: str) -> tuple[float, ...]:
        if state_id not in fingerprints:
            fingerprints[state_id] = _fingerprint(states[state_id], species)
        return fingerprints[state_id]

    examples = []
    for row in rows:
        horizon = int(row["horizon"])
        if horizon not in _HORIZONS:
            continue
        root_id = str(row["root_state_id"])
        event_id = str(row["first_event_id"])
        event = events[event_id]
        if event.source_state_id != root_id:
            raise ValueError("first event source mismatch")
        successor_id = event.target_state_id
        if successor_id is None or successor_id not in states:
            raise ValueError("missing first executor successor")
        if immediate.get(_window_key(row)) != successor_id:
            raise ValueError("first event/immediate successor mismatch")
        target_id = str(row["target_state_id"])
        if target_id not in states:
            raise ValueError("missing observed future target")
        examples.append({
            "query_id": "|".join((
                str(row["split"]), str(row["reaction_id"]),
                str(row["segment_index"]), str(row["start_index"]),
                str(horizon),
            )),
            "split": str(row["split"]),
            "reaction_id": str(row["reaction_id"]),
            "segment_index": int(row["segment_index"]),
            "start_index": int(row["start_index"]),
            "root_state_id": root_id,
            "first_event_id": event_id,
            "immediate_successor_state_id": successor_id,
            "target_state_id": target_id,
            "horizon": horizon,
            "root_fingerprint": fp(root_id),
            "successor_fingerprint": fp(successor_id),
            "target_fingerprint": fp(target_id),
            "action_features": _action_features(event),
        })
    return tuple(examples)


def control_features(example: Mapping, condition: str) -> dict[str, float]:
    """Return only model-visible features for one frozen condition."""
    if condition not in {
        "current_only", "action_conditioned", "action_removed", "executor_successor",
    }:
        raise ValueError(f"unknown condition: {condition}")
    horizon = int(example["horizon"])
    if horizon not in _HORIZONS:
        raise ValueError("unsupported ranking horizon")
    features = {f"horizon_{horizon}": 1.0}
    features.update({
        f"root_fp_{i}": value
        for i, value in enumerate(example["root_fingerprint"]) if value
    })
    if condition == "action_conditioned":
        features.update(example["action_features"])
    elif condition == "executor_successor":
        features.update({
            f"successor_fp_{i}": value
            for i, value in enumerate(example["successor_fingerprint"]) if value
        })
    return features


def shuffle_action_features(
    examples: Iterable[Mapping],
    states: Mapping[str, ReactionState],
    species: Mapping[str, Species],
    *,
    seed: int,
) -> tuple[tuple[dict, ...], dict[str, int]]:
    """Permute actions within split, horizon and current-chemistry strata."""
    rows = tuple(examples)
    grouped: dict[tuple, list[int]] = defaultdict(list)
    profiles = {}
    for index, row in enumerate(rows):
        state_id = str(row["root_state_id"])
        if state_id not in profiles:
            profiles[state_id] = _state_chemistry_profile(states[state_id], species)[0]
        grouped[(str(row["split"]), int(row["horizon"]), profiles[state_id])].append(index)
    output = [dict(row) for row in rows]
    rng = random.Random(seed)
    no_substitute = 0
    unchanged_permutation = 0
    for indices in grouped.values():
        signatures = {
            index: tuple(sorted(rows[index]["action_features"].items()))
            for index in indices
        }
        counts = Counter(signatures.values())
        rng.shuffle(indices)
        indices.sort(key=lambda index: signatures[index])
        offset = max(counts.values())
        for position, index in enumerate(indices):
            donor = indices[(position + offset) % len(indices)]
            output[index]["action_features"] = dict(rows[donor]["action_features"])
            if "first_event_id" in rows[donor]:
                output[index]["shuffled_first_event_id"] = rows[donor]["first_event_id"]
            if "query_id" in rows[donor]:
                output[index]["shuffled_action_donor_query_id"] = rows[donor]["query_id"]
            if len(counts) == 1:
                no_substitute += 1
            elif signatures[index] == signatures[donor]:
                unchanged_permutation += 1
    return tuple(output), {
        "total": len(rows),
        "changed": len(rows) - no_substitute - unchanged_permutation,
        "no_substitute": no_substitute,
        "unchanged_permutation": unchanged_permutation,
    }


def matched_candidate_ids(
    examples: Iterable[Mapping],
    states: Mapping[str, ReactionState],
    species: Mapping[str, Species],
) -> dict[str, tuple[str, ...]]:
    """Give each observed target its full same-size/charge, distinct-chemistry pool."""
    ids = sorted({str(row["target_state_id"]) for row in examples})
    profiles = {
        state_id: _state_chemistry_profile(states[state_id], species)
        for state_id in ids
    }
    by_stratum: dict[tuple[int, int], list[str]] = defaultdict(list)
    for state_id, (stratum, _) in profiles.items():
        by_stratum[stratum].append(state_id)
    return {
        target_id: tuple(sorted((target_id,) + tuple(
            candidate for candidate in by_stratum[profiles[target_id][0]]
            if profiles[candidate][1] != profiles[target_id][1]
        )))
        for target_id in ids
    }


def retrieval_rank(scores: Mapping[str, float], true_state_id: str) -> int:
    """Use canonical state ID for reproducible exact-score ties."""
    return sorted(scores, key=lambda key: (-scores[key], key)).index(true_state_id) + 1


def score_retrieval_rows(
    eligible_query_ids: Iterable[str],
    predictions: Mapping[str, Mapping[str, tuple[float, ...]]],
    candidates: Mapping[str, tuple[str, ...]],
    true_targets: Mapping[str, str],
    target_fingerprints: Mapping[str, tuple[float, ...]],
) -> dict[str, tuple[dict, ...]]:
    """Score every control on precisely the same eligible queries."""
    query_ids = tuple(eligible_query_ids)
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("duplicate eligible query IDs")
    required = set(query_ids)
    if not predictions or any(set(rows) != required for rows in predictions.values()):
        raise ValueError("controls must have identical eligible query IDs")
    output = {}
    for condition, rows in predictions.items():
        scored = []
        for query_id in query_ids:
            prediction = np.asarray(rows[query_id], dtype=float)
            if prediction.size != 256 and prediction.size != len(
                target_fingerprints[true_targets[query_id]]
            ):
                raise ValueError("prediction fingerprint width mismatch")
            values = {}
            norm = np.linalg.norm(prediction)
            for state_id in candidates[query_id]:
                target = np.asarray(target_fingerprints[state_id], dtype=float)
                denominator = norm * np.linalg.norm(target)
                values[state_id] = (
                    float(np.dot(prediction, target) / denominator)
                    if denominator else 0.0
                )
            true_id = true_targets[query_id]
            if true_id not in values or len(values) < 2:
                raise ValueError("eligible retrieval pool lacks true target or negative")
            scored.append({
                "query_id": query_id,
                "rank": retrieval_rank(values, true_id),
                "positive_cosine": values[true_id],
                "pool_size": len(values),
            })
        output[condition] = tuple(scored)
    return output
