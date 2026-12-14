"""Frozen trajectory windows for Phase-4 future-identifiability audits."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from statistics import median

from rdkit import Chem

from .schema import ReactionState, Species


def freeze_windows(
    trajectories: Iterable[Mapping],
    horizons: tuple[int, ...] = (1, 2, 4, 8),
    *,
    expected_split: str | None = None,
) -> tuple[dict, ...]:
    """Keep each observed future, keyed by the exact first event ID."""
    if not horizons or len(horizons) != len(set(horizons)) or any(h < 1 for h in horizons):
        raise ValueError("horizons must be distinct positive integers")
    windows = []
    for trajectory in trajectories:
        split = str(trajectory["split"])
        if expected_split is not None and split != expected_split:
            raise ValueError("trajectory split mismatch")
        reaction_id = str(trajectory["reaction_id"])
        if not reaction_id:
            raise ValueError("trajectory reaction ID is empty")
        for segment_index, segment in enumerate(trajectory["segments"]):
            states = tuple(segment["state_ids"])
            events = tuple(segment["event_ids"])
            if len(states) != len(events) + 1:
                raise ValueError("segment length mismatch")
            if not all(isinstance(value, str) and value for value in states + events):
                raise ValueError("segment contains an empty identifier")
            for horizon in horizons:
                for start in range(len(events) - horizon + 1):
                    windows.append({
                        "split": split,
                        "reaction_id": reaction_id,
                        "segment_index": segment_index,
                        "start_index": start,
                        "root_state_id": states[start],
                        "first_event_id": events[start],
                        "target_state_id": states[start + horizon],
                        "horizon": horizon,
                    })
    return tuple(windows)


def summarize_future_multiplicity(
    windows: Iterable[Mapping],
    *,
    horizons: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[int, dict]:
    """Count observed distinct futures without assuming unobserved ones absent."""
    counts: Counter[int] = Counter()
    reactions: dict[int, set[str]] = defaultdict(set)
    futures: dict[int, dict[tuple[str, str], set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for row in windows:
        horizon = int(row["horizon"])
        counts[horizon] += 1
        reactions[horizon].add(str(row["reaction_id"]))
        futures[horizon][
            (str(row["root_state_id"]), str(row["first_event_id"]))
        ].add(str(row["target_state_id"]))
    return {
        horizon: {
            "windows": counts[horizon],
            "independent_reactions": len(reactions[horizon]),
            "root_action_keys": len(futures[horizon]),
            "multiple_future_keys": sum(
                len(targets) > 1 for targets in futures[horizon].values()
            ),
            "max_observed_futures_per_key": max(
                map(len, futures[horizon].values()), default=0,
            ),
        }
        for horizon in horizons
    }


def _state_chemistry_profile(
    state: ReactionState,
    species: Mapping[str, Species],
) -> tuple[tuple[int, int], tuple[tuple[str, int], ...]]:
    members = []
    heavy_atoms = 0
    formal_charge = 0
    for instance in state.species:
        item = species[instance.species_id]
        molecule = Chem.MolFromSmiles(item.canonical_smiles)
        if molecule is None:
            raise ValueError(f"invalid canonical species {item.species_id}")
        heavy_atoms += molecule.GetNumHeavyAtoms() * instance.count
        formal_charge += item.formal_charge * instance.count
        members.extend(
            [(item.canonical_smiles, item.formal_charge)] * instance.count
        )
    return (heavy_atoms, formal_charge), tuple(sorted(members))


def matched_future_negatives(
    true_state_id: str,
    candidate_state_ids: Iterable[str],
    states: Mapping[str, ReactionState],
    species: Mapping[str, Species],
) -> tuple[str, ...]:
    """Return same-size/charge non-equivalent canonical future states."""
    target_stratum, target_chemistry = _state_chemistry_profile(
        states[true_state_id], species,
    )
    return tuple(sorted(
        state_id for state_id in set(candidate_state_ids)
        if state_id != true_state_id
        and (profile := _state_chemistry_profile(states[state_id], species))[0]
        == target_stratum
        and profile[1] != target_chemistry
    ))


def audit_candidate_support(
    windows: Iterable[Mapping],
    states: Mapping[str, ReactionState],
    species: Mapping[str, Species],
    *,
    horizons: tuple[int, ...] = (1, 2, 4, 8),
    expected_split: str | None = None,
) -> dict[int, dict]:
    """Measure future-negative availability without scoring a model."""
    rows = tuple(windows)
    splits = {str(row["split"]) for row in rows}
    if expected_split is not None:
        splits.add(expected_split)
    if len(splits) != 1 or not splits <= {"train", "valid"}:
        raise ValueError("candidate support requires one train or valid split")
    split = next(iter(splits))
    minimum_reactions = 20 if split == "train" else 10
    grouped: dict[int, list[Mapping]] = defaultdict(list)
    for row in rows:
        horizon = int(row["horizon"])
        if horizon not in horizons:
            raise ValueError("future window horizon not requested")
        grouped[horizon].append(row)

    result = {}
    for horizon in horizons:
        group = grouped[horizon]
        candidate_ids = sorted({str(row["target_state_id"]) for row in group})
        profiles = {
            state_id: _state_chemistry_profile(states[state_id], species)
            for state_id in candidate_ids
        }
        strata: dict[tuple[int, int], list[str]] = defaultdict(list)
        for state_id, (stratum, _) in profiles.items():
            strata[stratum].append(state_id)
        pool_sizes = {}
        for state_id in candidate_ids:
            stratum, signature = profiles[state_id]
            pool_sizes[state_id] = sum(
                profiles[other][1] != signature
                for other in strata[stratum]
            )
        sizes = [pool_sizes[str(row["target_state_id"])] for row in group]
        reactions = {str(row["reaction_id"]) for row in group}
        covered = sum(size > 0 for size in sizes)
        eligible_reactions = {
            str(row["reaction_id"])
            for row, size in zip(group, sizes) if size > 0
        }
        if not group:
            reason = "no_windows"
        elif not covered:
            reason = "no_matched_negatives"
        elif len(eligible_reactions) < minimum_reactions:
            reason = "insufficient_eligible_reactions"
        else:
            reason = None
        result[horizon] = {
            "split": split,
            "windows": len(group),
            "independent_reactions": len(reactions),
            "eligible_independent_reactions": len(eligible_reactions),
            "minimum_eligible_reactions": minimum_reactions,
            "candidate_states": len(candidate_ids),
            "matched_negative_windows": covered,
            "empty_matched_negative_windows": len(group) - covered,
            "matched_negatives_min": min(sizes) if sizes else None,
            "matched_negatives_median": float(median(sizes)) if sizes else None,
            "matched_negatives_max": max(sizes) if sizes else None,
            "status": "supported" if reason is None else "underpowered",
            "reason": reason,
        }
    return result
