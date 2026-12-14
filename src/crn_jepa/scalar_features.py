"""Fixed, goal-blind features for the Phase-4 scalar critic control."""

from __future__ import annotations

from typing import Mapping

from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from .schema import ElectronEvent, ReactionState, Species


_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)


def _state_molecule(state: ReactionState, species: Mapping[str, Species]):
    smiles = ".".join(sorted(
        species[instance.species_id].canonical_smiles
        for instance in state.species
    ))
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"cannot parse canonical state {state.state_id}")
    return molecule


def _state_descriptors(molecule) -> dict[str, float]:
    atoms = tuple(molecule.GetAtoms())
    return {
        "atoms": float(len(atoms)),
        "bonds": float(molecule.GetNumBonds()),
        "hetero_atoms": float(sum(atom.GetAtomicNum() not in (1, 6) for atom in atoms)),
        "aromatic_atoms": float(sum(atom.GetIsAromatic() for atom in atoms)),
        "formal_charge": float(sum(atom.GetFormalCharge() for atom in atoms)),
        "radical_electrons": float(sum(atom.GetNumRadicalElectrons() for atom in atoms)),
        "rings": float(molecule.GetRingInfo().NumRings()),
        "fragments": float(len(Chem.GetMolFrags(molecule))),
        "molecular_weight": float(Descriptors.MolWt(molecule)),
    }


def first_action_features(
    root: ReactionState,
    event: ElectronEvent,
    successor: ReactionState | None,
    species: Mapping[str, Species],
    *,
    policy_logprob: float | None,
    policy_rank: int | None,
) -> dict[str, float]:
    """Encode only data available after the first executor call.

    Endpoint, reference identity, reaction ID, continuation and labels are not
    accepted as inputs. The immediate executor successor is allowed.
    """
    if event.source_state_id != root.state_id:
        raise ValueError("first-action feature source mismatch")
    root_molecule = _state_molecule(root, species)
    root_bits = set(_MORGAN.GetFingerprint(root_molecule).GetOnBits())
    features: dict[str, float] = {
        "policy_logprob": float(policy_logprob if policy_logprob is not None else -100.0),
        "policy_rank": float(policy_rank or 0),
        "move_count": float(len(event.moves)),
        "electron_count": float(sum(move.electron_delta for move in event.moves)),
    }
    for key, value in _state_descriptors(root_molecule).items():
        features[f"root_{key}"] = value
    for bit in root_bits:
        features[f"root_fp_{bit}"] = 1.0

    raw_moves = event.metadata.get("raw_moves") or ()
    for index, move in enumerate(event.moves):
        features[f"move_type_{move.move_type}"] = (
            features.get(f"move_type_{move.move_type}", 0.0) + 1.0
        )
        if move.source_site_code is not None:
            key = f"source_site_bucket_{int(move.source_site_code) % 64}"
            features[key] = features.get(key, 0.0) + 1.0
        if move.sink_site_code is not None:
            key = f"sink_site_bucket_{int(move.sink_site_code) % 64}"
            features[key] = features.get(key, 0.0) + 1.0
        if index < len(raw_moves):
            for role in ("source", "sink"):
                kind = str(raw_moves[index][role]["kind"])
                key = f"{role}_kind_{kind}"
                features[key] = features.get(key, 0.0) + 1.0

    if successor is not None:
        successor_molecule = _state_molecule(successor, species)
        successor_bits = set(_MORGAN.GetFingerprint(successor_molecule).GetOnBits())
        next_descriptors = _state_descriptors(successor_molecule)
        for key, value in next_descriptors.items():
            features[f"successor_{key}"] = value
            features[f"delta_{key}"] = value - features[f"root_{key}"]
        for bit in successor_bits:
            features[f"successor_fp_{bit}"] = 1.0
        for bit in root_bits ^ successor_bits:
            features[f"delta_fp_{bit}"] = (
                1.0 if bit in successor_bits else -1.0
            )
    return features
