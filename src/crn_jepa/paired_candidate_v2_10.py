"""Pure correspondence and comparison for the PR18 v2.10 paired scan."""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem

from .exact_landscape import iter_flow_events
from .grounded_actions import GroundedContainer, GroundedMove


def _mapped_molecule(smiles: str) -> Chem.Mol:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    molecule = Chem.MolFromSmiles(smiles, params)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError("invalid mapped atom graph")
    labels = [atom.GetAtomMapNum() for atom in molecule.GetAtoms()]
    if any(label <= 0 for label in labels) or len(labels) != len(set(labels)):
        raise ValueError("mapped atom graph needs unique positive maps")
    return molecule


def map_bijection(left_raw: str, right_raw: str) -> dict[int, int]:
    """Reconstruct the frozen sparse/high map permutation, including H."""
    left = _mapped_molecule(left_raw)
    right = _mapped_molecule(right_raw)
    labels = sorted(atom.GetAtomMapNum() for atom in left.GetAtoms())
    if left.GetNumAtoms() != right.GetNumAtoms():
        raise ValueError("mapped atom count changed")
    base = max(labels) + 1000
    mapping = {label: base + 37 * (len(labels) - rank)
               for rank, label in enumerate(labels)}
    if max(mapping.values()) >= 2**31:
        raise ValueError("mapped atom label overflow")
    right_labels = {atom.GetAtomMapNum() for atom in right.GetAtoms()}
    if set(mapping.values()) != right_labels:
        raise ValueError("mapped atom permutation mismatch")
    left_elements = {mapping[atom.GetAtomMapNum()]: atom.GetAtomicNum()
                     for atom in left.GetAtoms()}
    right_elements = {atom.GetAtomMapNum(): atom.GetAtomicNum()
                      for atom in right.GetAtoms()}
    if left_elements != right_elements:
        raise ValueError("mapped atom element mismatch")
    return mapping


def mapped_graph_equal(left: str, right: str,
                       bijection: dict[int, int]) -> bool:
    """Compare canonical mapped graphs after one global label translation."""
    first = _mapped_molecule(left)
    second = _mapped_molecule(right)
    if (set(bijection) != {atom.GetAtomMapNum() for atom in first.GetAtoms()}
            or set(bijection.values()) != {
                atom.GetAtomMapNum() for atom in second.GetAtoms()}):
        raise ValueError("mapped atom bijection does not cover both graphs")
    for atom in first.GetAtoms():
        atom.SetAtomMapNum(bijection[atom.GetAtomMapNum()])
    return (Chem.MolToSmiles(first, canonical=True, isomericSmiles=True)
            == Chem.MolToSmiles(second, canonical=True, isomericSmiles=True))


def _translate_move(move: GroundedMove,
                    bijection: dict[int, int]) -> GroundedMove:
    def container(value: GroundedContainer) -> GroundedContainer:
        try:
            atoms = tuple(bijection[number] for number in value.atom_maps)
        except KeyError as error:
            raise ValueError("primitive move references an absent atom map") from error
        return GroundedContainer(value.kind, atoms)

    return GroundedMove(container(move.source), container(move.sink),
                        move.electrons)


def pair_moves(
    left: tuple[GroundedMove, ...], right: tuple[GroundedMove, ...],
    bijection: dict[int, int],
) -> tuple[tuple[int, int], ...]:
    """Pair the complete k≤2 grammars by translated move identity."""
    translated = tuple(_translate_move(move, bijection) for move in left)
    if (len(set(left)) != len(left) or len(set(right)) != len(right)
            or len(left) != len(right) or set(translated) != set(right)):
        raise ValueError("primitive sets are not bijective")
    right_candidates = {
        moves: index for index, moves in enumerate(iter_flow_events(right))
    }
    pairs = []
    for index, moves in enumerate(iter_flow_events(left)):
        mapped = tuple(sorted((_translate_move(move, bijection)
                               for move in moves), key=GroundedMove.key))
        try:
            pairs.append((index, right_candidates[mapped]))
        except KeyError as error:
            raise ValueError("candidate move pair is missing") from error
    if (len(pairs) != len(right_candidates)
            or len({right_index for _, right_index in pairs}) != len(pairs)):
        raise ValueError("candidate move pairing is not bijective")
    return tuple(pairs)


@dataclass(frozen=True)
class CandidateObservation:
    status: str
    executor_code: str | None
    target_state_key: str | None
    event_key: str | None


@dataclass(frozen=True)
class CandidateComparison:
    executor_status_equal: bool
    executor_code_equal: bool
    mapped_target_equal: bool | None
    target_state_equal: bool | None
    event_key_equal: bool | None
    first_difference: str


def classify_pair(
    left: CandidateObservation, right: CandidateObservation,
    mapped_target_equal: bool | None,
) -> CandidateComparison:
    """Retain every comparable flag and identify the first divergent layer."""
    status_equal = left.status == right.status
    code_equal = left.executor_code == right.executor_code
    both_valid = left.status == right.status == "VALID"
    target_equal = (left.target_state_key == right.target_state_key
                    if both_valid else None)
    event_equal = (left.event_key == right.event_key if both_valid else None)
    if both_valid and mapped_target_equal is None:
        raise ValueError("valid paired targets require a mapped graph comparison")
    mapped_equal = mapped_target_equal if both_valid else None
    if not status_equal:
        first = "EXECUTOR_STATUS"
    elif not code_equal:
        first = "EXECUTOR_CODE"
    elif mapped_equal is False:
        first = "MAPPED_TARGET"
    elif target_equal is False:
        first = "TARGET_STATE_KEY"
    elif event_equal is False:
        first = "EVENT_SIGNATURE"
    else:
        first = "NONE"
    return CandidateComparison(status_equal, code_equal, mapped_equal,
                               target_equal, event_equal, first)
