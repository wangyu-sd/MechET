"""Target-blind exhaustive enumeration of the frozen polar FLOW grammar."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Iterator, Mapping, Sequence

from rdkit import Chem

from .grounded_actions import GroundedContainer, GroundedMove
from .landscape_semantics import (
    LandscapeEventSignature,
    LandscapeMappedOccurrence,
    LandscapeStateIdentity,
    ResonanceEnumerationCensored,
    SymmetryEnumerationCensored,
)


_ALLOWED_ELEMENTS = frozenset({1, 6, 7, 8, 9, 15, 16, 17, 35, 53})


@dataclass(frozen=True)
class LocalLandscapeResult:
    """Complete in-domain local edges, or a censored partial attempt audit."""

    complete: bool
    censor_reason: str | None
    candidate_count: int
    attempted_count: int
    executor_accepted_count: int
    executor_rejected_count: int
    executor_rejection_counts: Mapping[str, int]
    domain_rejection_counts: Mapping[str, int]
    successors: tuple[tuple[LandscapeEventSignature, LandscapeMappedOccurrence], ...]

    @property
    def semantic_edge_count(self) -> int:
        return len({event.key for event, _ in self.successors})


@dataclass(frozen=True)
class LandscapeNetworkState:
    state: LandscapeStateIdentity
    minimum_depth: int
    occurrences: tuple[LandscapeMappedOccurrence, ...]


@dataclass(frozen=True)
class LandscapeNetworkEdge:
    source_state_key: str
    target_state_key: str
    event_key: str
    move_count: int
    source_occurrence_id: str
    target_occurrence_id: str


@dataclass(frozen=True)
class LandscapeNetworkResult:
    complete: bool
    censor_reason: str | None
    horizon: int
    states: tuple[LandscapeNetworkState, ...]
    edges: tuple[LandscapeNetworkEdge, ...]
    state_counts_by_depth: Mapping[int, int]
    attempted_by_depth: Mapping[int, int]
    accepted_by_depth: Mapping[int, int]
    occurrence_invariance_verified: bool = False


def polar_primitive_moves(mapped_smiles: str) -> tuple[GroundedMove, ...]:
    """Return every state-derived polar source and compatible sink pair."""
    from mechet.transactional_event_space import MoveInventory

    inventory = MoveInventory.from_state(mapped_smiles)
    moves = {
        GroundedMove(
            GroundedContainer(source.kind, source.atoms),
            GroundedContainer(sink.kind, sink.atoms),
        )
        for source in inventory.polar_sources
        for sink in inventory.compatible_sinks(source)
        if sink.kind in {"ATOM", "BOND"}
    }
    return tuple(sorted(moves, key=GroundedMove.key))


def candidate_count(n: int) -> int:
    """Count every one-move and unordered two-move event with replacement."""
    if n < 0:
        raise ValueError("primitive count must be nonnegative")
    return n + n * (n + 1) // 2


def iter_flow_events(
    primitives: Sequence[GroundedMove],
) -> Iterator[tuple[GroundedMove, ...]]:
    """Yield the full k <= 2 event grammar without proposal truncation."""
    ordered = tuple(sorted(primitives, key=GroundedMove.key))
    if len(set(ordered)) != len(ordered):
        raise ValueError("primitive inventory contains duplicates")
    for move in ordered:
        yield (move,)
    yield from combinations_with_replacement(ordered, 2)


def _parsed_molecule(smiles: str) -> Chem.Mol | None:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    return Chem.MolFromSmiles(smiles, params)


def _atom_formula_and_maps(
    molecule: Chem.Mol,
) -> tuple[dict[int, int], Counter[int], int]:
    by_map: dict[int, int] = {}
    formula: Counter[int] = Counter()
    for atom in molecule.GetAtoms():
        number = atom.GetAtomMapNum()
        if number <= 0 or number in by_map:
            raise ValueError("ATOM_INVENTORY_CHANGED")
        atomic_number = atom.GetAtomicNum()
        by_map[number] = atomic_number
        formula[atomic_number] += 1
        if atomic_number != 1:
            formula[1] += atom.GetTotalNumHs(includeNeighbors=False)
    return by_map, formula, Chem.GetFormalCharge(molecule)


def enumerate_successors(
    source: LandscapeMappedOccurrence,
    *,
    max_event_attempts: int,
    max_automorphisms: int = 100000,
) -> LocalLandscapeResult:
    """Attempt the full polar grammar and retain distinct mapped occurrences."""
    from mechet.forward_expert import verify_electron_step

    if not isinstance(source, LandscapeMappedOccurrence):
        raise TypeError("source must be a mapped landscape occurrence")
    if type(max_event_attempts) is not int or max_event_attempts < 0:
        raise ValueError("max_event_attempts must be a nonnegative integer")
    if type(max_automorphisms) is not int or max_automorphisms < 1:
        raise ValueError("max_automorphisms must be a positive integer")
    original = _parsed_molecule(source.mapped_smiles)
    if original is None:
        raise ValueError("invalid source occurrence")
    source_maps, source_formula, source_charge = _atom_formula_and_maps(original)
    if any(z not in _ALLOWED_ELEMENTS for z in source_maps.values()):
        raise ValueError("source contains an element outside PR18 v1")
    primitives = polar_primitive_moves(source.mapped_smiles)
    total = candidate_count(len(primitives))
    attempts = accepted = rejected = 0
    rejection_codes: Counter[str] = Counter()
    domain_rejections: Counter[str] = Counter()
    successors: list[tuple[LandscapeEventSignature, LandscapeMappedOccurrence]] = []
    seen: set[tuple[str, str]] = set()

    def result(complete: bool, reason: str | None) -> LocalLandscapeResult:
        return LocalLandscapeResult(
            complete=complete,
            censor_reason=reason,
            candidate_count=total,
            attempted_count=attempts,
            executor_accepted_count=accepted,
            executor_rejected_count=rejected,
            executor_rejection_counts=dict(sorted(rejection_codes.items())),
            domain_rejection_counts=dict(sorted(domain_rejections.items())),
            successors=tuple(successors) if complete else (),
        )

    if total > max_event_attempts:
        return result(False, "EVENT_ATTEMPT_CEILING")

    for moves in iter_flow_events(primitives):
        attempts += 1
        execution = verify_electron_step(
            source.mapped_smiles, [move.to_raw() for move in moves])
        if not execution.get("ok"):
            rejected += 1
            rejection_codes[str(execution.get("code", "UNKNOWN"))] += 1
            continue
        accepted += 1
        target_smiles = execution.get("state_smiles")
        target_mol = _parsed_molecule(target_smiles) if isinstance(target_smiles, str) else None
        if target_mol is None:
            domain_rejections["EXECUTOR_OUTPUT_INVALID"] += 1
            return result(False, "EXECUTOR_OUTPUT_INVALID")
        try:
            target_maps, target_formula, target_charge = _atom_formula_and_maps(target_mol)
        except ValueError:
            domain_rejections["ATOM_INVENTORY_CHANGED"] += 1
            return result(False, "ATOM_INVENTORY_CHANGED")
        if target_maps.keys() != source_maps.keys():
            domain_rejections["ATOM_INVENTORY_CHANGED"] += 1
            return result(False, "ATOM_INVENTORY_CHANGED")
        if target_maps != source_maps:
            domain_rejections["ATOM_ELEMENT_CHANGED"] += 1
            return result(False, "ATOM_ELEMENT_CHANGED")
        if target_formula != source_formula or target_charge != source_charge:
            domain_rejections["FORMULA_CHANGED"] += 1
            return result(False, "FORMULA_CHANGED")
        if any(atom.GetIsotope() for atom in target_mol.GetAtoms()):
            domain_rejections["ISOTOPE_OUTSIDE_DOMAIN"] += 1
            continue
        if any(atom.GetNumRadicalElectrons() for atom in target_mol.GetAtoms()):
            domain_rejections["RADICAL_OUTSIDE_DOMAIN"] += 1
            continue
        if any(z not in _ALLOWED_ELEMENTS for z in target_maps.values()):
            domain_rejections["ELEMENT_OUTSIDE_DOMAIN"] += 1
            continue
        try:
            occurrence = LandscapeMappedOccurrence.from_smiles(
                f"{source.occurrence_id}:m2:{attempts}", target_smiles,
                source.state.context)
            signature = LandscapeEventSignature.from_transition(
                source, occurrence, [move.to_raw() for move in moves],
                max_automorphisms=max_automorphisms)
        except SymmetryEnumerationCensored:
            return result(False, "SYMMETRY_LIMIT")
        except ResonanceEnumerationCensored:
            return result(False, "RESONANCE_LIMIT")
        except ValueError:
            return result(False, "EVENT_ID_INVALID")
        identity = (signature.key, occurrence.mapped_smiles)
        if identity not in seen:
            seen.add(identity)
            successors.append((signature, occurrence))
    return result(True, None)


class ExactLandscapeEnumerator:
    """Breadth-first semantic network using complete local event grammars."""

    def enumerate(
        self,
        root: LandscapeMappedOccurrence,
        *,
        horizon: int = 4,
        max_event_attempts_per_state: int,
        max_states: int,
        max_edges: int,
    ) -> LandscapeNetworkResult:
        if not isinstance(root, LandscapeMappedOccurrence):
            raise TypeError("root must be a mapped landscape occurrence")
        for name, value, minimum in (
            ("horizon", horizon, 0),
            ("max_event_attempts_per_state", max_event_attempts_per_state, 0),
            ("max_states", max_states, 1),
            ("max_edges", max_edges, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

        root_key = root.state.key
        state_data: dict[str, dict] = {
            root_key: {"state": root.state, "depth": 0, "occurrences": [root]}
        }
        pending = deque([root_key])
        edges: list[LandscapeNetworkEdge] = []
        seen_edges: set[tuple[str, str, str]] = set()
        attempted_by_depth: Counter[int] = Counter()
        accepted_by_depth: Counter[int] = Counter()

        def result(complete: bool, reason: str | None) -> LandscapeNetworkResult:
            states = tuple(
                LandscapeNetworkState(
                    row["state"], row["depth"], tuple(row["occurrences"]))
                for row in state_data.values())
            counts = dict(sorted(Counter(row.minimum_depth for row in states).items()))
            return LandscapeNetworkResult(
                complete, reason, horizon, states, tuple(edges), counts,
                dict(sorted(attempted_by_depth.items())),
                dict(sorted(accepted_by_depth.items())))

        while pending:
            source_key = pending.popleft()
            row = state_data[source_key]
            depth = row["depth"]
            if depth >= horizon:
                continue
            source_occurrence = row["occurrences"][0]
            local = enumerate_successors(
                source_occurrence,
                max_event_attempts=max_event_attempts_per_state)
            attempted_by_depth[depth] += local.attempted_count
            accepted_by_depth[depth] += local.executor_accepted_count
            if not local.complete:
                return result(False, f"LOCAL:{local.censor_reason}")

            for event, successor in local.successors:
                target_key = successor.state.key
                edge_identity = (source_key, event.key, target_key)
                if target_key not in state_data and len(state_data) >= max_states:
                    return result(False, "STATE_CEILING")
                if edge_identity not in seen_edges and len(edges) >= max_edges:
                    return result(False, "EDGE_CEILING")
                if target_key not in state_data:
                    state_data[target_key] = {
                        "state": successor.state,
                        "depth": depth + 1,
                        "occurrences": [],
                    }
                    pending.append(target_key)
                state_data[target_key]["occurrences"].append(successor)
                if edge_identity in seen_edges:
                    continue
                seen_edges.add(edge_identity)
                edges.append(LandscapeNetworkEdge(
                    source_key, target_key, event.key, event.move_count,
                    source_occurrence.occurrence_id, successor.occurrence_id))
        return result(True, None)
