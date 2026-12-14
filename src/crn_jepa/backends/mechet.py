"""MechET electron executor backend for Phase-0.

This optional lineage adapter reuses MechET's formal electron verifier and
state-derived FLOW inventory. Sparse BE_DELTA candidates are generated without
gold information using the same O(n^2) single-edit action contract as the
MechET graph-policy direction; the executor remains authoritative.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from typing import Iterable, Mapping, Sequence

from rdkit import Chem

from ..chemistry.rdkit_backend import (
    diff_state_instances,
    mapped_state_to_records,
    parse_smiles,
)
from ..chemistry.site_codes import container_site_code
from ..execution import (
    ExecutedStep,
    ExecutionBackend,
    ExecutionOccurrence,
    ExecutionSession,
)
from ..grounded_actions import GroundedMove
from ..ids import canonical_json, stable_hash
from ..model_inputs import event_to_view
from ..schema import (
    ElectronEvent,
    ElectronMove,
    EventDirection,
    EvidenceKind,
    ReactionState,
    Species,
)


_PROPOSAL_SCHEDULE = (
    "flow2", "flow1", "be1", "flow3", "flow2", "flow4", "flow5"
)


def balanced_proposal_order(
    streams: Mapping[str, Iterable[ElectronEvent]],
    *,
    limit: int,
) -> tuple[ElectronEvent, ...]:
    """Deterministic gold-blind slate across event cardinalities."""
    if limit < 1:
        return ()
    active = {
        name: iter(streams[name])
        for name in set(_PROPOSAL_SCHEDULE)
        if name in streams
    }
    output: list[ElectronEvent] = []
    seen: set[tuple] = set()
    while active and len(output) < limit:
        for name in _PROPOSAL_SCHEDULE:
            iterator = active.get(name)
            if iterator is None:
                continue
            try:
                event = next(iterator)
            except StopIteration:
                del active[name]
                continue
            key = event_to_view(event).semantic_key()
            if key in seen:
                continue
            seen.add(key)
            output.append(event)
            if len(output) >= limit:
                break
    return tuple(output)


class MechETElectronBackend:
    backend_id = "mechet_electron_v1"

    def __init__(self) -> None:
        try:
            from mechet.forward_expert import verify_electron_step
            from mechet.transactional_event_space import MoveInventory
        except ImportError as exc:
            raise ImportError(
                "MechETElectronBackend requires the MechET package on PYTHONPATH"
            ) from exc
        self._verify = verify_electron_step
        self._inventory_cls = MoveInventory

    def bind(
        self,
        *,
        state: ReactionState,
        occurrence: ExecutionOccurrence,
        species: Mapping[str, Species],
    ) -> ExecutionSession:
        if occurrence.backend != self.backend_id:
            raise ValueError(
                f"occurrence backend mismatch: {occurrence.backend}"
            )
        if occurrence.canonical_state_id != state.state_id:
            raise ValueError("occurrence does not match canonical state")
        mapped_smiles = str(
            occurrence.private_payload.get("mapped_smiles") or ""
        )
        if not mapped_smiles:
            raise ValueError("MechET occurrence lacks private mapped_smiles")
        return _MechETSession(
            backend=self,
            state=state,
            occurrence=occurrence,
            species=species,
            mapped_smiles=mapped_smiles,
        )


class _MechETSession:
    def __init__(
        self,
        *,
        backend: MechETElectronBackend,
        state: ReactionState,
        occurrence: ExecutionOccurrence,
        species: Mapping[str, Species],
        mapped_smiles: str,
    ) -> None:
        self._backend = backend
        self._state = state
        self._occurrence = occurrence
        self._base_species = species
        self._dynamic_species: dict[str, Species] = {}
        self._mapped_smiles = mapped_smiles

    @property
    def state(self) -> ReactionState:
        return self._state

    @property
    def occurrence(self) -> ExecutionOccurrence:
        return self._occurrence

    def get_species(self, species_id: str) -> Species:
        if species_id in self._dynamic_species:
            return self._dynamic_species[species_id]
        return self._base_species[species_id]

    def _flow_candidate(self, raw_move: Mapping) -> ElectronEvent:
        source = raw_move.get("source") or None
        sink = raw_move.get("sink") or None
        move = ElectronMove(
            move_type="electron_flow",
            source=canonical_json(source) if source else None,
            sink=canonical_json(sink) if sink else None,
            electron_delta=int(raw_move.get("electrons") or 2),
            source_site_code=container_site_code(self._mapped_smiles, source),
            sink_site_code=container_site_code(self._mapped_smiles, sink),
            metadata={"source_payload": dict(raw_move)},
        )
        return self._event_from_moves(
            family="FLOW",
            normalized=(move,),
            raw_moves=(dict(raw_move),),
            generator="MechET.MoveInventory",
        )

    def _be_candidate(self, payload: Mapping) -> ElectronEvent:
        normalized: list[ElectronMove] = []
        for item in payload.get("bond_deltas") or ():
            container = {
                "kind": "BOND",
                "atoms": list(item.get("atoms") or ()),
            }
            normalized.append(
                ElectronMove(
                    move_type="bond_electron_delta",
                    source=canonical_json(container),
                    sink=None,
                    electron_delta=int(item.get("delta") or 0),
                    source_site_code=container_site_code(
                        self._mapped_smiles, container
                    ),
                    metadata={"source_payload": dict(item)},
                )
            )
        for item in payload.get("charge_actions") or ():
            container = {
                "kind": "ATOM",
                "atoms": [item.get("atom_map")],
            }
            normalized.append(
                ElectronMove(
                    move_type="formal_charge_delta",
                    source=canonical_json(container),
                    sink=None,
                    charge_delta=int(item.get("q1") or 0)
                    - int(item.get("q0") or 0),
                    source_site_code=container_site_code(
                        self._mapped_smiles, container
                    ),
                    metadata={"source_payload": dict(item)},
                )
            )
        raw = {"mode": "BE_DELTA", **dict(payload)}
        return self._event_from_moves(
            family="BE_DELTA",
            normalized=tuple(normalized),
            raw_moves=(raw,),
            generator="CRN-JEPA.sparse_be_single_edit_v1",
        )

    def _event_from_moves(
        self,
        *,
        family: str,
        normalized: tuple[ElectronMove, ...],
        raw_moves: tuple[dict, ...],
        generator: str,
    ) -> ElectronEvent:
        event_id = stable_hash(
            {
                "backend": self._backend.backend_id,
                "occurrence_id": self._occurrence.occurrence_id,
                "family": family,
                "raw_moves": raw_moves,
            },
            prefix="event",
        )
        return ElectronEvent(
            event_id=event_id,
            source_state_id=self._state.state_id,
            target_state_id=None,
            consumed_instance_ids=(),
            produced_instance_ids=(),
            moves=normalized,
            evidence=EvidenceKind.EXECUTOR_COUNTERFACTUAL,
            source_dataset=self._occurrence.source_dataset,
            source_record_id=self._occurrence.source_record_id,
            event_family=family,
            domain=self._state.context.domain,
            direction=EventDirection.RETROSYNTHETIC_INVERSE,
            metadata={
                "raw_moves": list(raw_moves),
                "source_occurrence_id": self._occurrence.occurrence_id,
                "candidate_generator": generator,
            },
        )

    def _iter_flow_candidates(self):
        inventory = self._backend._inventory_cls.from_state(self._mapped_smiles)
        for source in inventory.sources:
            for sink in inventory.compatible_sinks(source):
                yield self._flow_candidate(
                    {
                        "source": source.to_dict(),
                        "sink": sink.to_dict(),
                        "electrons": 2,
                    }
                )

    def _iter_be_candidates(self):
        mol = parse_smiles(self._mapped_smiles)
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except Exception:
            pass
        atoms = sorted(
            mol.GetAtoms(),
            key=lambda atom: int(atom.GetAtomMapNum()),
        )

        for left_index, left in enumerate(atoms):
            left_map = int(left.GetAtomMapNum())
            for right in atoms[left_index + 1 :]:
                right_map = int(right.GetAtomMapNum())
                bond = mol.GetBondBetweenAtoms(left.GetIdx(), right.GetIdx())
                order = int(round(bond.GetBondTypeAsDouble())) if bond else 0
                if order > 0:
                    yield self._be_candidate(
                        {
                            "bond_deltas": [
                                {
                                    "atoms": [left_map, right_map],
                                    "delta": -1,
                                }
                            ],
                            "charge_actions": [],
                        }
                    )
                if order < 3:
                    yield self._be_candidate(
                        {
                            "bond_deltas": [
                                {
                                    "atoms": [left_map, right_map],
                                    "delta": +1,
                                }
                            ],
                            "charge_actions": [],
                        }
                    )

        for atom in atoms:
            atom_map = int(atom.GetAtomMapNum())
            q0 = int(atom.GetFormalCharge())
            for delta in (-1, +1):
                q1 = q0 + delta
                if -4 <= q1 <= 4:
                    yield self._be_candidate(
                        {
                            "bond_deltas": [],
                            "charge_actions": [
                                {
                                    "atom_map": atom_map,
                                    "q0": q0,
                                    "q1": q1,
                                }
                            ],
                        }
                    )

    def _combine_flow_events(
        self,
        events: Sequence[ElectronEvent],
    ) -> ElectronEvent:
        raw_moves = tuple(
            dict(event.metadata["raw_moves"][0])
            for event in events
        )
        normalized = tuple(
            move for event in events for move in event.moves
        )
        return self._event_from_moves(
            family="FLOW",
            normalized=normalized,
            raw_moves=raw_moves,
            generator="CRN-JEPA.state_derived_multimove_v1",
        )

    def grounded_flow_event(
        self,
        raw_moves: Sequence[Mapping],
    ) -> ElectronEvent:
        """Wrap one decoded coupled FLOW event for the exact executor."""
        if not raw_moves:
            raise ValueError("grounded FLOW event requires at least one move")
        primitives = tuple(
            self._flow_candidate(GroundedMove.from_raw(item).to_raw())
            for item in raw_moves
        )
        if len(primitives) == 1:
            return primitives[0]
        return self._combine_flow_events(primitives)

    def _representative_flow_events(
        self,
        *,
        max_sources: int = 12,
    ) -> tuple[ElectronEvent, ...]:
        representatives: list[ElectronEvent] = []
        seen_sources: set[str] = set()
        for event in self._iter_flow_candidates():
            raw_source = event.metadata["raw_moves"][0]["source"]
            key = canonical_json(raw_source)
            if key in seen_sources:
                continue
            seen_sources.add(key)
            representatives.append(event)
            if len(representatives) >= max_sources:
                break
        return tuple(representatives)

    def _iter_combined_flow_candidates(
        self,
        representatives: Sequence[ElectronEvent],
        move_count: int,
    ):
        for group in combinations(representatives, move_count):
            yield self._combine_flow_events(group)

    def propose_primitive_events(
        self,
        *,
        limit: int,
    ) -> Sequence[ElectronEvent]:
        """Return GT-blind single-move FLOW/BE primitives.

        This is intentionally a broad inventory. Learned ranking/composition is
        performed outside the executor backend.
        """
        if limit < 1:
            return ()
        return balanced_proposal_order(
            {
                "flow1": self._iter_flow_candidates(),
                "be1": self._iter_be_candidates(),
            },
            limit=limit,
        )

    def compose_primitive_events(
        self,
        events: Sequence[ElectronEvent],
    ) -> ElectronEvent:
        if not events:
            raise ValueError("primitive event set must be non-empty")
        if len(events) == 1:
            return events[0]
        if any(event.event_family != "FLOW" for event in events):
            raise ValueError(
                "MechET v1 multi-move composition supports FLOW primitives only"
            )
        return self._combine_flow_events(events)

    def propose_events(
        self,
        *,
        limit: int,
    ) -> Sequence[ElectronEvent]:
        """Generate state-derived complete events without gold/reference input."""
        if limit < 1:
            return ()

        representatives = self._representative_flow_events()
        streams = {
            "flow1": self._iter_flow_candidates(),
            "be1": self._iter_be_candidates(),
            **{
                f"flow{count}": self._iter_combined_flow_candidates(
                    representatives, count
                )
                for count in (2, 3, 4, 5)
            },
        }
        return balanced_proposal_order(streams, limit=limit)

    def apply(self, event: ElectronEvent) -> ExecutedStep:
        raw_moves = list(event.metadata.get("raw_moves") or ())
        if not raw_moves:
            raw_moves = [
                dict(move.metadata.get("source_payload") or {})
                for move in event.moves
            ]
        if not raw_moves or any(not item for item in raw_moves):
            return ExecutedStep(
                accepted=False,
                source=self._occurrence,
                proposed_event=event,
                resolved_event=None,
                target_state=None,
                target_occurrence=None,
                code="MISSING_EXECUTOR_MOVES",
            )

        result = self._backend._verify(self._mapped_smiles, raw_moves)
        if not result.get("ok"):
            return ExecutedStep(
                accepted=False,
                source=self._occurrence,
                proposed_event=event,
                resolved_event=None,
                target_state=None,
                target_occurrence=None,
                code=str(result.get("code") or "EXECUTOR_REJECTED"),
                message=str(result.get("message") or "") or None,
            )

        mapped_target = str(result["state_smiles"])
        try:
            new_species, target_state = mapped_state_to_records(
                mapped_target,
                context=self._state.context,
            )
        except (ValueError, Chem.rdchem.MolSanitizeException) as exc:
            return ExecutedStep(
                accepted=False,
                source=self._occurrence,
                proposed_event=event,
                resolved_event=None,
                target_state=None,
                target_occurrence=None,
                code="INVALID_EXECUTOR_TARGET",
                message=str(exc),
            )
        for item in new_species:
            self._dynamic_species[item.species_id] = item
        consumed, produced = diff_state_instances(self._state, target_state)

        target_occurrence_id = stable_hash(
            {
                "backend": self._backend.backend_id,
                "parent_occurrence": self._occurrence.occurrence_id,
                "event_id": event.event_id,
                "mapped_smiles": mapped_target,
            },
            prefix="occ",
        )
        target_occurrence = ExecutionOccurrence(
            occurrence_id=target_occurrence_id,
            canonical_state_id=target_state.state_id,
            backend=self._backend.backend_id,
            source_dataset=self._occurrence.source_dataset,
            source_record_id=self._occurrence.source_record_id,
            private_payload={"mapped_smiles": mapped_target},
            metadata={
                "parent_occurrence_id": self._occurrence.occurrence_id,
                "generated_by_event_id": event.event_id,
            },
        )
        resolved = replace(
            event,
            target_state_id=target_state.state_id,
            consumed_instance_ids=consumed,
            produced_instance_ids=produced,
            metadata={
                **dict(event.metadata),
                "target_occurrence_id": target_occurrence_id,
                "executor_code": str(result.get("code") or "PASS"),
            },
        )
        return ExecutedStep(
            accepted=True,
            source=self._occurrence,
            proposed_event=event,
            resolved_event=resolved,
            target_state=target_state,
            target_occurrence=target_occurrence,
            code=str(result.get("code") or "PASS"),
        )
