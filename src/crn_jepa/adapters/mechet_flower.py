"""Bridge the frozen *MechET-derived inverse* FlowER trace into CRN-JEPA.

FlowER itself is not defined here as retrosynthetic-only. The input consumed by
this adapter is a derived artifact produced in MechET by reversing an upstream
FlowER forward electron-flow trajectory for a retrosynthetic task. Therefore
only this adapter's frozen events are tagged RETROSYNTHETIC_INVERSE.

A separate native-forward/paired-bidirectional FlowER adapter is required for
new PR12 bidirectional experiments; do not reinterpret this frozen lineage by
changing its direction labels.

Only FLOW / BE_DELTA chemical steps become CRN ElectronEvents.
IMPORT_* and FINISH are control/state-assembly concepts, not chemical edges.

Canonical ReactionState records are map-invariant. Backend-private mapped SMILES
are stored separately as ExecutionOccurrence records for exact executor replay.
"""

from __future__ import annotations

from typing import Any, Mapping

from ..chemistry.rdkit_backend import (
    atom_maps,
    canonical_unmapped_smiles,
    diff_state_instances,
    mapped_state_to_records,
    project_mapped_state,
)
from ..chemistry.site_codes import container_site_code
from ..data.base import SourceBundle
from ..data.records import MechanismSegment, TrajectoryRecord
from ..execution import ExecutionOccurrence
from ..ids import canonical_json, stable_hash
from ..schema import (
    Context,
    Domain,
    ElectronEvent,
    ElectronMove,
    EventDirection,
    EvidenceKind,
)


def _append_fragment(state: str, fragment: str) -> str:
    return f"{state}.{fragment}" if state else fragment


def _touched_maps(moves: list[Mapping[str, Any]]) -> set[int]:
    output: set[int] = set()
    for move in moves:
        if move.get("mode") == "BE_DELTA":
            for item in move.get("bond_deltas") or ():
                output.update(int(value) for value in item.get("atoms") or ())
            for item in move.get("charge_actions") or ():
                value = int(item.get("atom_map") or 0)
                if value > 0:
                    output.add(value)
            continue
        for side in ("source", "sink"):
            output.update(
                int(value)
                for value in (move.get(side) or {}).get("atoms") or ()
            )
    return output


def _container_text(value: Mapping[str, Any] | None) -> str | None:
    if not value:
        return None
    return canonical_json(dict(value))


def _normalize_moves(
    raw_moves: list[Mapping[str, Any]],
    *,
    mapped_state: str,
) -> tuple[ElectronMove, ...]:
    normalized: list[ElectronMove] = []
    for raw in raw_moves:
        if raw.get("mode") == "BE_DELTA":
            for item in raw.get("bond_deltas") or ():
                delta = int(item.get("delta") or item.get("bond_delta") or 0)
                container = {
                    "kind": "BOND",
                    "atoms": item.get("atoms") or (),
                }
                normalized.append(
                    ElectronMove(
                        move_type="bond_electron_delta",
                        source=canonical_json(container),
                        sink=None,
                        electron_delta=delta,
                        source_site_code=container_site_code(
                            mapped_state,
                            container,
                        ),
                        metadata={"source_payload": dict(item)},
                    )
                )
            for item in raw.get("charge_actions") or ():
                delta = int(item.get("delta") or item.get("charge_delta") or 0)
                container = {
                    "kind": "ATOM",
                    "atoms": [item.get("atom_map")],
                }
                normalized.append(
                    ElectronMove(
                        move_type="formal_charge_delta",
                        source=canonical_json(container),
                        sink=None,
                        charge_delta=delta,
                        source_site_code=container_site_code(
                            mapped_state,
                            container,
                        ),
                        metadata={"source_payload": dict(item)},
                    )
                )
            continue

        source = raw.get("source") or None
        sink = raw.get("sink") or None
        normalized.append(
            ElectronMove(
                move_type="electron_flow",
                source=_container_text(source),
                sink=_container_text(sink),
                electron_delta=int(
                    raw.get("electron_delta")
                    or raw.get("electrons")
                    or raw.get("electron_count")
                    or 0
                ),
                source_site_code=container_site_code(mapped_state, source),
                sink_site_code=container_site_code(mapped_state, sink),
                metadata={"source_payload": dict(raw)},
            )
        )
    if not normalized:
        raise ValueError("chemical step contains no normalized electronic moves")
    return tuple(normalized)


class MechETFlowERAdapter:
    source_id = "mechet_flower_strict"
    source_version = "mechet_graph_policy_lineage_anchor_v2"
    backend_id = "mechet_electron_v1"

    def normalize(
        self,
        record: Mapping[str, Any],
        *,
        split: str,
    ) -> SourceBundle:
        reaction_id = str(record.get("id") or "")
        if not reaction_id:
            raise ValueError("MechET row lacks id")
        plan = dict((record.get("metadata") or {}).get("trace_plan") or {})
        target = str(plan.get("target_smiles") or "")
        steps = list(plan.get("steps") or ())
        if not target:
            raise ValueError(f"{reaction_id}: missing target_smiles")
        if not steps:
            raise ValueError(f"{reaction_id}: missing trace steps")

        step_touched = [
            _touched_maps(list(step.get("moves") or ()))
            for step in steps
        ]
        raw_imports: list[str] = [
            str(item) for item in plan.get("initial_imports") or ()
        ]
        for step in steps:
            raw_imports.extend(str(item) for item in step.get("imports") or ())

        scheduled: list[tuple[int, int, str, tuple[int, ...]]] = []
        seen_import_maps: set[int] = set()
        environment_fragments: list[str] = []
        for order, fragment in enumerate(raw_imports):
            maps = atom_maps(fragment)
            overlap = seen_import_maps & set(maps)
            if overlap:
                raise ValueError(
                    f"{reaction_id}: duplicate import maps {sorted(overlap)}"
                )
            seen_import_maps.update(maps)
            first_use = next(
                (
                    index
                    for index, touched in enumerate(step_touched)
                    if touched & set(maps)
                ),
                len(steps),
            )
            active = (
                tuple(sorted(set(maps) & step_touched[first_use]))
                if first_use < len(steps)
                else ()
            )
            scheduled.append((first_use, order, fragment, active))
            if first_use == len(steps):
                environment_fragments.append(canonical_unmapped_smiles(fragment))

        context = Context(
            domain=Domain.SOLUTION_ORGANIC,
            metadata={
                "source": self.source_id,
                "mechanism_provenance": EvidenceKind.TEMPLATE_IMPUTED.value,
            },
        )

        species_by_id = {}
        states_by_id = {}
        occurrences_by_id = {}
        events: list[ElectronEvent] = []
        segments: list[MechanismSegment] = []
        segment_states: list[str] = []
        segment_events: list[str] = []
        segment_occurrences: list[str] = []
        current_occurrence: ExecutionOccurrence | None = None
        introduced_maps = set(atom_maps(target))

        def add_state(smiles: str):
            species, state = mapped_state_to_records(smiles, context=context)
            for item in species:
                species_by_id[item.species_id] = item
            previous = states_by_id.get(state.state_id)
            if previous is not None and previous != state:
                raise ValueError(
                    f"{reaction_id}: conflicting canonical state {state.state_id}"
                )
            states_by_id[state.state_id] = state
            return state

        def add_occurrence(
            *,
            state,
            mapped_smiles: str,
            step_index: int,
            position: str,
        ) -> ExecutionOccurrence:
            occurrence_id = stable_hash(
                {
                    "backend": self.backend_id,
                    "reaction_id": reaction_id,
                    "step_index": step_index,
                    "position": position,
                    "canonical_state_id": state.state_id,
                    "mapped_smiles": mapped_smiles,
                },
                prefix="occ",
            )
            occurrence = ExecutionOccurrence(
                occurrence_id=occurrence_id,
                canonical_state_id=state.state_id,
                backend=self.backend_id,
                source_dataset=self.source_id,
                source_record_id=reaction_id,
                private_payload={"mapped_smiles": mapped_smiles},
                metadata={
                    "split": split,
                    "step_index": step_index,
                    "position": position,
                },
            )
            occurrences_by_id[occurrence_id] = occurrence
            return occurrence

        def close_segment() -> None:
            nonlocal segment_states, segment_events, segment_occurrences
            if segment_events:
                segments.append(
                    MechanismSegment(
                        state_ids=tuple(segment_states),
                        event_ids=tuple(segment_events),
                        occurrence_ids=tuple(segment_occurrences),
                    )
                )
            segment_states = []
            segment_events = []
            segment_occurrences = []

        # The original product is a planning anchor available at inference.
        # Keep it as a separate occurrence even when first-use imports make the
        # first executable source state larger than the product itself.
        anchor_state = add_state(target)
        anchor_occurrence = add_occurrence(
            state=anchor_state,
            mapped_smiles=target,
            step_index=-1,
            position="planning_anchor",
        )
        current = target
        current_occurrence = anchor_occurrence

        for step_index, step in enumerate(steps):
            imported_now = False
            for _, _, fragment, active in sorted(
                (
                    item
                    for item in scheduled
                    if item[0] == step_index and item[3]
                ),
                key=lambda item: item[1],
            ):
                current = _append_fragment(current, fragment)
                introduced_maps.update(atom_maps(fragment))
                imported_now = True

            source_state = add_state(current)
            if current_occurrence is None or imported_now:
                current_occurrence = add_occurrence(
                    state=source_state,
                    mapped_smiles=current,
                    step_index=step_index,
                    position="source",
                )

            if not segment_states:
                segment_states = [source_state.state_id]
                segment_occurrences = [current_occurrence.occurrence_id]
            elif segment_states[-1] != source_state.state_id:
                close_segment()
                segment_states = [source_state.state_id]
                segment_occurrences = [current_occurrence.occurrence_id]
            elif segment_occurrences[-1] != current_occurrence.occurrence_id:
                # Same canonical chemistry but a new private executor occurrence.
                # Treat it as a boundary to avoid silently changing handles.
                close_segment()
                segment_states = [source_state.state_id]
                segment_occurrences = [current_occurrence.occurrence_id]

            raw_moves = list(step.get("moves") or ())
            missing = _touched_maps(raw_moves) - introduced_maps
            if missing:
                raise ValueError(
                    f"{reaction_id} step {step_index}: missing imported maps "
                    f"{sorted(missing)}"
                )

            state_after = str(step.get("state_after") or "")
            if not state_after:
                raise ValueError(f"{reaction_id} step {step_index}: no state_after")
            next_smiles = project_mapped_state(state_after, introduced_maps)
            target_state = add_state(next_smiles)
            target_occurrence = add_occurrence(
                state=target_state,
                mapped_smiles=next_smiles,
                step_index=step_index,
                position="target",
            )

            consumed, produced = diff_state_instances(source_state, target_state)
            moves = _normalize_moves(raw_moves, mapped_state=current)
            family = (
                "BE_DELTA"
                if len(raw_moves) == 1 and raw_moves[0].get("mode") == "BE_DELTA"
                else "FLOW"
            )
            event_id = stable_hash(
                {
                    "source_record_id": reaction_id,
                    "step_index": step_index,
                    "source_occurrence_id": current_occurrence.occurrence_id,
                    "target_occurrence_id": target_occurrence.occurrence_id,
                    "raw_moves": raw_moves,
                    "direction": EventDirection.RETROSYNTHETIC_INVERSE.value,
                },
                prefix="event",
            )
            event = ElectronEvent(
                event_id=event_id,
                source_state_id=source_state.state_id,
                target_state_id=target_state.state_id,
                consumed_instance_ids=consumed,
                produced_instance_ids=produced,
                moves=moves,
                evidence=EvidenceKind.TEMPLATE_IMPUTED,
                source_dataset=self.source_id,
                source_record_id=reaction_id,
                event_family=family,
                domain=Domain.SOLUTION_ORGANIC,
                direction=EventDirection.RETROSYNTHETIC_INVERSE,
                metadata={
                    "step_index": step_index,
                    "raw_moves": raw_moves,
                    "source_occurrence_id": current_occurrence.occurrence_id,
                    "target_occurrence_id": target_occurrence.occurrence_id,
                    "reactive_import_before_event": imported_now,
                    "source_lineage": "MechET graph-policy strict trace",
                },
            )
            events.append(event)
            segment_events.append(event_id)
            segment_states.append(target_state.state_id)
            segment_occurrences.append(target_occurrence.occurrence_id)
            current = next_smiles
            current_occurrence = target_occurrence

        close_segment()
        if not segments:
            raise ValueError(f"{reaction_id}: produced no chemical mechanism segment")

        trajectory = TrajectoryRecord(
            reaction_id=reaction_id,
            segments=tuple(segments),
            source_dataset=self.source_id,
            split=split,
            metadata={
                "direction": EventDirection.RETROSYNTHETIC_INVERSE.value,
                "environment_fragments": tuple(sorted(environment_fragments)),
                "segment_break_reason": "reactive_import_or_handle_boundary",
                "execution_backend": self.backend_id,
                "planning_anchor_state_id": anchor_state.state_id,
                "planning_anchor_occurrence_id": anchor_occurrence.occurrence_id,
            },
        )
        bundle = SourceBundle(
            source_id=self.source_id,
            source_version=self.source_version,
            record_id=reaction_id,
            species=tuple(species_by_id.values()),
            states=tuple(states_by_id.values()),
            events=tuple(events),
            trajectory=trajectory,
            occurrences=tuple(occurrences_by_id.values()),
        )
        warnings = self.audit_bundle(bundle)
        if warnings:
            bundle = SourceBundle(
                source_id=bundle.source_id,
                source_version=bundle.source_version,
                record_id=bundle.record_id,
                species=bundle.species,
                states=bundle.states,
                events=bundle.events,
                trajectory=bundle.trajectory,
                occurrences=bundle.occurrences,
                warnings=warnings,
            )
        return bundle

    def audit_bundle(self, bundle: SourceBundle) -> tuple[str, ...]:
        warnings: list[str] = []
        if bundle.trajectory is None:
            return ("missing trajectory",)
        if bundle.trajectory.event_count != len(bundle.events):
            warnings.append("event count differs from segmented trajectory")
        directions = {event.direction for event in bundle.events}
        if directions != {EventDirection.RETROSYNTHETIC_INVERSE}:
            warnings.append("unexpected mixed direction in MechET bridge")
        occurrence_ids = {item.occurrence_id for item in bundle.occurrences}
        metadata = dict(bundle.trajectory.metadata or {})
        anchor_occurrence_id = metadata.get("planning_anchor_occurrence_id")
        anchor_state_id = metadata.get("planning_anchor_state_id")
        if not anchor_occurrence_id or anchor_occurrence_id not in occurrence_ids:
            warnings.append("missing planning anchor occurrence")
        elif (
            bundle.occurrences
            and next(
                item
                for item in bundle.occurrences
                if item.occurrence_id == anchor_occurrence_id
            ).canonical_state_id
            != anchor_state_id
        ):
            warnings.append("planning anchor occurrence/state mismatch")
        for segment in bundle.trajectory.segments:
            if set(segment.occurrence_ids) - occurrence_ids:
                warnings.append("trajectory references missing execution occurrence")
                break
        return tuple(warnings)
