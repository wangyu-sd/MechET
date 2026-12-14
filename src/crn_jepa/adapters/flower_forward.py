"""Same-source FlowER forward/inverse local-pair utilities for PR12.

FlowER itself is direction-neutral here. This module consumes a native forward
trajectory and constructs paired local supervision from the same reaction and
step, so source identity cannot proxy direction.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..grounded_actions import GroundedMove, canonicalize_lp_atom_move
from ..schema import EventDirection
from ..training.multisource_grounded import SourceNeutralGroundedExample


def invert_flow_move(value: Mapping[str, Any]) -> dict[str, Any]:
    raw = dict(value)
    if raw.get("mode") == "BE_DELTA":
        raise ValueError("paired local v1 supports exact two-electron FLOW only")
    source = dict(raw.get("source") or {})
    sink = dict(raw.get("sink") or {})
    sk = str(source.get("kind") or "").upper()
    tk = str(sink.get("kind") or "").upper()
    electrons = int(raw.get("electrons") or raw.get("electron_count") or 2)

    if sk == "LP" and tk == "BOND":
        inv_source = {"kind": "BOND", "atoms": list(sink.get("atoms") or ())}
        inv_sink = {"kind": "ATOM", "atoms": list(source.get("atoms") or ())}
    elif sk == "BOND" and tk in {"ATOM", "LP"}:
        inv_source = {"kind": "LP", "atoms": list(sink.get("atoms") or ())}
        inv_sink = {"kind": "BOND", "atoms": list(source.get("atoms") or ())}
    elif sk == "BOND" and tk == "BOND":
        inv_source = {"kind": "BOND", "atoms": list(sink.get("atoms") or ())}
        inv_sink = {"kind": "BOND", "atoms": list(source.get("atoms") or ())}
    elif sk == "RADICAL_PAIR" and tk == "BOND":
        inv_source = {"kind": "BOND", "atoms": list(sink.get("atoms") or ())}
        inv_sink = {"kind": "RADICAL_PAIR", "atoms": list(source.get("atoms") or ())}
    elif sk == "BOND" and tk == "RADICAL_PAIR":
        inv_source = {"kind": "RADICAL_PAIR", "atoms": list(sink.get("atoms") or ())}
        inv_sink = {"kind": "BOND", "atoms": list(source.get("atoms") or ())}
    else:
        raise ValueError(f"unsupported exact FlowER inversion: {sk}->{tk}")

    return {"source": inv_source, "sink": inv_sink, "electrons": electrons}


def invert_flow_moves(values: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    return tuple(invert_flow_move(item) for item in reversed(tuple(values)))


def _canonical_moves(values: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    return tuple(
        canonicalize_lp_atom_move(GroundedMove.from_raw(item)).to_raw()
        for item in values
    )


def verify_paired_local_step(
    source_smiles: str,
    target_smiles: str,
    raw_moves: Sequence[Mapping[str, Any]],
) -> None:
    """Require exact executor replay in both directions for one native step."""
    try:
        from mechet.forward_expert import verify_electron_step
        from mechet.proof_program import sides_equal
    except ImportError as exc:
        raise ImportError(
            "paired FlowER verification requires the pinned MechET executor"
        ) from exc

    forward = verify_electron_step(source_smiles, raw_moves)
    if (
        not forward.get("ok")
        or not sides_equal(
            str(forward.get("state_smiles") or ""), target_smiles,
            ignore_maps=False,
        )
    ):
        raise ValueError("native FlowER forward executor replay mismatch")

    inverse_raw = invert_flow_moves(raw_moves)
    inverse = verify_electron_step(target_smiles, inverse_raw)
    if (
        not inverse.get("ok")
        or not sides_equal(
            str(inverse.get("state_smiles") or ""), source_smiles,
            ignore_maps=False,
        )
    ):
        raise ValueError("derived FlowER inverse executor replay mismatch")


def paired_local_examples(
    record: Mapping[str, Any],
    *,
    remaining_budget: int = 1,
) -> tuple[SourceNeutralGroundedExample, ...]:
    """Create forward and inverse examples for every exact-invertible step.

    Each pair has the same reaction/step provenance and source family. Only the
    explicit direction token differs. Local v1 fixes event_depth=0 and a unit
    remaining budget to prevent trajectory position from becoming a direction
    shortcut.
    """
    reaction_id = str(record.get("id") or "")
    steps = [dict(item) for item in record.get("steps") or ()]
    if not reaction_id or not steps:
        raise ValueError("native FlowER row requires id and mechanism steps")
    if remaining_budget < 1:
        raise ValueError("remaining_budget must be positive")

    output = []
    for ordinal, step in enumerate(steps):
        index = int(step.get("step_index", ordinal) or 0)
        source = str(
            step.get("state_smiles")
            or step.get("state_before")
            or (record.get("reactants") if ordinal == 0 else "")
            or ""
        )
        target = str(
            step.get("target_product")
            or step.get("state_after")
            or (record.get("products") if ordinal == len(steps) - 1 else "")
            or ""
        )
        raw = tuple(dict(item) for item in step.get("moves") or ())
        if not source or not target or not raw:
            raise ValueError(f"{reaction_id} step {index}: incomplete forward step")
        inverse_raw = invert_flow_moves(raw)
        verify_paired_local_step(source, target, raw)
        forward_moves = _canonical_moves(raw)
        inverse_moves = _canonical_moves(inverse_raw)
        stem = f"{reaction_id}:step{index}"
        common = dict(
            source_family="flower_native_paired",
            event_depth=0,
            remaining_budget=remaining_budget,
        )
        output.extend(
            (
                SourceNeutralGroundedExample(
                    example_id=f"{stem}:forward",
                    direction=EventDirection.CHEMICAL_FORWARD.value,
                    current_mapped_smiles=source,
                    raw_moves=forward_moves,
                    **common,
                ),
                SourceNeutralGroundedExample(
                    example_id=f"{stem}:inverse",
                    direction=EventDirection.RETROSYNTHETIC_INVERSE.value,
                    current_mapped_smiles=target,
                    raw_moves=inverse_moves,
                    **common,
                ),
            )
        )
    return tuple(output)
