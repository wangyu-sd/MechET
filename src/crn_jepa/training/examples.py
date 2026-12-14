"""Construct model-independent Phase-0 training examples."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from typing import Mapping, Sequence

from ..data.records import BranchLabel, CounterfactualBranch, TrajectoryRecord
from ..serialization import event_from_dict


_PRODUCTIVE_LABELS = {
    BranchLabel.REFERENCE_PRODUCTIVE.value,
    BranchLabel.ALTERNATE_PRODUCTIVE_VERIFIED.value,
}


def select_accepted_hard_branches(
    rows: Sequence[Mapping],
) -> tuple[list[Mapping], dict[str, int]]:
    """Select productive and bounded branches matched to the reference action."""
    references = {}
    for row in rows:
        if (row.get("metadata") or {}).get("is_reference"):
            key = row["matched_window_id"]
            if key in references:
                raise ValueError(f"multiple reference branches for {key}")
            references[key] = row

    selected = []
    excluded: Counter[str] = Counter()
    for row in rows:
        label = row["label"]
        if label not in _PRODUCTIVE_LABELS | {BranchLabel.BOUNDED_UNPRODUCTIVE.value}:
            excluded["nonheadline_label"] += 1
            continue
        reference = references.get(row["matched_window_id"])
        if reference is None or reference["label"] != BranchLabel.REFERENCE_PRODUCTIVE.value:
            excluded["missing_productive_reference"] += 1
            continue
        event = event_from_dict((row.get("metadata") or {})["first_event"])
        reference_event = event_from_dict(reference["metadata"]["first_event"])
        if (
            event.event_family != reference_event.event_family
            or len(event.moves) != len(reference_event.moves)
        ):
            excluded["family_or_move_count"] += 1
            continue
        selected.append(row)
    return selected, dict(excluded)


def conditioned_event_ids(
    event_ids: Sequence[str],
    horizon: int,
    conditioning: str,
) -> tuple[str, ...]:
    """Select exactly the information available to a future predictor."""
    if horizon < 1 or horizon > len(event_ids):
        raise ValueError("horizon outside event sequence")
    if conditioning == "first_action":
        return (event_ids[0],)
    if conditioning == "sequence_jepa":
        return tuple(event_ids[:horizon])
    raise ValueError(f"unknown predictor conditioning: {conditioning}")


@dataclass(frozen=True)
class FutureExample:
    example_id: str
    reaction_id: str
    segment_index: int
    start_state_id: str
    event_ids: tuple[str, ...]
    target_state_id: str
    horizon: int
    start_occurrence_id: str | None = None


@dataclass(frozen=True)
class MultiHorizonWindow:
    """Matched root used by C0/C1/C2 continuation experiments."""

    example_id: str
    reaction_id: str
    segment_index: int
    start_index: int
    start_state_id: str
    start_occurrence_id: str | None
    event_ids: tuple[str, ...]
    state_ids: tuple[str, ...]

    def target_state_id(self, horizon: int) -> str:
        if horizon < 1 or horizon >= len(self.state_ids):
            raise ValueError("horizon outside window")
        return self.state_ids[horizon]

    def event_prefix(self, horizon: int) -> tuple[str, ...]:
        if horizon < 1 or horizon > len(self.event_ids):
            raise ValueError("horizon outside window")
        return self.event_ids[:horizon]


@dataclass(frozen=True)
class BranchTrainingExample:
    branch_id: str
    root_state_id: str
    first_event_id: str
    future_event_ids: tuple[str, ...]
    future_state_ids: tuple[str, ...]
    horizon: int
    target: bool | None
    branch_label: BranchLabel
    goal_state_id: str | None
    root_occurrence_id: str | None = None


def build_future_examples(
    trajectory: TrajectoryRecord,
    *,
    horizons: tuple[int, ...] = (1, 2, 4),
) -> tuple[FutureExample, ...]:
    output: list[FutureExample] = []
    valid_horizons = tuple(sorted({int(h) for h in horizons if int(h) >= 1}))
    for segment_index, segment in enumerate(trajectory.segments):
        for start in range(len(segment.event_ids)):
            for horizon in valid_horizons:
                stop = start + horizon
                if stop > len(segment.event_ids):
                    continue
                occurrence_id = (
                    segment.occurrence_ids[start]
                    if segment.occurrence_ids
                    else None
                )
                output.append(
                    FutureExample(
                        example_id=(
                            f"{trajectory.reaction_id}:future:"
                            f"{segment_index}:{start}:{horizon}"
                        ),
                        reaction_id=trajectory.reaction_id,
                        segment_index=segment_index,
                        start_state_id=segment.state_ids[start],
                        event_ids=segment.event_ids[start:stop],
                        target_state_id=segment.state_ids[stop],
                        horizon=horizon,
                        start_occurrence_id=occurrence_id,
                    )
                )
    return tuple(output)


def build_multi_horizon_windows(
    trajectory: TrajectoryRecord,
    *,
    max_horizon: int = 4,
) -> tuple[MultiHorizonWindow, ...]:
    """Freeze roots with a complete chemical suffix up to max_horizon."""
    if max_horizon < 1:
        raise ValueError("max_horizon must be >= 1")
    output: list[MultiHorizonWindow] = []
    for segment_index, segment in enumerate(trajectory.segments):
        for start in range(0, len(segment.event_ids) - max_horizon + 1):
            stop = start + max_horizon
            occurrence_id = (
                segment.occurrence_ids[start]
                if segment.occurrence_ids
                else None
            )
            output.append(
                MultiHorizonWindow(
                    example_id=(
                        f"{trajectory.reaction_id}:window:"
                        f"{segment_index}:{start}:{max_horizon}"
                    ),
                    reaction_id=trajectory.reaction_id,
                    segment_index=segment_index,
                    start_index=start,
                    start_state_id=segment.state_ids[start],
                    start_occurrence_id=occurrence_id,
                    event_ids=segment.event_ids[start:stop],
                    state_ids=segment.state_ids[start : stop + 1],
                )
            )
    return tuple(output)


def branch_to_training_example(
    branch: CounterfactualBranch,
) -> BranchTrainingExample:
    if branch.label in {
        BranchLabel.REFERENCE_PRODUCTIVE,
        BranchLabel.ALTERNATE_PRODUCTIVE_VERIFIED,
    }:
        target: bool | None = True
    elif branch.label == BranchLabel.BOUNDED_UNPRODUCTIVE:
        target = False
    else:
        target = None
    return BranchTrainingExample(
        branch_id=branch.branch_id,
        root_state_id=branch.root_state_id,
        first_event_id=branch.first_event_id,
        future_event_ids=branch.future_event_ids,
        future_state_ids=branch.future_state_ids,
        horizon=branch.horizon,
        target=target,
        branch_label=branch.label,
        goal_state_id=branch.goal_state_id,
        root_occurrence_id=branch.root_occurrence_id,
    )
