"""Select both first-direction actions from pinned local FlowER pair rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class LocalFirstActionCase:
    case_id: str
    reaction_id: str
    direction: str
    model_view: dict
    gold_moves: tuple[dict, ...]
    target_state: str


def select_local_first_actions(
    pairs: Iterable[Mapping],
) -> tuple[LocalFirstActionCase, ...]:
    """Require complete local paths, then take the first step per direction."""
    grouped: dict[str, dict[int, Mapping]] = {}
    seen_pair_ids = set()
    for row in pairs:
        reaction_id = row.get("source_trajectory_id")
        index = row.get("forward_step_index")
        pair_id = row.get("pair_id")
        if (not isinstance(reaction_id, str) or not reaction_id.isdecimal()
                or reaction_id != str(int(reaction_id))
                or type(index) is not int or index < 0
                or row.get("source_family") != "flower_figshare_mechet_derived"
                or row.get("source_split") != "valid"
                or row.get("executor_replayed_both_directions") is not True
                or pair_id != f"flower_new_dataset:valid:{reaction_id}:step{index}"):
            raise ValueError("invalid local FlowER validation pair identity")
        if pair_id in seen_pair_ids or index in grouped.setdefault(reaction_id, {}):
            raise ValueError("duplicate local FlowER reaction step")
        seen_pair_ids.add(pair_id)
        for direction in ("forward", "inverse"):
            view = row.get(direction)
            if (not isinstance(view, Mapping)
                    or not isinstance(view.get("state_before"), str)
                    or not view["state_before"]
                    or not isinstance(view.get("state_after"), str)
                    or not view["state_after"]
                    or not isinstance(view.get("moves"), list)
                    or not 1 <= len(view["moves"]) <= 6
                    or any(not isinstance(move, dict) for move in view["moves"])):
                raise ValueError("invalid local FlowER directional step")
        if (row["forward"]["state_before"] != row["inverse"]["state_after"]
                or row["forward"]["state_after"] != row["inverse"]["state_before"]):
            raise ValueError("local FlowER forward/inverse state mismatch")
        grouped[reaction_id][index] = row
    if not grouped:
        raise ValueError("empty local FlowER pair population")

    cases = []
    for reaction_id in sorted(grouped, key=int):
        steps = grouped[reaction_id]
        if sorted(steps) != list(range(len(steps))):
            raise ValueError("local FlowER reaction steps are not contiguous")
        for index, name, direction in (
            (0, "forward", "chemical_forward"),
            (len(steps) - 1, "inverse", "retrosynthetic_inverse"),
        ):
            row = steps[index]
            action = row[name]
            cases.append(LocalFirstActionCase(
                case_id=f"{row['pair_id']}:{direction}",
                reaction_id=reaction_id,
                direction=direction,
                model_view={
                    "current_mapped_smiles": action["state_before"],
                    "direction": direction,
                    "event_depth": 0,
                    "remaining_budget": 1,
                },
                gold_moves=tuple(dict(move) for move in action["moves"]),
                target_state=action["state_after"],
            ))
    return tuple(cases)
