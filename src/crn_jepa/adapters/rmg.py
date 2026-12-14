"""RMG recipe adapter.

RMG is ingested as an auxiliary elementary-recipe source. Family recipes encode
bond, radical, and charge actions, but a recipe without a concrete mapped
reaction is not promoted to a CRN ElectronEvent. scripts/data/collect_rmg.py
extracts only abstract family recipes for later ontology work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class RMGRecipeRecord:
    family: str
    own_reverse: bool
    actions: tuple[tuple[str, tuple[str, ...]], ...]
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "own_reverse": self.own_reverse,
            "actions": [
                {"action": name, "arguments": list(args)}
                for name, args in self.actions
            ],
            "source_path": self.source_path,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RMGRecipeRecord":
        return cls(
            family=str(data["family"]),
            own_reverse=bool(data.get("own_reverse", False)),
            actions=tuple(
                (
                    str(item["action"]),
                    tuple(str(value) for value in item.get("arguments") or ()),
                )
                for item in data.get("actions") or ()
            ),
            source_path=(
                str(data["source_path"])
                if data.get("source_path")
                else None
            ),
        )


SUPPORTED_ACTIONS = {
    "CHANGE_BOND",
    "FORM_BOND",
    "BREAK_BOND",
    "GAIN_RADICAL",
    "LOSE_RADICAL",
    "GAIN_PAIR",
    "LOSE_PAIR",
    "GAIN_CHARGE",
    "LOSE_CHARGE",
}


def normalize_recipe_action(action: Sequence[Any]) -> tuple[str, tuple[str, ...]]:
    if not action:
        raise ValueError("empty RMG recipe action")
    name = str(action[0]).upper()
    if name not in SUPPORTED_ACTIONS:
        raise ValueError(f"unsupported RMG recipe action: {name}")
    return name, tuple(str(value) for value in action[1:])
