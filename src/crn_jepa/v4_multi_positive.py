"""Exact-input admissible target keys for V4 grounded future retrieval."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch


def admissible_positive_keys(
    rows: Sequence[Mapping], action_tokens: torch.Tensor,
) -> tuple[frozenset[str], ...]:
    """Collect observed targets for each frozen identical-input class.

    The root groups retrieval catalogs; it is not a predictor feature.
    Tokens are produced by the frozen V4B2 encoder on each fixed root graph.
    """
    if (
        not rows or action_tokens.ndim != 2
        or action_tokens.shape[0] != len(rows)
        or not action_tokens.is_floating_point()
    ):
        raise ValueError("invalid row/action-token batch")
    if not torch.isfinite(action_tokens).all():
        raise ValueError("action tokens must be finite")
    if any(not row["target_key"] for row in rows):
        raise ValueError("target keys must be nonempty")

    tokens = action_tokens.detach().cpu()
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, row in enumerate(rows):
        for right in range(left + 1, len(rows)):
            other = rows[right]
            if row["root_key"] != other["root_key"]:
                continue
            if not torch.equal(tokens[left], tokens[right]):
                continue
            if row["successor_state_id"] != other["successor_state_id"]:
                raise ValueError("exact action collision with distinct successor")
            if row["horizon"] == other["horizon"]:
                parent[find(right)] = find(left)

    keys: dict[int, set[str]] = {}
    for index, row in enumerate(rows):
        keys.setdefault(find(index), set()).add(row["target_key"])
    return tuple(frozenset(keys[find(index)]) for index in range(len(rows)))
