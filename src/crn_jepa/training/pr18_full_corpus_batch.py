"""Build one grounded action and masked h=1/2/4 JEPA training batch."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from ..grounded_actions import GroundedMove, MechETGroundedInventory
from ..models.grounded_graph import build_grounded_graph
from ..models.pr18_full_corpus_objectives import full_corpus_loss
from ..models.pr18_full_corpus_world import DirectionalCRNPretrainFull


def batch_loss(
    model: DirectionalCRNPretrainFull, rows: Sequence[dict], *,
    temperature: float,
    inventory_factory: Callable | None = None,
    target_chunk_size: int = 32,
) -> tuple[torch.Tensor, dict]:
    """The student sees only current states, first actions and directions."""
    if not rows or target_chunk_size < 1:
        raise ValueError("empty batch or target encoder chunk")
    if inventory_factory is None:
        inventory_factory = lambda smiles, _move: MechETGroundedInventory(smiles)
    graphs, moves, inventories, directions = [], [], [], []
    for row in rows:
        if row["action_eligible"] is not True:
            raise ValueError("masked action entered training batch")
        view = row["model_view"]
        grounded = tuple(GroundedMove.from_raw(raw)
                         for raw in row["gold_moves"])
        if not 1 <= len(grounded) <= 6:
            raise ValueError("training row lacks grounded first event")
        graphs.append(build_grounded_graph(view["current_mapped_smiles"], None))
        moves.append(grounded)
        inventories.append(inventory_factory(view["current_mapped_smiles"],
                                             grounded[0]))
        directions.append(view["direction"])
    prediction = model(graphs, moves, inventories, directions)

    future_mask = torch.tensor(
        [row["future_mask"] for row in rows], dtype=torch.bool,
        device=prediction["future"].device)
    if future_mask.shape != (len(rows), 3):
        raise ValueError("future masks must be B by 3")
    future_keys = [row["future_keys"] for row in rows]
    future_states = [row["future_states"] for row in rows]
    target_rows = []
    for row_index, (states, keys, masks) in enumerate(zip(
            future_states, future_keys, future_mask.tolist(), strict=True)):
        if len(states) != 3 or len(keys) != 3:
            raise ValueError("future state/key rows must have three horizons")
        for column, (state, key, valid) in enumerate(
                zip(states, keys, masks, strict=True)):
            if valid:
                if not isinstance(state, str) or not state or not key:
                    raise ValueError("valid future target lacks state or key")
                target_rows.append((row_index, column, state))
            elif state is not None or key is not None:
                raise ValueError("masked future target contains hidden label")
    targets = prediction["future"].new_zeros(prediction["future"].shape)
    base_model = model.module if hasattr(model, "module") else model
    with torch.no_grad():
        for start in range(0, len(target_rows), target_chunk_size):
            chunk = target_rows[start:start + target_chunk_size]
            graph_chunk = [build_grounded_graph(state, None)
                           for _, _, state in chunk]
            encoded = base_model.encode_targets_packed(graph_chunk)
            for (row_index, column, _), token in zip(chunk, encoded,
                                                      strict=True):
                targets[row_index, column] = token
    total, metrics = full_corpus_loss(
        prediction["action_losses"],
        prediction["transition"], targets[:, 0], future_mask[:, 0],
        [keys[0] for keys in future_keys],
        prediction["future"], targets, future_mask, future_keys,
        temperature=temperature)
    return total, metrics
