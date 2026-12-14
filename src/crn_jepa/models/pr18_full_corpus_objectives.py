"""Separate masked h=1/2/4 latent alignment from grounded action loss."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from ..grounded_actions import GroundedInventory, GroundedMove
from .grounded_graph import GroundedGraph
from .pr15_multiobjective_world import duplicate_aware_contrastive_loss


HORIZONS = (1, 2, 4)


def teacher_forced_from_tokens(
    policy, graph: GroundedGraph, inventory: GroundedInventory,
    moves: Sequence[GroundedMove], nodes: torch.Tensor,
    context: torch.Tensor, prefix: torch.Tensor,
) -> torch.Tensor:
    """Reuse the existing grounded source/sink/commit heads after packed encoding."""
    if not 1 <= len(moves) <= 6:
        raise ValueError("grounded first event must contain 1-6 moves")
    sources = tuple(inventory.sources)
    source_embeddings = policy.encode_containers(nodes, graph.atom_maps, sources)
    losses = []
    for index, move in enumerate(moves):
        if move.source not in sources:
            raise ValueError("gold source absent from grounded inventory")
        source_target = sources.index(move.source)
        source_logits = policy.source_logits(source_embeddings, context, prefix)
        losses.append(F.cross_entropy(
            source_logits.unsqueeze(0),
            torch.tensor([source_target], device=source_logits.device)))
        sinks = tuple(inventory.compatible_sinks(move.source))
        if move.sink not in sinks:
            raise ValueError("gold sink absent from source-conditioned inventory")
        sink_target = sinks.index(move.sink)
        sink_embeddings = policy.encode_containers(nodes, graph.atom_maps, sinks)
        sink_logits = policy.sink_logits(
            sink_embeddings, source_embeddings[source_target], context, prefix)
        losses.append(F.cross_entropy(
            sink_logits.unsqueeze(0),
            torch.tensor([sink_target], device=sink_logits.device)))
        move_embedding = policy.encode_move(
            source_embeddings[source_target], sink_embeddings[sink_target])
        prefix = policy.update_prefix(prefix, move_embedding)
        decision = policy.decision_logits(context, prefix)
        decision_target = 1 if index == len(moves) - 1 else 0
        losses.append(F.cross_entropy(
            decision.unsqueeze(0),
            torch.tensor([decision_target], device=decision.device)))
    return torch.stack(losses).mean()


def _masked_contrastive(predictions: torch.Tensor, targets: torch.Tensor,
                        mask: torch.Tensor, keys: Sequence[str | None],
                        temperature: float) -> tuple[torch.Tensor | None, int]:
    if (predictions.ndim != 2 or targets.shape != predictions.shape
            or mask.shape != (predictions.shape[0],)
            or mask.dtype != torch.bool or len(keys) != predictions.shape[0]):
        raise ValueError("masked contrastive target shape invalid")
    selected = mask.nonzero(as_tuple=True)[0]
    selected_keys = [keys[int(index)] for index in selected]
    if any(not isinstance(key, str) or not key for key in selected_keys):
        raise ValueError("valid target lacks a canonical chemical state key")
    if len(selected) < 2:
        return None, int(len(selected))
    loss = duplicate_aware_contrastive_loss(
        predictions[selected], targets[selected], selected_keys, temperature)
    return loss, int(len(selected))


def full_corpus_loss(
    action_losses: Sequence[torch.Tensor],
    transition_predictions: torch.Tensor | None,
    transition_targets: torch.Tensor | None,
    transition_mask: torch.Tensor | None,
    transition_keys: Sequence[str | None] | None,
    future_predictions: torch.Tensor,
    future_targets: torch.Tensor,
    future_mask: torch.Tensor,
    future_keys: Sequence[Sequence[str | None]],
    *, temperature: float,
) -> tuple[torch.Tensor, dict]:
    """Return L_action + 0.5 L_transition + 0.5 mean(valid horizon losses)."""
    if (not action_losses or any(item.ndim != 0 or not torch.isfinite(item)
                                 for item in action_losses)
            or future_predictions.ndim != 3
            or future_predictions.shape[1] != 3
            or future_targets.shape != future_predictions.shape
            or future_mask.shape != future_predictions.shape[:2]
            or future_mask.dtype != torch.bool
            or len(future_keys) != future_predictions.shape[0]
            or any(len(row) != 3 for row in future_keys)):
        raise ValueError("full-corpus objective input shape invalid")
    action = torch.stack(tuple(action_losses)).mean()
    # Keep optional heads in the autograd graph even when a rank has no
    # eligible targets for that objective in this local DDP microbatch.
    zero = action * 0 + future_predictions.sum() * 0
    if transition_predictions is not None:
        zero = zero + transition_predictions.sum() * 0
    provided = (transition_predictions, transition_targets,
                transition_mask, transition_keys)
    if any(item is None for item in provided) and not all(
            item is None for item in provided):
        raise ValueError("transition objective fields must be all present or absent")
    transition = None
    transition_effective = 0
    if all(item is not None for item in provided):
        transition, transition_effective = _masked_contrastive(
            transition_predictions, transition_targets, transition_mask,
            transition_keys, temperature)
    horizon_losses = []
    future_effective = {}
    future_pred_std = {}
    future_target_std = {}
    future_noncollapsed = {}
    for column, horizon in enumerate(HORIZONS):
        loss, count = _masked_contrastive(
            future_predictions[:, column], future_targets[:, column],
            future_mask[:, column], [row[column] for row in future_keys],
            temperature)
        future_effective[horizon] = count
        if count >= 2:
            selected_pred = future_predictions[future_mask[:, column]].detach().float()
            selected_target = future_targets[future_mask[:, column]].detach().float()
            pred_std = float(selected_pred.std(dim=0, unbiased=False).mean())
            target_std = float(selected_target.std(dim=0, unbiased=False).mean())
            future_pred_std[horizon] = pred_std
            future_target_std[horizon] = target_std
            future_noncollapsed[horizon] = pred_std > 1e-4
        else:
            future_pred_std[horizon] = None
            future_target_std[horizon] = None
            future_noncollapsed[horizon] = None
        if loss is not None:
            horizon_losses.append(loss)
    future = torch.stack(horizon_losses).mean() if horizon_losses else zero
    transition_value = transition if transition is not None else zero
    total = action + 0.5 * transition_value + 0.5 * future
    return total, {
        "action_tensor": action,
        "transition_tensor": transition_value,
        "future_tensor": future,
        "transition_effective": transition_effective,
        "future_effective": future_effective,
        "future_pred_std": future_pred_std,
        "future_target_std": future_target_std,
        "future_noncollapsed": future_noncollapsed,
        "future_valid_horizons": len(horizon_losses),
    }
