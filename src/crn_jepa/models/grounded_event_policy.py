"""Efficient node-grounded decoder for complete electron-flow events.

The decoder factorizes one coupled event as
source pointer -> compatible sink pointer -> CONTINUE/COMMIT.
It never enumerates all primitive source/sink pairs or k-combinations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Mapping, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from ..grounded_actions import (
    GroundedContainer,
    GroundedInventory,
    GroundedMove,
    unordered_event_key,
)
from .grounded_graph import GroundedGraph, GroundedGraphEncoder


_KIND_TO_INDEX = {
    "LP": 0,
    "ATOM": 1,
    "BOND": 2,
    "RADICAL_PAIR": 3,
}


@dataclass(frozen=True)
class DecodedEvent:
    moves: tuple[GroundedMove, ...]
    logprob: float


@dataclass(frozen=True)
class DecodeDiagnostics:
    source_candidates: int
    expanded_moves: int
    completed_events: int
    seconds: float


def rank_completed_events(
    completed: Sequence[DecodedEvent],
    max_results: int,
    *,
    length_normalize: bool = False,
) -> tuple[DecodedEvent, ...]:
    """Deduplicate unordered events, then rank the fixed final result slate."""
    best_by_key: dict[tuple, DecodedEvent] = {}
    for item in completed:
        key = unordered_event_key(item.moves)
        previous = best_by_key.get(key)
        if previous is None or item.logprob > previous.logprob:
            best_by_key[key] = item
    ranked = sorted(
        best_by_key.values(),
        key=lambda item: (
            item.logprob / len(item.moves)
            if length_normalize else item.logprob
        ),
        reverse=True,
    )
    return tuple(ranked[:max_results])


@dataclass
class _Prefix:
    moves: tuple[GroundedMove, ...]
    hidden: torch.Tensor
    score: float


class GroundedElectronFlowPolicy(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        num_graph_layers: int = 5,
        dropout: float = 0.1,
        max_event_moves: int = 5,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_event_moves = max_event_moves
        self.graph_encoder = GroundedGraphEncoder(
            hidden_dim=hidden_dim,
            num_layers=num_graph_layers,
            dropout=dropout,
        )
        self.container_kind = nn.Embedding(len(_KIND_TO_INDEX), hidden_dim)
        self.container_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.budget_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.prefix_init = nn.Linear(hidden_dim, hidden_dim)
        self.source_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.sink_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.move_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.prefix_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.decision_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def encode_observation(
        self,
        graph: GroundedGraph,
        *,
        event_depth: int,
        remaining_budget: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nodes, pooled = self.graph_encoder(graph)
        budget = torch.tensor(
            [
                min(max(float(event_depth), 0.0), 32.0) / 32.0,
                min(max(float(remaining_budget), 0.0), 32.0) / 32.0,
            ],
            dtype=pooled.dtype,
            device=pooled.device,
        )
        context = self.context_encoder(
            torch.cat((pooled, self.budget_encoder(budget)), dim=-1)
        )
        prefix = torch.tanh(self.prefix_init(context))
        return nodes, context, prefix

    def encode_containers(
        self,
        nodes: torch.Tensor,
        atom_maps: Sequence[int],
        containers: Sequence[GroundedContainer],
    ) -> torch.Tensor:
        if not containers:
            return nodes.new_zeros((0, self.hidden_dim))
        positions = {int(value): index for index, value in enumerate(atom_maps)}
        rows = []
        for container in containers:
            missing = set(container.atom_maps) - set(positions)
            if missing:
                raise ValueError(f"container maps absent from graph: {sorted(missing)}")
            left = nodes[positions[container.atom_maps[0]]]
            if len(container.atom_maps) == 2:
                right = nodes[positions[container.atom_maps[1]]]
            else:
                right = torch.zeros_like(left)
            pair_sum = left + right
            pair_diff = torch.abs(left - right)
            kind = self.container_kind.weight[_KIND_TO_INDEX[container.kind]]
            rows.append(
                self.container_encoder(
                    torch.cat((pair_sum, pair_diff, kind), dim=-1)
                )
            )
        return torch.stack(rows, dim=0)

    def source_logits(
        self,
        source_embeddings: torch.Tensor,
        context: torch.Tensor,
        prefix: torch.Tensor,
    ) -> torch.Tensor:
        count = source_embeddings.shape[0]
        return self.source_head(
            torch.cat(
                (
                    source_embeddings,
                    context.expand(count, -1),
                    prefix.expand(count, -1),
                ),
                dim=-1,
            )
        ).squeeze(-1)

    def sink_logits(
        self,
        sink_embeddings: torch.Tensor,
        source_embedding: torch.Tensor,
        context: torch.Tensor,
        prefix: torch.Tensor,
    ) -> torch.Tensor:
        count = sink_embeddings.shape[0]
        return self.sink_head(
            torch.cat(
                (
                    sink_embeddings,
                    source_embedding.expand(count, -1),
                    context.expand(count, -1),
                    prefix.expand(count, -1),
                ),
                dim=-1,
            )
        ).squeeze(-1)

    def encode_move(
        self,
        source_embedding: torch.Tensor,
        sink_embedding: torch.Tensor,
    ) -> torch.Tensor:
        return self.move_encoder(
            torch.cat(
                (
                    source_embedding,
                    sink_embedding,
                    source_embedding * sink_embedding,
                    torch.abs(source_embedding - sink_embedding),
                ),
                dim=-1,
            )
        )

    def update_prefix(
        self,
        prefix: torch.Tensor,
        move_embedding: torch.Tensor,
    ) -> torch.Tensor:
        return self.prefix_gru(
            move_embedding.unsqueeze(0),
            prefix.unsqueeze(0),
        ).squeeze(0)

    def decision_logits(
        self,
        context: torch.Tensor,
        prefix: torch.Tensor,
    ) -> torch.Tensor:
        return self.decision_head(torch.cat((context, prefix), dim=-1))


def remaining_gold_source_loss(
    source_logits: torch.Tensor,
    remaining_source_indices: Sequence[int],
) -> torch.Tensor:
    """Negative log probability assigned to any remaining gold source."""
    if not remaining_source_indices:
        raise ValueError("remaining gold source set is empty")
    unique = sorted(set(remaining_source_indices))
    log_probs = F.log_softmax(source_logits, dim=-1)
    return -torch.logsumexp(log_probs[unique], dim=0)


def _encode_policy_observation(
    model: GroundedElectronFlowPolicy,
    graph: GroundedGraph,
    *,
    event_depth: int,
    remaining_budget: int,
    direction=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode one policy observation, optionally through a direction-aware model.

    The optional path is intentionally duck-typed so the Phase-3 base model
    remains unchanged.  Direction is metadata about the action semantics, not
    source identity.
    """
    if direction is None:
        return model.encode_observation(
            graph,
            event_depth=event_depth,
            remaining_budget=remaining_budget,
        )
    encoder = getattr(model, "encode_directional_observation", None)
    if encoder is None:
        raise TypeError(
            "direction was supplied but the policy has no "
            "encode_directional_observation method"
        )
    return encoder(
        graph,
        event_depth=event_depth,
        remaining_budget=remaining_budget,
        direction=direction,
    )


def teacher_forced_event_loss(
    model: GroundedElectronFlowPolicy,
    graph: GroundedGraph,
    inventory: GroundedInventory,
    gold_raw_moves: Sequence[Mapping],
    *,
    event_depth: int,
    remaining_budget: int,
    rng: random.Random | None = None,
    marginal_source_loss: bool = False,
    direction=None,
) -> tuple[torch.Tensor, dict]:
    """Teacher-force one unordered FLOW event with randomized move order.

    Source/sink choices use categorical softmaxes, eliminating the Phase-2
    all-negative BCE shortcut. The event length is learned by CONTINUE/COMMIT,
    so no separate cardinality classifier is required.
    """

    moves = [GroundedMove.from_raw(item) for item in gold_raw_moves]
    if not moves:
        raise ValueError("gold FLOW event is empty")
    if rng is not None and len(moves) > 1:
        rng.shuffle(moves)

    nodes, context, prefix = _encode_policy_observation(
        model,
        graph,
        event_depth=event_depth,
        remaining_budget=remaining_budget,
        direction=direction,
    )
    sources = tuple(inventory.sources)
    source_embeddings = model.encode_containers(
        nodes, graph.atom_maps, sources
    )
    losses = []
    source_correct = sink_correct = decision_correct = 0
    source_total = sink_total = 0

    for index, move in enumerate(moves):
        if move.source not in sources:
            raise ValueError("gold source absent from grounded inventory")
        source_target = sources.index(move.source)
        source_logits = model.source_logits(source_embeddings, context, prefix)
        if marginal_source_loss:
            losses.append(remaining_gold_source_loss(
                source_logits,
                [sources.index(item.source) for item in moves[index:]],
            ))
        else:
            losses.append(
                F.cross_entropy(
                    source_logits.unsqueeze(0),
                    torch.tensor(
                        [source_target],
                        dtype=torch.long,
                        device=source_logits.device,
                    ),
                )
            )
        source_correct += int(int(source_logits.argmax()) == source_target)
        source_total += 1

        sinks = tuple(inventory.compatible_sinks(move.source))
        if move.sink not in sinks:
            raise ValueError("gold sink absent from source-conditioned inventory")
        sink_target = sinks.index(move.sink)
        sink_embeddings = model.encode_containers(nodes, graph.atom_maps, sinks)
        sink_logits = model.sink_logits(
            sink_embeddings,
            source_embeddings[source_target],
            context,
            prefix,
        )
        losses.append(
            F.cross_entropy(
                sink_logits.unsqueeze(0),
                torch.tensor(
                    [sink_target],
                    dtype=torch.long,
                    device=sink_logits.device,
                ),
            )
        )
        sink_correct += int(int(sink_logits.argmax()) == sink_target)
        sink_total += 1

        move_embedding = model.encode_move(
            source_embeddings[source_target],
            sink_embeddings[sink_target],
        )
        prefix = model.update_prefix(prefix, move_embedding)
        decision = model.decision_logits(context, prefix)
        # 0=CONTINUE, 1=COMMIT.
        decision_target = 1 if index == len(moves) - 1 else 0
        decision_correct += int(int(decision.argmax()) == decision_target)
        losses.append(
            F.cross_entropy(
                decision.unsqueeze(0),
                torch.tensor(
                    [decision_target],
                    dtype=torch.long,
                    device=decision.device,
                ),
            )
        )

    return torch.stack(losses).mean(), {
        "source_top1": source_correct / max(source_total, 1),
        "sink_top1_given_gold_source": sink_correct / max(sink_total, 1),
        "continue_commit_accuracy": decision_correct / len(moves),
        "moves": len(moves),
    }


@torch.no_grad()
def decode_events(
    model: GroundedElectronFlowPolicy,
    graph: GroundedGraph,
    inventory: GroundedInventory,
    *,
    event_depth: int,
    remaining_budget: int,
    beam_size: int = 16,
    source_width: int = 8,
    sink_width: int = 8,
    move_width: int = 16,
    max_results: int = 32,
    length_normalize: bool = False,
    direction=None,
) -> tuple[tuple[DecodedEvent, ...], DecodeDiagnostics]:
    """Directly decode complete coupled events with a bounded prefix beam."""

    started = time.time()
    nodes, context, initial_prefix = _encode_policy_observation(
        model,
        graph,
        event_depth=event_depth,
        remaining_budget=remaining_budget,
        direction=direction,
    )
    sources = tuple(inventory.sources)
    if not sources:
        return (), DecodeDiagnostics(0, 0, 0, time.time() - started)
    source_embeddings = model.encode_containers(
        nodes, graph.atom_maps, sources
    )
    sink_cache: dict[
        GroundedContainer,
        tuple[tuple[GroundedContainer, ...], torch.Tensor],
    ] = {}

    prefixes = [_Prefix(moves=(), hidden=initial_prefix, score=0.0)]
    completed: list[DecodedEvent] = []
    expanded_moves = 0

    for step in range(model.max_event_moves):
        next_prefixes: list[_Prefix] = []
        for prefix_item in prefixes:
            source_logits = model.source_logits(
                source_embeddings,
                context,
                prefix_item.hidden,
            )
            source_logp = F.log_softmax(source_logits, dim=-1)
            keep_sources = min(source_width, len(sources))
            source_indices = torch.topk(
                source_logp, k=keep_sources
            ).indices.tolist()
            candidate_expansions = []

            for source_index in source_indices:
                source = sources[source_index]
                if source not in sink_cache:
                    sinks = tuple(inventory.compatible_sinks(source))
                    embeddings = model.encode_containers(
                        nodes, graph.atom_maps, sinks
                    )
                    sink_cache[source] = (sinks, embeddings)
                sinks, sink_embeddings = sink_cache[source]
                if not sinks:
                    continue
                sink_logits = model.sink_logits(
                    sink_embeddings,
                    source_embeddings[source_index],
                    context,
                    prefix_item.hidden,
                )
                sink_logp = F.log_softmax(sink_logits, dim=-1)
                keep_sinks = min(sink_width, len(sinks))
                sink_indices = torch.topk(
                    sink_logp, k=keep_sinks
                ).indices.tolist()

                for sink_index in sink_indices:
                    move = GroundedMove(
                        source=source,
                        sink=sinks[sink_index],
                    )
                    if move in prefix_item.moves:
                        continue
                    score = (
                        prefix_item.score
                        + float(source_logp[source_index])
                        + float(sink_logp[sink_index])
                    )
                    candidate_expansions.append(
                        (
                            score,
                            move,
                            source_embeddings[source_index],
                            sink_embeddings[sink_index],
                        )
                    )

            candidate_expansions.sort(key=lambda item: item[0], reverse=True)
            for score, move, source_emb, sink_emb in candidate_expansions[:move_width]:
                expanded_moves += 1
                move_embedding = model.encode_move(source_emb, sink_emb)
                hidden = model.update_prefix(prefix_item.hidden, move_embedding)
                decision_logp = F.log_softmax(
                    model.decision_logits(context, hidden),
                    dim=-1,
                )
                moves = prefix_item.moves + (move,)
                completed.append(
                    DecodedEvent(
                        moves=moves,
                        logprob=score + float(decision_logp[1]),
                    )
                )
                if step + 1 < model.max_event_moves:
                    next_prefixes.append(
                        _Prefix(
                            moves=moves,
                            hidden=hidden,
                            score=score + float(decision_logp[0]),
                        )
                    )

        next_prefixes.sort(key=lambda item: item.score, reverse=True)
        prefixes = next_prefixes[:beam_size]
        if not prefixes:
            break

    ranked = rank_completed_events(
        completed, max_results, length_normalize=length_normalize
    )
    return ranked, DecodeDiagnostics(
        source_candidates=len(sources),
        expanded_moves=expanded_moves,
        completed_events=len({unordered_event_key(item.moves) for item in completed}),
        seconds=time.time() - started,
    )
