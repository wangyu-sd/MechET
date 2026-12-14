"""Beam composition over learned primitive and event-set scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from ..models.structured_proposer import StructuredEventProposer


@dataclass(frozen=True)
class BeamProposal:
    primitive_indices: tuple[int, ...]
    cardinality: int
    score: float


def _connected(indices: tuple[int, ...], atom_sets: Sequence[frozenset[int]]) -> bool:
    reached = {indices[0]}
    atoms = set(atom_sets[indices[0]])
    while len(reached) < len(indices):
        additions = {
            index for index in indices
            if index not in reached and atoms.intersection(atom_sets[index])
        }
        if not additions:
            return False
        reached.update(additions)
        for index in additions:
            atoms.update(atom_sets[index])
    return True


@torch.no_grad()
def beam_compose_indices(
    proposer: StructuredEventProposer,
    *,
    state_latent: torch.Tensor,
    primitive_latents: torch.Tensor,
    top_primitives: int = 64,
    beam_size: int = 128,
    top_cardinalities: int = 3,
    max_results: int = 128,
    multi_move_mask: Sequence[bool] | None = None,
    balanced_cardinality_results: bool = False,
    primitive_scores_override: torch.Tensor | None = None,
    primitive_atom_sets: Sequence[set[int] | frozenset[int]] | None = None,
    primitive_type_keys: Sequence[str] | None = None,
    pair_type_bonus: Mapping[tuple[str, str], float] | None = None,
) -> tuple[BeamProposal, ...]:
    if primitive_latents.ndim != 2 or primitive_latents.shape[0] < 1:
        raise ValueError("primitive_latents must be [N,D] and non-empty")
    if state_latent.ndim == 1:
        state_latent = state_latent.unsqueeze(0)
    if primitive_atom_sets is not None:
        if len(primitive_atom_sets) != primitive_latents.shape[0]:
            raise ValueError("primitive_atom_sets length must match primitives")
        atom_sets = tuple(frozenset(int(x) for x in item) for item in primitive_atom_sets)
    else:
        atom_sets = None
    if (primitive_type_keys is None) != (pair_type_bonus is None):
        raise ValueError("pair type keys and bonuses must be provided together")
    if primitive_type_keys is not None and len(primitive_type_keys) != primitive_latents.shape[0]:
        raise ValueError("primitive_type_keys length must match primitives")

    def pair_bonus(combo: tuple[int, ...]) -> float:
        if pair_type_bonus is None or len(combo) != 2:
            return 0.0
        key = tuple(sorted((primitive_type_keys[combo[0]], primitive_type_keys[combo[1]])))
        return float(pair_type_bonus.get(key, 0.0))

    if primitive_scores_override is None:
        primitive_scores = proposer.primitive_scores(
            state_latent,
            primitive_latents,
        )
    else:
        if (
            primitive_scores_override.shape != (primitive_latents.shape[0],)
            or primitive_scores_override.device != primitive_latents.device
            or not torch.isfinite(primitive_scores_override).all()
        ):
            raise ValueError("primitive score override must be finite [N] on the latent device")
        primitive_scores = primitive_scores_override
    keep_n = min(int(top_primitives), primitive_latents.shape[0])
    top = torch.topk(primitive_scores, k=keep_n).indices.tolist()
    if multi_move_mask is not None:
        if len(multi_move_mask) != primitive_latents.shape[0]:
            raise ValueError("multi_move_mask length must match primitives")
        multi_top = [index for index in top if multi_move_mask[index]]
    else:
        multi_top = list(top)
    card_logits = proposer.cardinality_logits(state_latent)[0]
    card_count = min(top_cardinalities, proposer.max_moves)
    cardinalities = [
        int(index) + 1
        for index in torch.topk(card_logits, k=card_count).indices.tolist()
    ]

    results: list[BeamProposal] = []
    for cardinality in cardinalities:
        pool = top if cardinality == 1 else multi_top
        if cardinality > len(pool):
            continue
        beam = [(index,) for index in pool]
        if cardinality > 1:
            for size in range(2, cardinality + 1):
                expanded = set()
                for combo in beam:
                    last_position = pool.index(combo[-1])
                    for index in pool[last_position + 1 :]:
                        candidate = combo + (index,)
                        if atom_sets is not None and size == cardinality:
                            if not _connected(candidate, atom_sets):
                                continue
                        expanded.add(candidate)
                if not expanded:
                    beam = []
                    break
                combos = list(expanded)
                set_scores = proposer.event_set_scores(
                    state_latent,
                    [
                        primitive_latents[
                            torch.tensor(
                                combo,
                                dtype=torch.long,
                                device=primitive_latents.device,
                            )
                        ]
                        for combo in combos
                    ],
                )
                if cardinality == 2 and pair_type_bonus is not None:
                    set_scores = set_scores + torch.tensor(
                        [pair_bonus(combo) for combo in combos],
                        dtype=set_scores.dtype,
                        device=set_scores.device,
                    )
                keep = min(beam_size, len(combos))
                order = torch.topk(set_scores, k=keep).indices.tolist()
                beam = [combos[index] for index in order]
        if not beam:
            continue
        set_scores = proposer.event_set_scores(
            state_latent,
            [
                primitive_latents[
                    torch.tensor(
                        combo,
                        dtype=torch.long,
                        device=primitive_latents.device,
                    )
                ]
                for combo in beam
            ],
        )
        card_score = float(torch.log_softmax(card_logits, dim=-1)[cardinality - 1])
        primitive_logp = torch.log_softmax(primitive_scores, dim=-1)
        for combo, set_score in zip(beam, set_scores.tolist()):
            primitive_component = float(
                primitive_logp[
                    torch.tensor(combo, device=primitive_logp.device)
                ].mean()
            )
            results.append(
                BeamProposal(
                    primitive_indices=tuple(combo),
                    cardinality=cardinality,
                    score=(
                        float(set_score)
                        + (pair_bonus(combo) if cardinality == 2 else 0.0)
                        + card_score
                        + primitive_component
                    ),
                )
            )

    results.sort(key=lambda item: item.score, reverse=True)
    if balanced_cardinality_results:
        by_cardinality = {cardinality: [] for cardinality in cardinalities}
        for proposal in results:
            by_cardinality[proposal.cardinality].append(proposal)
        next_index = {cardinality: 0 for cardinality in cardinalities}
        balanced = []
        while len(balanced) < max_results:
            advanced = False
            for cardinality in cardinalities:
                index = next_index[cardinality]
                group = by_cardinality[cardinality]
                if index < len(group):
                    balanced.append(group[index])
                    next_index[cardinality] += 1
                    advanced = True
                    if len(balanced) >= max_results:
                        break
            if not advanced:
                break
        return tuple(balanced)
    return tuple(results[:max_results])
