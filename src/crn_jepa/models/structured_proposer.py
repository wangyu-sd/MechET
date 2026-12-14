"""Learned cardinality / primitive / event-set scoring for structured events."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class StructuredEventProposer(nn.Module):
    """Score event cardinality, primitive moves, and unordered move sets.

    The set composer has no positional encoding. Combined with masked mean
    pooling this makes event-set scores invariant to primitive ordering.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        *,
        max_moves: int = 5,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if max_moves < 1:
            raise ValueError("max_moves must be positive")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.max_moves = max_moves
        self.cardinality_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, max_moves),
        )
        self.primitive_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
        self.state_to_move = nn.Linear(hidden_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.cardinality_embedding = nn.Embedding(max_moves + 1, hidden_dim)
        self.set_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def cardinality_logits(self, state_latent: torch.Tensor) -> torch.Tensor:
        return self.cardinality_head(state_latent)

    def primitive_scores(
        self,
        state_latent: torch.Tensor,
        primitive_latents: torch.Tensor,
    ) -> torch.Tensor:
        if state_latent.ndim == 1:
            state_latent = state_latent.unsqueeze(0)
        if state_latent.shape[0] != 1:
            raise ValueError("primitive_scores expects one state at a time")
        state = state_latent.expand(primitive_latents.shape[0], -1)
        return self.primitive_head(
            torch.cat((state, primitive_latents, state * primitive_latents), dim=-1)
        ).squeeze(-1)

    def event_set_scores(
        self,
        state_latent: torch.Tensor,
        event_sets: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Score variable-cardinality unordered sets of primitive embeddings."""
        if not event_sets:
            raise ValueError("event_sets must be non-empty")
        if state_latent.ndim == 1:
            state_latent = state_latent.unsqueeze(0)
        if state_latent.shape[0] not in {1, len(event_sets)}:
            raise ValueError("state batch must be singleton or match event sets")
        lengths = [int(item.shape[0]) for item in event_sets]
        if any(length < 1 or length > self.max_moves for length in lengths):
            raise ValueError("event set cardinality outside configured range")

        padded = pad_sequence(event_sets, batch_first=True)
        batch, width, _ = padded.shape
        device = padded.device
        if state_latent.shape[0] == 1:
            states = state_latent.expand(batch, -1)
        else:
            states = state_latent
        conditioned = padded + self.state_to_move(states).unsqueeze(1)
        positions = torch.arange(width, device=device).unsqueeze(0)
        length_tensor = torch.tensor(lengths, device=device).unsqueeze(1)
        mask = positions >= length_tensor
        encoded = self.set_encoder(
            conditioned,
            src_key_padding_mask=mask,
        )
        keep = (~mask).unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1.0)
        cardinality = self.cardinality_embedding(
            torch.tensor(lengths, dtype=torch.long, device=device)
        )
        return self.set_head(
            torch.cat((states, pooled, states * pooled, cardinality), dim=-1)
        ).squeeze(-1)
