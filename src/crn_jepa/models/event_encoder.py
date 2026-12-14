"""Typed, site-aware elementary-event encoder for Phase-0.

Only information available when the candidate event is proposed may enter this
encoder. Target state, consumed/produced participant counts, executor result,
evidence label and source identity are deliberately excluded.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from ..features import EVENT_SITE_BUCKETS
from ..model_inputs import EventView, event_to_view
from ..schema import ElectronEvent, EventDirection


def _bucket(text: str, size: int) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % size


class ElectronEventEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        family_buckets: int = 64,
        move_buckets: int = 64,
        site_buckets: int = EVENT_SITE_BUCKETS,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.family_embedding = nn.Embedding(family_buckets, hidden_dim)
        self.move_embedding = nn.Embedding(move_buckets, hidden_dim)
        self.site_embedding = nn.Embedding(site_buckets, hidden_dim)
        self.direction_embedding = nn.Embedding(len(EventDirection), hidden_dim)
        self.numeric = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output = nn.Sequential(
            nn.Linear(hidden_dim * 6, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self._direction_to_index = {
            value: index for index, value in enumerate(EventDirection)
        }

    def _site_pool(
        self,
        codes: Sequence[int],
        *,
        device: torch.device,
    ) -> torch.Tensor:
        if not codes:
            return torch.zeros(
                self.hidden_dim,
                device=device,
                dtype=self.site_embedding.weight.dtype,
            )
        ids = torch.tensor(
            [int(code) % self.site_embedding.num_embeddings for code in codes],
            dtype=torch.long,
            device=device,
        )
        return self.site_embedding(ids).mean(dim=0)

    def _one(self, event: ElectronEvent | EventView) -> torch.Tensor:
        event = event_to_view(event)
        device = self.family_embedding.weight.device
        family_id = torch.tensor(
            [_bucket(event.event_family, self.family_embedding.num_embeddings)],
            dtype=torch.long,
            device=device,
        )
        family = self.family_embedding(family_id).squeeze(0)

        move_ids = torch.tensor(
            [
                _bucket(move.move_type, self.move_embedding.num_embeddings)
                for move in event.moves
            ],
            dtype=torch.long,
            device=device,
        )
        moves = self.move_embedding(move_ids).mean(dim=0)

        source_sites = self._site_pool(
            [
                int(move.source_site_code)
                for move in event.moves
                if move.source_site_code is not None
            ],
            device=device,
        )
        sink_sites = self._site_pool(
            [
                int(move.sink_site_code)
                for move in event.moves
                if move.sink_site_code is not None
            ],
            device=device,
        )

        direction_id = torch.tensor(
            [self._direction_to_index[event.direction]],
            dtype=torch.long,
            device=device,
        )
        direction = self.direction_embedding(direction_id).squeeze(0)

        numeric_values = torch.tensor(
            [
                float(len(event.moves)),
                float(sum(abs(m.electron_delta) for m in event.moves)),
                float(sum(abs(m.charge_delta) for m in event.moves)),
                float(sum(abs(m.radical_delta) for m in event.moves)),
            ],
            dtype=torch.float32,
            device=device,
        )
        numeric = self.numeric(numeric_values)
        return self.output(
            torch.cat(
                (
                    family,
                    moves,
                    source_sites,
                    sink_sites,
                    direction,
                    numeric,
                ),
                dim=-1,
            )
        )

    def forward(
        self,
        events: Sequence[ElectronEvent | EventView],
    ) -> torch.Tensor:
        if not events:
            raise ValueError("ElectronEventEncoder requires at least one event")
        return torch.stack([self._one(event) for event in events], dim=0)


class EventSequenceEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

    def forward(
        self,
        sequences: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        if not sequences:
            raise ValueError("no event sequences")
        lengths = []
        for sequence in sequences:
            if sequence.ndim != 2 or sequence.shape[0] < 1:
                raise ValueError("each event sequence must be [T, D]")
            lengths.append(int(sequence.shape[0]))
        padded = pad_sequence(sequences, batch_first=True)
        packed = pack_padded_sequence(
            padded,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        return hidden[-1]
