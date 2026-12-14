"""Tensor-level JEPA building blocks.

This module intentionally does not define the molecular graph encoder. It takes
state/event latent tensors so graph backends can evolve independently of the
Phase-0 objective.
"""

from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F


class LatentFuturePredictor(nn.Module):
    """Action-conditioned multi-horizon latent predictor.

    Horizon uses a deterministic sinusoidal encoding rather than a learned
    lookup table. This allows evaluation at h=8 after training on h=1,2,4
    without introducing an untrained random horizon embedding.
    """

    def __init__(
        self,
        latent_dim: int,
        event_dim: int,
        hidden_dim: int = 512,
        max_horizon: int = 32,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.event_dim = event_dim
        self.hidden_dim = hidden_dim
        self.max_horizon = max_horizon
        half = max(1, hidden_dim // 2)
        denominator = max(1, half - 1)
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, dtype=torch.float32)
            / denominator
        )
        self.register_buffer("horizon_frequencies", frequencies)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + event_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def _encode_horizon(self, horizon: torch.Tensor) -> torch.Tensor:
        values = horizon.float().unsqueeze(-1)
        angles = values * self.horizon_frequencies.unsqueeze(0)
        encoded = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if encoded.shape[-1] < self.hidden_dim:
            encoded = F.pad(encoded, (0, self.hidden_dim - encoded.shape[-1]))
        return encoded[:, : self.hidden_dim]

    def forward(
        self,
        state_latent: torch.Tensor,
        event_latent: torch.Tensor,
        horizon: torch.Tensor,
    ) -> torch.Tensor:
        if horizon.numel() == 0:
            raise ValueError("horizon tensor must be non-empty")
        if horizon.min().item() < 1 or horizon.max().item() > self.max_horizon:
            raise ValueError("horizon outside predictor range")
        h = self._encode_horizon(horizon)
        x = torch.cat((state_latent, event_latent, h), dim=-1)
        return self.net(x)


class EMATarget(nn.Module):
    """EMA copy of an arbitrary encoder used for stop-gradient targets."""

    def __init__(self, encoder: nn.Module, momentum: float = 0.996) -> None:
        super().__init__()
        if not 0.0 < momentum < 1.0:
            raise ValueError("momentum must be in (0, 1)")
        self.encoder = deepcopy(encoder)
        self.momentum = momentum
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, online_encoder: nn.Module) -> None:
        online = dict(online_encoder.named_parameters())
        for name, target_parameter in self.encoder.named_parameters():
            source = online[name]
            target_parameter.data.mul_(self.momentum).add_(
                source.data,
                alpha=1.0 - self.momentum,
            )

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        return self.encoder(*args, **kwargs)


def jepa_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    variance_weight: float = 0.02,
) -> torch.Tensor:
    """Cosine-alignment loss plus a simple anti-collapse variance penalty."""
    target = target.detach()
    align = 1.0 - F.cosine_similarity(prediction, target, dim=-1).mean()
    std = torch.sqrt(prediction.var(dim=0, unbiased=False) + 1e-4)
    variance_penalty = F.relu(1.0 - std).mean()
    return align + variance_weight * variance_penalty
