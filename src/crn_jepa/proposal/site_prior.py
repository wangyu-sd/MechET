"""Train-only local site prior for GT-blind primitive ranking."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import torch

from ..model_inputs import EventView
from ..schema import ElectronEvent


def _key(value: int | None) -> str:
    return "null" if value is None else str(int(value))


@dataclass(frozen=True)
class SitePrior:
    """Empirical Bayes enrichment of proposal-time source and sink site codes."""

    prior_size: float
    candidate_total: int
    positive_total: int
    source_all: Mapping[str, int]
    source_positive: Mapping[str, int]
    sink_all: Mapping[str, int]
    sink_positive: Mapping[str, int]
    kind: str = "train_only_source_sink_site_prior"

    @property
    def base_rate(self) -> float:
        return self.positive_total / self.candidate_total

    @classmethod
    def fit(cls, rows: Iterable[dict], *, prior_size: float = 1000) -> SitePrior:
        if not math.isfinite(prior_size) or prior_size <= 0:
            raise ValueError("prior_size must be finite and positive")
        source_all: Counter[str] = Counter()
        source_positive: Counter[str] = Counter()
        sink_all: Counter[str] = Counter()
        sink_positive: Counter[str] = Counter()
        candidate_total = positive_total = 0
        for row in rows:
            positives = {int(index) for index in row["positive_primitive_indices"]}
            events = row["primitive_events"]
            if any(index < 0 or index >= len(events) for index in positives):
                raise ValueError("positive primitive index outside candidate pool")
            for index, event in enumerate(events):
                moves = event["moves"]
                if len(moves) != 1:
                    raise ValueError("site prior expects single-move primitives")
                source = _key(moves[0].get("source_site_code"))
                sink = _key(moves[0].get("sink_site_code"))
                source_all[source] += 1
                sink_all[sink] += 1
                candidate_total += 1
                if index in positives:
                    source_positive[source] += 1
                    sink_positive[sink] += 1
                    positive_total += 1
        if candidate_total == 0 or positive_total == 0:
            raise ValueError("site prior requires candidates and positive labels")
        return cls(
            prior_size=float(prior_size),
            candidate_total=candidate_total,
            positive_total=positive_total,
            source_all=dict(source_all),
            source_positive=dict(source_positive),
            sink_all=dict(sink_all),
            sink_positive=dict(sink_positive),
        )

    @classmethod
    def from_train_events(
        cls,
        background: SitePrior,
        events: Iterable[ElectronEvent | EventView],
        *,
        prior_size: float = 1000,
    ) -> SitePrior:
        """Use train-only reference moves as foreground over a fixed candidate pool."""
        if background.kind != "train_only_source_sink_site_prior":
            raise ValueError("background must be a train proposal site prior")
        if not math.isfinite(prior_size) or prior_size <= 0:
            raise ValueError("prior_size must be finite and positive")
        source: Counter[str] = Counter()
        sink: Counter[str] = Counter()
        positive_total = 0
        for event in events:
            if event.event_family != "FLOW":
                continue
            for move in event.moves:
                source[_key(move.source_site_code)] += 1
                sink[_key(move.sink_site_code)] += 1
                positive_total += 1
        if positive_total == 0:
            raise ValueError("no train FLOW moves for site prior")
        return cls(
            prior_size=float(prior_size),
            candidate_total=background.candidate_total,
            positive_total=positive_total,
            source_all=dict(background.source_all),
            source_positive=dict(source),
            sink_all=dict(background.sink_all),
            sink_positive=dict(sink),
            kind="train_event_source_sink_site_prior",
        )

    def _log_enrichment(
        self,
        code: int | None,
        all_counts: Mapping[str, int],
        positive_counts: Mapping[str, int],
    ) -> float:
        key = _key(code)
        posterior = (
            positive_counts.get(key, 0) + self.base_rate * self.prior_size
        ) / (all_counts.get(key, 0) + self.prior_size)
        return math.log(posterior / self.base_rate)

    def score_codes(self, source: int | None, sink: int | None) -> float:
        return self._log_enrichment(
            source, self.source_all, self.source_positive
        ) + self._log_enrichment(
            sink, self.sink_all, self.sink_positive
        )

    def score_events(
        self,
        events: Sequence[ElectronEvent | EventView],
        *,
        device: torch.device | str,
    ) -> torch.Tensor:
        return torch.tensor(
            [
                self.score_codes(
                    event.moves[0].source_site_code,
                    event.moves[0].sink_site_code,
                )
                for event in events
            ],
            dtype=torch.float32,
            device=device,
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "ranker": self.kind,
            "prior_size": self.prior_size,
            "candidate_total": self.candidate_total,
            "positive_total": self.positive_total,
            "source_all": dict(self.source_all),
            "source_positive": dict(self.source_positive),
            "sink_all": dict(self.sink_all),
            "sink_positive": dict(self.sink_positive),
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> SitePrior:
        if payload.get("schema_version") != 1 or payload.get("ranker") not in {
            "train_only_source_sink_site_prior",
            "train_event_source_sink_site_prior",
        }:
            raise ValueError("unsupported site prior")
        prior = cls(
            prior_size=float(payload["prior_size"]),
            candidate_total=int(payload["candidate_total"]),
            positive_total=int(payload["positive_total"]),
            source_all={str(k): int(v) for k, v in payload["source_all"].items()},
            source_positive={str(k): int(v) for k, v in payload["source_positive"].items()},
            sink_all={str(k): int(v) for k, v in payload["sink_all"].items()},
            sink_positive={str(k): int(v) for k, v in payload["sink_positive"].items()},
            kind=str(payload["ranker"]),
        )
        if (
            not math.isfinite(prior.prior_size)
            or prior.prior_size <= 0
            or prior.candidate_total < 1
            or not 0 < prior.positive_total <= prior.candidate_total
        ):
            raise ValueError("invalid site prior counts")
        return prior
