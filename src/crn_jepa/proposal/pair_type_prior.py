"""Train-only compatibility prior for two-move electron-flow proposals."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement
import math
from typing import Iterable, Mapping

from ..model_inputs import EventView
from ..schema import ElectronEvent


def move_type(raw_move: Mapping) -> str:
    source = (raw_move.get("source") or {}).get("kind") or "NONE"
    sink = (raw_move.get("sink") or {}).get("kind") or "NONE"
    return f"{source}>{sink}"


def pattern(left: str, right: str) -> str:
    return "|".join(sorted((left, right)))


@dataclass(frozen=True)
class PairTypePrior:
    alpha: float
    foreground: Mapping[str, int]
    background: Mapping[str, int]
    foreground_total: int
    background_total: int

    @classmethod
    def fit(
        cls,
        proposal_rows: Iterable[dict],
        train_events: Iterable[ElectronEvent | EventView],
        *,
        alpha: float = 0.5,
    ) -> PairTypePrior:
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        background: Counter[str] = Counter()
        for row in proposal_rows:
            types: Counter[str] = Counter()
            for event in row["primitive_events"]:
                if event["event_family"] != "FLOW":
                    continue
                raw_moves = event["metadata"].get("raw_moves") or ()
                if len(raw_moves) != 1:
                    raise ValueError("FLOW primitive needs one raw move")
                types[move_type(raw_moves[0])] += 1
            for left, right in combinations_with_replacement(sorted(types), 2):
                count = (
                    types[left] * (types[left] - 1) // 2
                    if left == right else types[left] * types[right]
                )
                if count:
                    background[pattern(left, right)] += count

        foreground: Counter[str] = Counter()
        for event in train_events:
            if event.event_family != "FLOW" or len(event.moves) != 2:
                continue
            raw_moves = event.metadata.get("raw_moves") or ()
            if len(raw_moves) != 2:
                raise ValueError("train FLOW pair needs two raw moves")
            foreground[pattern(*(move_type(move) for move in raw_moves))] += 1
        if not foreground or not background:
            raise ValueError("pair-type prior requires train foreground and background")
        return cls(
            alpha=float(alpha),
            foreground=dict(foreground),
            background=dict(background),
            foreground_total=sum(foreground.values()),
            background_total=sum(background.values()),
        )

    @staticmethod
    def primitive_type(event: ElectronEvent) -> str:
        raw_moves = event.metadata.get("raw_moves") or ()
        if len(raw_moves) != 1:
            return "NONE>NONE"
        return move_type(raw_moves[0])

    def score_types(self, left: str, right: str) -> float:
        key = pattern(left, right)
        if key not in self.background:
            return 0.0
        width = len(set(self.foreground) | set(self.background))
        positive_rate = (
            self.foreground.get(key, 0) + self.alpha
        ) / (self.foreground_total + self.alpha * width)
        candidate_rate = (
            self.background[key] + self.alpha
        ) / (self.background_total + self.alpha * width)
        return math.log(positive_rate / candidate_rate)

    def bonuses(self) -> dict[tuple[str, str], float]:
        return {
            tuple(key.split("|")): self.score_types(*key.split("|"))
            for key in self.background
        }

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "ranker": "train_only_two_move_type_prior",
            "alpha": self.alpha,
            "foreground": dict(self.foreground),
            "background": dict(self.background),
            "foreground_total": self.foreground_total,
            "background_total": self.background_total,
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> PairTypePrior:
        if payload.get("schema_version") != 1 or payload.get("ranker") != "train_only_two_move_type_prior":
            raise ValueError("unsupported pair-type prior")
        prior = cls(
            alpha=float(payload["alpha"]),
            foreground={str(k): int(v) for k, v in payload["foreground"].items()},
            background={str(k): int(v) for k, v in payload["background"].items()},
            foreground_total=int(payload["foreground_total"]),
            background_total=int(payload["background_total"]),
        )
        if (
            not math.isfinite(prior.alpha)
            or prior.alpha <= 0
            or prior.foreground_total != sum(prior.foreground.values())
            or prior.background_total != sum(prior.background.values())
            or prior.foreground_total < 1
            or prior.background_total < 1
        ):
            raise ValueError("invalid pair-type prior counts")
        return prior
