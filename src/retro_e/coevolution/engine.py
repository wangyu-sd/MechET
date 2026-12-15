"""Unified Stage-2 Co-Evolution Controller for Retro-E-Plan.

Fixes all Agent-architecture control hazards identified in the 4-expert audit:
  1. Decision-coupled annealing: `effective_anneal_wave` advances ONLY on healthy
     `CONTINUE` waves and pauses on `ROLLBACK_AND_RELAX` (never fighting rollbacks).
  2. Damped curriculum reweighting: EMA smoothing (`alpha=0.35`), per-domain `[min, max]`
     clamps, max per-wave slew rate (`|dw| <= 0.08`), and `min_parsed` sample guard.
  3. Sticky/monotonic `electron_mode`: once `UNIFIED_1E_2E` is unlocked, never
     silently downgrades back to `POLAR_2E` on quiet waves.
  4. Canonical 4-domain schema alignment: zero silent weight drops.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from ..chemistry.electron_substrate import ElectronMode
from .frontier_deficit import (
    AcquisitionDirective,
    FrontierDeficitAnalyzer,
    FrontierDeficitReport,
)


DEFAULT_STAGE2_DOMAIN_WEIGHTS: Dict[str, float] = {
    "multistep_tree": 0.50,
    "elementary_1e_2e": 0.25,
    "asymmetric_catalysis": 0.15,
    "biocatalysis_and_hard": 0.10,
}


@dataclass(frozen=True)
class HybridAnnealingSchedule:
    """Linearly anneals the 2e- mechanistic anchor weight over effective healthy waves."""

    anchor_start: float = 0.15
    anchor_end: float = 0.0
    start_wave: int = 0
    anneal_waves: int = 16

    def anchor_weight(self, effective_wave: int) -> float:
        if effective_wave <= self.start_wave:
            return float(self.anchor_start)
        if self.anneal_waves <= 0:
            return float(self.anchor_end)
        progress = min(1.0, (effective_wave - self.start_wave) / float(self.anneal_waves))
        value = self.anchor_start + progress * (self.anchor_end - self.anchor_start)
        return round(float(value), 6)


@dataclass
class FrontierControllerState:
    """Persistent run-local state for damped, decision-coupled Stage-2 control."""

    effective_anneal_wave: int = 0
    electron_mode: str = ElectronMode.UNIFIED_1E_2E.value
    domain_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_STAGE2_DOMAIN_WEIGHTS))
    last_deficit_fractions: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "FrontierControllerState":
        if not data:
            return cls()
        return cls(
            effective_anneal_wave=int(data.get("effective_anneal_wave", 0)),
            electron_mode=str(data.get("electron_mode", ElectronMode.UNIFIED_1E_2E.value)),
            domain_weights=dict(data.get("domain_weights") or DEFAULT_STAGE2_DOMAIN_WEIGHTS),
            last_deficit_fractions=dict(data.get("last_deficit_fractions") or {}),
        )


@dataclass(frozen=True)
class Stage2WaveDirective:
    """Structured wave directive bridging the Co-Evolution Agent and Stage-2 RL."""

    wave_index: int
    effective_anneal_wave: int
    electron_mode: ElectronMode
    anchor_weight: float
    domain_weights: Dict[str, float]
    deficit_report: FrontierDeficitReport
    delta_deficit: Dict[str, float] = field(default_factory=dict)
    acquisition_directives: Tuple[AcquisitionDirective, ...] = field(default_factory=tuple)


def _normalize_weights(weights: Mapping[str, float]) -> Dict[str, float]:
    total = sum(max(0.0, float(v)) for v in weights.values())
    if total <= 0.0:
        n = max(1, len(weights))
        return {k: round(1.0 / n, 6) for k in weights}
    return {k: round(max(0.0, float(v)) / total, 6) for k, v in weights.items()}


class Stage2CoEvolutionController:
    """Computes damped, decision-coupled Stage-2 directives from unsolved target deficits."""

    def __init__(
        self,
        *,
        base_domain_weights: Mapping[str, float] | None = None,
        annealing: HybridAnnealingSchedule | None = None,
        deficit_analyzer: FrontierDeficitAnalyzer | None = None,
        min_parsed_for_boost: int = 8,
        ema_alpha: float = 0.35,
        max_step_per_wave: float = 0.08,
        min_domain_weight: float = 0.05,
        max_domain_weight: float = 0.65,
    ) -> None:
        self.base_domain_weights: Dict[str, float] = _normalize_weights(
            base_domain_weights or DEFAULT_STAGE2_DOMAIN_WEIGHTS
        )
        self.annealing = annealing or HybridAnnealingSchedule()
        self.deficit_analyzer = deficit_analyzer or FrontierDeficitAnalyzer()
        self.min_parsed_for_boost = int(min_parsed_for_boost)
        self.ema_alpha = float(ema_alpha)
        self.max_step_per_wave = float(max_step_per_wave)
        self.min_domain_weight = float(min_domain_weight)
        self.max_domain_weight = float(max_domain_weight)

    def plan_wave(
        self,
        *,
        wave_index: int,
        unsolved_smiles: Iterable[str],
        homeostasis_decision: str = "CONTINUE",
        prev_state: Optional[FrontierControllerState] = None,
        grad_norm: float = 0.0,
    ) -> Stage2WaveDirective:
        report = self.deficit_analyzer.analyze(unsolved_smiles)
        state = prev_state or FrontierControllerState(
            effective_anneal_wave=max(0, int(wave_index)),
            electron_mode=ElectronMode.UNIFIED_1E_2E.value,
            domain_weights=dict(self.base_domain_weights),
        )

        cur_fracs = {k.value: round(v, 4) for k, v in report.category_fractions.items()}
        delta_deficit = {
            k: round(cur_fracs.get(k, 0.0) - float(state.last_deficit_fractions.get(k, 0.0)), 4)
            for k in cur_fracs
        }

        decision = str(homeostasis_decision or "CONTINUE").upper()
        prev_weights = {
            k: float(state.domain_weights.get(k, self.base_domain_weights[k]))
            for k in self.base_domain_weights
        }

        # Sticky/monotonic electron_mode: never silently downgrade UNIFIED_1E_2E -> POLAR_2E
        mode = ElectronMode(state.electron_mode)
        if any(d.recommended_electron_mode is ElectronMode.UNIFIED_1E_2E for d in report.directives):
            mode = ElectronMode.UNIFIED_1E_2E

        if decision == "ROLLBACK_AND_RELAX":
            # Freeze annealing & damp domain weights 50% back toward safe baseline
            eff_wave = int(state.effective_anneal_wave)
            blended = {
                k: 0.5 * prev_weights[k] + 0.5 * self.base_domain_weights[k]
                for k in self.base_domain_weights
            }
            new_weights = _normalize_weights(blended)
            active_directives: Tuple[AcquisitionDirective, ...] = ()
        else:
            # Advance annealing wave only when policy is healthy (grad_norm < 6.0)
            if prev_state is not None:
                eff_wave = int(state.effective_anneal_wave) + (1 if grad_norm < 6.0 else 0)
            else:
                eff_wave = max(0, int(wave_index))

            target_w = dict(self.base_domain_weights)
            active_directives = report.directives if report.parsed_count >= self.min_parsed_for_boost else ()
            for d in active_directives:
                dom = d.target_domain if d.target_domain in target_w else "biocatalysis_and_hard"
                target_w[dom] = target_w[dom] + d.sampling_boost
            target_w = _normalize_weights(target_w)

            # EMA smoothing + per-wave slew-rate limit + min/max clamps
            damped: Dict[str, float] = {}
            for k in self.base_domain_weights:
                ema_val = (1.0 - self.ema_alpha) * prev_weights[k] + self.ema_alpha * target_w[k]
                delta = max(-self.max_step_per_wave, min(self.max_step_per_wave, ema_val - prev_weights[k]))
                clamped = max(self.min_domain_weight, min(self.max_domain_weight, prev_weights[k] + delta))
                damped[k] = clamped
            new_weights = _normalize_weights(damped)

        # Mutate prev_state in place if caller passed one for persistence
        if prev_state is not None:
            prev_state.effective_anneal_wave = eff_wave
            prev_state.electron_mode = mode.value
            prev_state.domain_weights = dict(new_weights)
            prev_state.last_deficit_fractions = cur_fracs

        return Stage2WaveDirective(
            wave_index=int(wave_index),
            effective_anneal_wave=eff_wave,
            electron_mode=mode,
            anchor_weight=self.annealing.anchor_weight(eff_wave),
            domain_weights=new_weights,
            deficit_report=report,
            delta_deficit=delta_deficit,
            acquisition_directives=active_directives,
        )
