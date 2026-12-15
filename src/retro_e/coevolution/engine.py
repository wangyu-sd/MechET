"""Unified Stage-2 Co-Evolution Controller for Retro-E-Plan.

Provides:
  1. Smooth hybrid anchor annealing (`lambda(wave): 0.15 -> 0.0`) so Stage-2
     naturally absorbs arrow-free endpoint-only RL (asymmetric catalysis, ORD,
     biocatalysis) and 1e- radical mechanisms without a separate "Stage-3".
  2. Wave-level curriculum reweighting driven by `FrontierDeficitAnalyzer`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Tuple

from ..chemistry.electron_substrate import ElectronMode
from .frontier_deficit import (
    AcquisitionDirective,
    FrontierDeficitAnalyzer,
    FrontierDeficitReport,
)


DEFAULT_STAGE2_DOMAIN_WEIGHTS: Dict[str, float] = {
    "multistep_tree": 0.50,
    "elementary_1e_2e": 0.20,
    "asymmetric_catalysis": 0.10,
    "ord_frontier": 0.10,
    "biocatalysis_and_hard": 0.10,
}


@dataclass(frozen=True)
class HybridAnnealingSchedule:
    """Linearly anneals the 2e- mechanistic anchor weight across Stage-2 waves."""

    anchor_start: float = 0.15
    anchor_end: float = 0.0
    start_wave: int = 0
    anneal_waves: int = 16

    def anchor_weight(self, wave_index: int) -> float:
        if wave_index <= self.start_wave:
            return float(self.anchor_start)
        if self.anneal_waves <= 0:
            return float(self.anchor_end)
        progress = min(1.0, (wave_index - self.start_wave) / float(self.anneal_waves))
        value = self.anchor_start + progress * (self.anchor_end - self.anchor_start)
        return round(float(value), 6)


@dataclass(frozen=True)
class Stage2WaveDirective:
    """Structured wave directive bridging the Co-Evolution Agent and Stage-2 RL."""

    wave_index: int
    electron_mode: ElectronMode
    anchor_weight: float
    domain_weights: Dict[str, float]
    deficit_report: FrontierDeficitReport
    acquisition_directives: Tuple[AcquisitionDirective, ...] = field(default_factory=tuple)


class Stage2CoEvolutionController:
    """Computes wave-level Stage-2 directives from unsolved target deficits."""

    def __init__(
        self,
        *,
        base_domain_weights: Mapping[str, float] | None = None,
        annealing: HybridAnnealingSchedule | None = None,
        deficit_analyzer: FrontierDeficitAnalyzer | None = None,
    ) -> None:
        self.base_domain_weights: Dict[str, float] = dict(
            base_domain_weights or DEFAULT_STAGE2_DOMAIN_WEIGHTS
        )
        self.annealing = annealing or HybridAnnealingSchedule()
        self.deficit_analyzer = deficit_analyzer or FrontierDeficitAnalyzer()

    def plan_wave(
        self,
        *,
        wave_index: int,
        unsolved_smiles: Iterable[str],
    ) -> Stage2WaveDirective:
        report = self.deficit_analyzer.analyze(unsolved_smiles)
        weights = dict(self.base_domain_weights)
        mode = ElectronMode.POLAR_2E

        for directive in report.directives:
            if directive.recommended_electron_mode is ElectronMode.UNIFIED_1E_2E:
                mode = ElectronMode.UNIFIED_1E_2E
            domain = directive.target_domain
            weights[domain] = weights.get(domain, 0.0) + directive.sampling_boost

        total = sum(max(0.0, v) for v in weights.values())
        if total > 0:
            weights = {k: round(max(0.0, v) / total, 6) for k, v in weights.items()}

        return Stage2WaveDirective(
            wave_index=int(wave_index),
            electron_mode=mode,
            anchor_weight=self.annealing.anchor_weight(wave_index),
            domain_weights=weights,
            deficit_report=report,
            acquisition_directives=report.directives,
        )
