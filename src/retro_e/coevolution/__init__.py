"""Co-evolution engine and Frontier Deficit Analyzer for Retro-E-Plan."""
from .engine import (
    DEFAULT_STAGE2_DOMAIN_WEIGHTS,
    FrontierControllerState,
    HybridAnnealingSchedule,
    Stage2CoEvolutionController,
    Stage2WaveDirective,
)
from .frontier_deficit import (
    AcquisitionDirective,
    FrontierDeficitAnalyzer,
    FrontierDeficitReport,
    PhysicsDeficitCategory,
    classify_target_deficit,
)

__all__ = [
    "DEFAULT_STAGE2_DOMAIN_WEIGHTS",
    "AcquisitionDirective",
    "FrontierDeficitAnalyzer",
    "FrontierDeficitReport",
    "HybridAnnealingSchedule",
    "PhysicsDeficitCategory",
    "Stage2CoEvolutionController",
    "Stage2WaveDirective",
    "classify_target_deficit",
]
