"""Retro-E-Plan: Unified Open-System Electron-Flow Retrosynthesis & Co-Evolution Package.

Cleanly separated from the frozen ICML submission package (`mechet/`):
  - `retro_e.chemistry`: Unified 2e- polar + 1e- radical/homolysis conservation substrate & open-system event space
  - `retro_e.search`: ReFIT AND-OR tree search, Triple-Gate pruning & branch credit propagation
  - `retro_e.rewards`: Pure endpoint-only verifiable rewards (topology, chiral R/S, open-shell xTB --uhf) & unified router
  - `retro_e.coevolution`: Self-evolving Red-Queen engine & Unsolved Frontier Deficit autonomous expansion drive
  - `retro_e.data`: Unified Stage-2 multi-domain curriculum mixer (2e-/1e-/asymmetric/ORD/biocatalysis)
"""
from __future__ import annotations

__version__ = "2.0.0"

from .chemistry import (
    ConservationReport,
    ElectronMode,
    ElectronTransfer,
    ImportAction,
    UnifiedMoveInventory,
    verify_electron_conservation,
)
from .coevolution import (
    FrontierDeficitAnalyzer,
    FrontierDeficitReport,
    HybridAnnealingSchedule,
    Stage2CoEvolutionController,
)
from .data import (
    FrontierCorpusLoader,
    FrontierDomain,
    Stage2CurriculumMixer,
    Stage2Record,
)
from .rewards import EndpointOutcomeReward, Stage2TaskType, TaskRewardRouter

__all__ = [
    "__version__",
    "ConservationReport",
    "ElectronMode",
    "ElectronTransfer",
    "EndpointOutcomeReward",
    "FrontierCorpusLoader",
    "FrontierDeficitAnalyzer",
    "FrontierDeficitReport",
    "FrontierDomain",
    "HybridAnnealingSchedule",
    "ImportAction",
    "Stage2CoEvolutionController",
    "Stage2CurriculumMixer",
    "Stage2Record",
    "Stage2TaskType",
    "TaskRewardRouter",
    "UnifiedMoveInventory",
    "verify_electron_conservation",
]
