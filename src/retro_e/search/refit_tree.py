"""Clean ReFIT Open-System AND-OR Tree & Triple-Gate (JEPA x Macro x E-Critic) abstractions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..chemistry import ElectronMode, ElectronTransfer, ImportAction


@dataclass(frozen=True)
class TripleGateScore:
    """Unified neuro-symbolic triple gate: Electronic (JEPA) x Macro x Symbolic E-Critic."""

    jepa_gate: float
    macro_gate: float
    ecritic_pass: bool
    chemo_penalty: float = 0.0

    @property
    def combined_feasibility(self) -> float:
        base = max(0.0, min(1.0, self.jepa_gate)) * max(0.0, min(1.0, self.macro_gate))
        if not self.ecritic_pass:
            return base * max(0.0, 1.0 - self.chemo_penalty)
        return base


@dataclass
class ReFITNode:
    """One node in a hierarchical open-system ReFIT synthesis tree."""

    node_id: str
    smiles: str
    depth: int
    node_kind: Literal["OR_MOLECULE", "AND_REACTION"] = "OR_MOLECULE"
    electron_mode: ElectronMode = ElectronMode.UNIFIED_1E_2E
    imports: list[ImportAction] = field(default_factory=list)
    transfers: list[ElectronTransfer] = field(default_factory=list)
    gate: TripleGateScore | None = None
    in_stock: bool = False
    children: list["ReFITNode"] = field(default_factory=list)


@dataclass(frozen=True)
class ReFITTreeSummary:
    """Compact structural summary of a completed or partial ReFIT search tree."""

    solved: bool
    n_macro_steps: int
    n_elementary_transfers: int
    n_1e_transfers: int
    n_2e_transfers: int
    n_imports: int
    is_convergent: bool
    clean_subtrees: int
