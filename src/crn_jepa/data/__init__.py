"""Dataset adapter contracts and normalized training records."""

from .base import SourceAdapter, SourceBundle
from .records import (
    BranchLabel,
    CounterfactualBranch,
    MechanismSegment,
    TrajectoryRecord,
)

__all__ = [
    "SourceAdapter",
    "SourceBundle",
    "BranchLabel",
    "CounterfactualBranch",
    "MechanismSegment",
    "TrajectoryRecord",
]
