"""Training example construction and normalized artifact loading."""

from .examples import (
    BranchTrainingExample,
    FutureExample,
    MultiHorizonWindow,
    branch_to_training_example,
    build_future_examples,
    build_multi_horizon_windows,
)
from .normalized import NormalizedSplit, load_normalized_split

__all__ = [
    "FutureExample",
    "MultiHorizonWindow",
    "BranchTrainingExample",
    "build_future_examples",
    "build_multi_horizon_windows",
    "branch_to_training_example",
    "NormalizedSplit",
    "load_normalized_split",
]

from .indexed_normalized import (
    IndexedNormalizedSplit,
    build_normalized_index,
)

__all__.extend([
    "IndexedNormalizedSplit",
    "build_normalized_index",
])
