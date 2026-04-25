"""
Baseline methods for comparison against RLM.

Each baseline implements the same interface (BaseBaseline.run) so they
can be benchmarked side-by-side with RLM on the same datasets.
"""

from .base_baseline import BaseBaseline
from .vanilla import VanillaBaseline
from .compaction import CompactionBaseline
from .react import ReActBaseline

__all__ = [
    "BaseBaseline",
    "VanillaBaseline",
    "CompactionBaseline",
    "ReActBaseline",
]
