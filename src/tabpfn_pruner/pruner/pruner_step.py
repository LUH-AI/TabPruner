from __future__ import annotations
from dataclasses import dataclass, field
from typing import List


@dataclass
class PrunerStep:
    """
    Contains information for reuse in runner json
    """
    step_index: int
    shortname: str


@dataclass
class IntervalPrunerStep(PrunerStep):
    """
    Contains information for reuse in runner json for interval pruners
    """
    seed: int
    intervals: List[str] = field(default_factory=list)


@dataclass
class TransformerBlockPrunerStep(PrunerStep):
    """
    Contains information for reuse in runner json for transformer block pruners
    """
    removed_indices: List[int] = field(default_factory=list)
