from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class PrunerStep:
    step_index: int
    shortname: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": int(self.step_index),
            "shortname": str(self.shortname),
        }


@dataclass
class IntervalPrunerStep(PrunerStep):
    seed: int
    intervals: List[str] = field(default_factory=list)
    num_intervals_hint: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "seed": int(self.seed),
            "intervals": list(self.intervals),
        })
        if self.num_intervals_hint is not None:
            d["num_intervals_hint"] = int(self.num_intervals_hint)
        return d


@dataclass
class TransformerBlockPrunerStep(PrunerStep):
    removed_indices: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "removed_indices": [int(x) for x in self.removed_indices],
        })
        return d
