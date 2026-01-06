from __future__ import annotations
from typing import Callable, Dict, Set

from pruner.base_pruner import BasePruner
from pruner.structured_interval_pruner import StructuredIntervalPruner
from pruner.transformer_block_pruner import TransformerBlockPruner
from pruner.unstructured_interval_pruner import UnstructuredIntervalPruner
from pruner_utils import TabPFNContext


FactoryFn = Callable[[], BasePruner]


class PrunerFactoryRegistry:
    def __init__(self, *, ctx: TabPFNContext, qt_abs: float, metric: str, average: str) -> None:
        self.ctx = ctx
        self.qt_abs = float(qt_abs)
        self.metric = str(metric)
        self.average = str(average)

        self.factories: Dict[str, FactoryFn] = {
            "UP": lambda: UnstructuredIntervalPruner(ctx=self.ctx, qt_abs=self.qt_abs, metric=self.metric, average=self.average),
            "SP": lambda: StructuredIntervalPruner(ctx=self.ctx, qt_abs=self.qt_abs, metric=self.metric, average=self.average),
            "TBP": lambda: TransformerBlockPruner(ctx=self.ctx, qt_abs=self.qt_abs, metric=self.metric, average=self.average),
        }
        self._issued_ids: Set[int] = set()

    def create(self, shortname: str) -> BasePruner:
        key = str(shortname).strip().upper()
        if key not in self.factories:
            raise KeyError(f"Unbekannter Pruner: {shortname}")

        p = self.factories[key]()
        pid = id(p)

        if pid in self._issued_ids:
            raise RuntimeError(
                f"Factory für {key} hat denselben Pruner erneut geliefert. "
                "Factories müssen immer neue Instanzen erzeugen."
            )

        if getattr(p, "last_state", None) is not None or getattr(p, "explorer", None) is not None:
            raise RuntimeError(
                f"Factory für {key} hat keinen frischen Pruner geliefert "
                "(last_state/explorer bereits gesetzt)."
            )

        self._issued_ids.add(pid)
        return p
