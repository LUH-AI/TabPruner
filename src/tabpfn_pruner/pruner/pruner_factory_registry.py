from __future__ import annotations
from typing import Callable, Dict

from constants import PrunerName
from context.base_context import BaseContext
from pruner.base_pruner import BasePruner
from pruner.structured_interval_pruner import StructuredIntervalPruner
from pruner.transformer_block_pruner import TransformerBlockPruner
from pruner.unstructured_interval_pruner import UnstructuredIntervalPruner


FactoryFn = Callable[[], BasePruner]


class PrunerFactoryRegistry:
    """
    Factory to create new pruners
    """
    def __init__(self, *, ctx: BaseContext, qt_abs: float) -> None:
        """Register factory lambdas for all known pruner shortnames using the supplied context and quality threshold."""
        self.ctx = ctx
        self.qt_abs = float(qt_abs)

        self.factories: Dict[str, FactoryFn] = {
            PrunerName.UP_INT: lambda: UnstructuredIntervalPruner(ctx=self.ctx, qt_abs=self.qt_abs),
            PrunerName.SP_INT: lambda: StructuredIntervalPruner(ctx=self.ctx, qt_abs=self.qt_abs),
            PrunerName.TBP: lambda: TransformerBlockPruner(ctx=self.ctx, qt_abs=self.qt_abs),
        }

    def create(self, shortname: str) -> BasePruner:
        """Instantiate and return a new pruner for the given shortname, raising KeyError if it is unknown."""
        key = str(shortname).strip().upper()
        if key not in self.factories:
            raise KeyError(f"Unknown pruner: {shortname}")

        return self.factories[key]()