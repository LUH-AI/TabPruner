from __future__ import annotations

from typing import Optional

from context.base_context import BaseContext
from pruner.base_pruner import BasePruner
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner.pruner_step import PrunerStep


class BaseIterator:
    """
    The base iterator can be used as parent iterator for different kind of iterators.
    """
    def __init__(
        self,
        *,
        qt_abs: float,
        pruner_state_manager: PrunerStateManager,
        pruner_factory_registry: PrunerFactoryRegistry,
    ) -> None:
        """Initialise shared iterator state including the quality threshold, factory, state manager, and step counter."""
        self.qt_abs = float(qt_abs)

        self._factory = pruner_factory_registry
        self.pruner_state_manager = pruner_state_manager

        self.step_index: int = 0
        self.done: bool = False
        self.last_step: Optional["PrunerStep"] = None

    def next(self, ctx: BaseContext) -> Optional["BasePruner"]:
        """Return the next pruner to run, or None when the iterator is exhausted."""
        raise NotImplementedError