from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from context.base_context import ActivePruningState, BaseContext, ModelSnapshot
from pruner.pruner_state import PrunerState
from pruner.pruner_step import PrunerStep


class BasePruner(ABC):
    """
    The base pruner for every pruner.
    Can be used as parent class for other pruners to enable easy handling in iterators.
    """
    def __init__(
        self,
        name: str,
        shortname: str,
        *,
        ctx: BaseContext,
        qt_abs: float,
    ) -> None:
        """Initialize the pruner with its name, context, quality threshold, and empty last-result fields."""
        self.name = name
        self.shortname = shortname

        self.ctx: BaseContext = ctx
        self.qt_abs: float = qt_abs

        self.last_model: Optional[Any] = None
        self.last_pruning_state: Optional[ActivePruningState] = None
        self.last_snapshot: Optional[ModelSnapshot] = None
        self.pruner_state: Optional[PrunerState] = None

    def _set_last(
        self,
        *,
        model: Optional[Any] = None,
        pruning_state: Optional[ActivePruningState] = None,
        snapshot: Optional[ModelSnapshot],
    ) -> None:
        """Store the model, pruning state, and snapshot from the most recent pruner run and print the snapshot summary."""
        self.last_model = model
        self.last_pruning_state = pruning_state
        self.last_snapshot = snapshot

        if snapshot is not None:
            snapshot.print(log_label=self.shortname)

    @abstractmethod
    def run(self) -> "BasePruner":
        raise NotImplementedError

    @abstractmethod
    def run_from_runner(
        self,
        step: PrunerStep,
    ) -> "BasePruner":
        raise NotImplementedError

    @abstractmethod
    def get_pruner_step(self, step_index: int) -> PrunerStep:
        raise NotImplementedError
    
    def get_step_increment(self) -> int:
        """Return the number of pipeline steps this pruner contributes (default is 1)."""
        return 1

    def clear_model(self):
        """Release references to the stored model and pruning state to free memory."""
        self.last_model = None
        self.last_pruning_state = None