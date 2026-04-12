from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from context.base_context import ActivePruningState, BaseContext, ModelSnapshot
from pruner.pruner_state import PrunerState
from pruner.pruner_step import PrunerStep


class BasePruner(ABC):
    """
    The base pruner for every pruner
    Can be used as parent class for other pruner the enable easy handling in iterators 
    """
    def __init__(
        self,
        name: str,
        shortname: str,
        *,
        ctx: BaseContext,
        qt_abs: float,
    ) -> None:
        self.name = name
        self.shortname = shortname

        self.ctx: BaseContext = ctx
        self.qt_abs: float = qt_abs

        self._backbone: Any = None

        self.last_model: Optional[Any] = None
        self.last_pruning_state: Optional[ActivePruningState] = None
        self.last_snapshot: Optional[ModelSnapshot] = None
        self.pruner_state: PrunerState = None

    def _set_last(
        self,
        *,
        model: Optional[Any] = None,
        pruning_state: Optional[ActivePruningState] = None,
        snapshot: Optional[ModelSnapshot],
    ) -> None:
        self.last_model = model
        self.last_pruning_state = pruning_state
        self.last_snapshot = snapshot

        if snapshot is not None:
            snapshot.print(log_label=self.shortname)

    @abstractmethod
    def run(self) -> "BasePruner":
        """
        Applie the pruner to the tabpfn
        """
        raise NotImplementedError

    @abstractmethod
    def run_from_runner(
        self,
        step: PrunerStep,
    ) -> "BasePruner":
        """
        Applie the pruner to the tabpfn from runner json
        """
        raise NotImplementedError
    
    @abstractmethod
    def get_pruner_step(self, step_index: int) -> PrunerStep:
        """
        Return the pruning step. Used for reconstructing
        """
        raise NotImplementedError
        