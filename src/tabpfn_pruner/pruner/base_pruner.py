from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from pruner.pruner_state import PrunerState
from pruner_utils import ModelSnapshot, TabPFNContext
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
        log_label: str,
        *,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
    ) -> None:
        self.name = name
        self.shortname = shortname
        self.log_lable = log_label

        self.ctx: TabPFNContext = ctx
        self.qt_abs: float = qt_abs
        self.metric: str = metric
        self.average: str = average

        self._backbone: Any = None

        self.last_state: Optional[dict] = None
        self.last_snapshot: Optional[ModelSnapshot] = None
        self.last_label: Optional[str] = None
        self.pruner_state: PrunerState = None

    def _set_last(
        self,
        *,
        state: Optional[dict],
        snapshot: Optional[ModelSnapshot],
        label: Optional[str] = None,
    ) -> None:
        self.last_state = state
        self.last_snapshot = snapshot
        self.last_label = label

        if snapshot is not None:
            snapshot.print(
                log_label=str(self.log_lable),
                tag=label or str(self.shortname),
            )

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
        