from __future__ import annotations
from typing import List

from iterator.base_iterator import BaseIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_step import PrunerStep
from pruner_utils import TabPFNContext


class RunnerIterator(BaseIterator):
    """
    Rerunn a pruning process with this runner
    Is started from runner json
    """
    def __init__(
        self,
        *,
        qt_abs: float,
        metric: str,
        average: str,
        pruner_factory_registry: PrunerFactoryRegistry,
        pruner_state_manager: PrunerStateManager,
        steps: List[PrunerStep],
    ) -> None:
        super().__init__(
            qt_abs=qt_abs, 
            metric=metric, 
            average=average,
            pruner_factory_registry=pruner_factory_registry,
            pruner_state_manager=pruner_state_manager)
        self.steps = steps

    def next(self, ctx: TabPFNContext):
        """
        Start next iterator step
        """
        if self.step_index >= len(self.steps):
            self.done = True
            return None
        
        step: PrunerStep = self.steps[self.step_index]
        self.step_index += 1
        
        pruner:BasePruner = self._factory.create(step.shortname)
        pruner.run_from_runner(step=step)

        if pruner.last_state is not None:
            self._set_state(ctx, pruner.last_state)

        self.last_step = step
        return pruner
