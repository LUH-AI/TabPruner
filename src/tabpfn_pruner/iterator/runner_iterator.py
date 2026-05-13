from __future__ import annotations

import copy
from typing import List, Optional

from context.base_context import BaseContext
from iterator.base_iterator import BaseIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_step import PrunerStep


class RunnerIterator(BaseIterator):
    """
    Rerun a pruning process with this runner.
    Is started from runner json.
    """

    def __init__(
        self,
        *,
        qt_abs: float,
        pruner_factory_registry: PrunerFactoryRegistry,
        pruner_state_manager: PrunerStateManager,
        steps: List[PrunerStep],
    ) -> None:
        """Initialise the runner iterator with the ordered list of pruner steps to replay."""
        super().__init__(
            qt_abs=qt_abs,
            pruner_factory_registry=pruner_factory_registry,
            pruner_state_manager=pruner_state_manager,
        )
        self.steps = steps

    def next(self, ctx: BaseContext) -> Optional[BasePruner]:
        """Replay the next recorded pruner step and commit the result to the context, or return None when all steps are exhausted."""
        if self.step_index >= len(self.steps):
            self.done = True
            return None

        step: PrunerStep = self.steps[self.step_index]
        self.step_index += 1

        ctx.reset_working_to_base()

        pruner: BasePruner = self._factory.create(step.shortname)
        pruner.run_from_runner(step=step)

        ctx.commit()

        pruner.last_model = copy.deepcopy(ctx.model)
        pruner.last_pruning_state = copy.deepcopy(ctx.current_pruning_state)

        self.last_step = step
        return pruner