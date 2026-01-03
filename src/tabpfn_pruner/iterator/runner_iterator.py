from __future__ import annotations
from typing import Dict, List, Optional

from iterator.base_iterator import BaseIterator
from pruner.pruner_step import PrunerStep
from pruner_utils import TabPFNContext


class RunnerIterator(BaseIterator):
    def __init__(
        self,
        *,
        qt_abs: float,
        metric: str,
        average: str,
        steps: List["PrunerStep"],
    ) -> None:
        super().__init__(qt_abs=qt_abs, metric=metric, average=average)
        self.steps = list(steps)
        self._i = 0

    def reset(self) -> None:
        super().reset()
        self._i = 0

    def next(self, ctx: TabPFNContext):
        if self._i >= len(self.steps):
            self.done = True
            return None

        step = self.steps[self._i]
        self._i += 1

        pruner = self._make(step.shortname)
        pruner.run_from_runner(ctx=ctx, metric=self.metric, average=self.average, step=step)

        if pruner.last_state is not None:
            self._restore_state(ctx, pruner.last_state)

        self.last_step = step
        return pruner
