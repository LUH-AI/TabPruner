from __future__ import annotations

import copy
from typing import Optional, Sequence

from context.base_context import BaseContext, ModelSnapshot
from iterator.base_iterator import BaseIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_state import PrunerIntervalState, PrunerState
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_step import PrunerStep
from pruner.pruner_factory_registry import PrunerFactoryRegistry


class FixedStepsIterator(BaseIterator):
    """
    This iterator is repeatedly conducting the same pruner until no further pruning is possible.
    After that, the next pruner starts in the list.
    """

    def __init__(
        self,
        *,
        qt_abs: float,
        pruner_state_manager: PrunerStateManager,
        pruner_factory_registry: PrunerFactoryRegistry,
        order: Sequence[str],
        cycle: bool = True,
        max_iterations: Optional[int] = None,
    ) -> None:
        """Initialise the iterator with a pruner order, optional cycling, and an optional maximum step count."""
        super().__init__(
            qt_abs=qt_abs,
            pruner_state_manager=pruner_state_manager,
            pruner_factory_registry=pruner_factory_registry,
        )

        self.order = order
        self.cycle = cycle
        self.max_iterations = max_iterations

        self._order_idx = 0
        self._cycle_changed = False

    def _restart_or_finish_cycle(self) -> bool:
        """Reset the order index for another cycle if cycling is enabled and progress was made, otherwise mark done."""
        if (not self.cycle) or (not self._cycle_changed):
            self.done = True
            return False

        self._order_idx = 0
        self._cycle_changed = False
        return True

    def next(self, ctx: BaseContext) -> Optional[BasePruner]:
        """Run the next pruner in the fixed order, cycling through until no further pruning is possible."""
        if self.done or not self.order:
            self.done = True
            return None

        if self.max_iterations is not None and self.step_index >= self.max_iterations:
            self.done = True
            return None

        while True:
            if self._order_idx >= len(self.order):
                if not self._restart_or_finish_cycle():
                    return None

            short = self.order[self._order_idx]

            ctx.reset_working_to_base()
            base_nz = int(ctx.get_current_weights_active_abs(model=ctx.model))

            pruner: BasePruner = self._factory.create(short)
            state: PrunerState = self.pruner_state_manager.get_state(pruner.shortname)

            if isinstance(state, PrunerIntervalState) and state.done:
                self.done = True
                return None

            pruner.pruner_state = state
            pruner.run()

            snap: Optional[ModelSnapshot] = pruner.last_snapshot

            if snap is None:
                self._order_idx += 1
                continue

            cand_nz = int(snap.weights_active_abs)

            if not ctx.satisfy_qt(float(snap.Q_val), self.qt_abs):
                self._order_idx += 1
                continue

            if cand_nz >= base_nz:
                self._order_idx += 1
                continue

            ctx.commit()

            pruner.last_model = copy.deepcopy(ctx.model)
            pruner.last_pruning_state = copy.deepcopy(ctx.current_pruning_state)

            self._cycle_changed = True

            self.step_index += 1
            self.last_step = PrunerStep(
                step_index=self.step_index,
                shortname=pruner.shortname,
            )

            if self.max_iterations is not None and self.step_index >= self.max_iterations:
                self.done = True

            return pruner