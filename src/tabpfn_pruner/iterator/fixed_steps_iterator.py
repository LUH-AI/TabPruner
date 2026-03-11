from __future__ import annotations

from typing import Optional, Sequence

from iterator.base_iterator import BaseIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_step import PrunerStep
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner_utils import PrunerUtils, TabPFNContext


class FixedStepsIterator(BaseIterator):
    """
    This iterator is repeatedly conducting the same pruner until no further pruning is possible.
    After that, the next pruner starts in the list.
    This repeats unti no pruner of the list can prune anymore.
    This list can cycle
    """
    def __init__(
        self,
        *,
        qt_abs: float,
        metric: str,
        average: str,
        pruner_state_manager: PrunerStateManager,
        pruner_factory_registry: PrunerFactoryRegistry,
        order: Sequence[str],
        cycle: bool = True,
        max_iterations: Optional[int] = None,
    ) -> None:
        super().__init__(
            qt_abs=qt_abs,
            metric=metric,
            average=average,
            pruner_state_manager=pruner_state_manager,
            pruner_factory_registry=pruner_factory_registry,
        )

        self.order = order
        self.cycle = cycle
        self.max_iterations = max_iterations

        self._order_idx = 0
        self._cycle_changed = False

    def _restart_or_finish_cycle(self) -> bool:
        if (not self.cycle) or (not self._cycle_changed):
            self.done = True
            return False
        self._order_idx = 0
        self._cycle_changed = False
        return True

    def next(self, ctx: TabPFNContext) -> Optional[BasePruner]:
        """
        Start the pruning process
        """
        if self.done or not self.order:
            self.done = True
            return None

        if self.max_iterations is not None and self.step_index >= self.max_iterations:
            self.done = True
            return None

        backbone = PrunerUtils.find_backbone_in_classifier(ctx.clf)

        while True:
            if self._order_idx >= len(self.order):
                if not self._restart_or_finish_cycle():
                    return None

            short = self.order[self._order_idx]

            base_state = PrunerUtils.snapshot_state_dict(backbone)
            base_nz = PrunerUtils.get_current_weights_active_abs(backbone)

            pruner: BasePruner = self._factory.create(short)
            pruner.pruner_state = self.pruner_state_manager.get_state(pruner.shortname)
            pruner.run()

            snap = pruner.last_snapshot
            if pruner.last_state is None or snap is None:
                backbone.load_state_dict(base_state)
                self._order_idx += 1
                continue

            cand_nz = int(snap.weights_active_abs)
            if snap.Q_val < self.qt_abs or cand_nz >= base_nz:
                backbone.load_state_dict(base_state)
                self._order_idx += 1
                continue

            # accept
            backbone.load_state_dict(pruner.last_state)
            self._cycle_changed = True

            self.step_index += 1
            self.last_step = PrunerStep(step_index=self.step_index, shortname=pruner.shortname)

            if self.max_iterations is not None and self.step_index >= self.max_iterations:
                self.done = True

            return pruner