from __future__ import annotations

from typing import Optional, Sequence

from iterator.base_iterator import BaseIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_step import PrunerStep
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner_utils import PrunerUtils, TabPFNContext


class FixedStepsIterator(BaseIterator):
    def __init__(
        self,
        *,
        qt_abs: float,
        metric: str,
        average: str,
        pruner_state_manager: PrunerStateManager,
        pruner_factory_registry: PrunerFactoryRegistry,
        order: Sequence[str],
        prepruner: Optional[str] = None,
        cycle: bool = True,
        max_iterations: Optional[int] = None,
    ) -> None:
        super().__init__(
            qt_abs=qt_abs,
            metric=metric,
            average=average,
            pruner_state_manager=pruner_state_manager,
            pruner_factory_registry=pruner_factory_registry
        )

        self.order = [str(x).strip().upper() for x in order if str(x).strip()]
        self.prepruner = str(prepruner).strip().upper() if prepruner else None
        self.cycle = bool(cycle)
        self.max_iterations = max_iterations

        self._did_pre = False
        self._order_idx = 0
        self._iters_done = 0
        self._cycle_changed = False

    def _run_candidate(self, pruner: BasePruner) -> None:
        state = self.pruner_state_manager.get_state(pruner.shortname)
        pruner.pruner_state = state
        pruner.run()

    def _finish_cycle_or_restart(self) -> None:
        if not self.cycle:
            self.done = True
            return

        if not self._cycle_changed:
            self.done = True
            return

        self._order_idx = 0
        self._cycle_changed = False

    def next(self, ctx: TabPFNContext) -> Optional[BasePruner]:
        if self.done:
            return None

        if (not self._did_pre) and self.prepruner:
            self._did_pre = True
            p = self._factory.create(str(self.prepruner).strip().upper())

            self._run_candidate(p)

            idx = self._next_step_index()
            self.last_step = PrunerStep(step_index=idx, shortname=p.shortname)
            return p

        if not self.order:
            self.done = True
            return None

        if self.max_iterations is not None and self._iters_done >= self.max_iterations:
            self.done = True
            return None

        while not self.done:
            if self._order_idx >= len(self.order):
                self._finish_cycle_or_restart()
                if self.done:
                    return None

            short = self.order[self._order_idx]

            base_state = PrunerUtils.snapshot_state_dict(PrunerUtils.find_backbone_in_classifier(ctx.clf))
            base_nz = int(PrunerUtils.get_current_weights_active_abs(PrunerUtils.find_backbone_in_classifier(ctx.clf)))

            pruner: BasePruner = self._factory.create(str(short).strip().upper())
            self._run_candidate(pruner)

            snap = pruner.last_snapshot
            cand_nz = snap.weights_active_abs

            ok = (
                pruner.last_state is not None
                and snap is not None
                and float(snap.Q_val) >= self.qt_abs
                and cand_nz < int(base_nz)
            )

            if ok:
                self._restore_state(ctx, pruner.last_state)
                self._iters_done += 1
                self._cycle_changed = True

                idx = self._next_step_index()
                self.last_step = PrunerStep(step_index=idx, shortname=pruner.shortname)
                return pruner

            self._restore_state(ctx, base_state)
            self._order_idx += 1

            if self.max_iterations is not None and self._iters_done >= self.max_iterations:
                self.done = True
                return None

        return None
