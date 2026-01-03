from __future__ import annotations

from typing import Optional, Tuple

import torch.nn as nn

from pruner.base_pruner import BasePruner
from pruner.pruner_state import PrunerState
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner.pruner_step import PrunerStep
from pruner_utils import PrunerUtils, TabPFNContext


class BaseIterator:
    def __init__(
        self,
        *,
        qt_abs: float,
        metric: str,
        average: str,
        pruner_state_manager: PrunerStateManager,
        pruner_factory_registry: PrunerFactoryRegistry
    ) -> None:
        self.qt_abs = float(qt_abs)
        self.metric = str(metric)
        self.average = str(average)

        self._factory = pruner_factory_registry
        self.pruner_state_manager = pruner_state_manager

        self.step_index: int = 0
        self.done: bool = False
        self.last_step: Optional["PrunerStep"] = None

    def _make(self, shortname: str, ctx: TabPFNContext) -> BasePruner:
        return self._factory.create(str(shortname).strip().upper())

    def _backbone(self, ctx: TabPFNContext) -> nn.Module:
        return PrunerUtils.find_backbone_in_classifier(ctx.clf)

    def _snapshot_state(self, ctx: TabPFNContext) -> dict:
        return PrunerUtils.snapshot_state_dict(self._backbone(ctx))

    def _restore_state(self, ctx: TabPFNContext, state: dict) -> None:
        self._backbone(ctx).load_state_dict(state)

    def _nonzero_now(self, ctx: TabPFNContext) -> int:
        return int(PrunerUtils.count_nonzero_params(self._backbone(ctx)))

    def _eval_Q(self, ctx: TabPFNContext) -> Tuple[float, float]:
        return PrunerUtils.evaluate_Q(ctx, self.metric, self.average)

    def _next_step_index(self) -> int:
        self.step_index += 1
        return self.step_index

    def reset(self) -> None:
        self.step_index = 0
        self.done = False
        self.last_step = None

    def next(self, ctx: TabPFNContext) -> Optional["BasePruner"]:
        raise NotImplementedError
