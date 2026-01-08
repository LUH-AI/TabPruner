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

    def _restore_state(self, ctx: TabPFNContext, state: dict) -> None:
        PrunerUtils.find_backbone_in_classifier(ctx.clf).load_state_dict(state)

    def _next_step_index(self) -> int:
        self.step_index += 1
        return self.step_index

    def next(self, ctx: TabPFNContext) -> Optional["BasePruner"]:
        raise NotImplementedError
