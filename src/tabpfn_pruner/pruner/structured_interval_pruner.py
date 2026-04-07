from typing import Tuple, cast

import torch
import torch.nn as nn

from constants import PrunerName
from context.base_context import BaseContext, StructView
from pruner.base_interval_pruner import BaseIntervalPruner
from pruner.explorer import Interval


class StructuredIntervalPruner(BaseIntervalPruner):
    """
    The structured interval pruner prunes intervals of active structures.
    """

    def __init__(self, *, ctx: BaseContext, qt_abs: float) -> None:
        super().__init__(
            name="StructuredIntervalPruner",
            shortname=PrunerName.SP_INT,
            ctx=ctx,
            qt_abs=qt_abs,
        )

    @staticmethod
    def _interval_to_slice(num_active: int, start_pct: float, end_pct: float) -> Tuple[int, int]:
        k_start = int(num_active * (start_pct / 100.0))
        k_end = int(num_active * (end_pct / 100.0))

        k_start = max(0, min(num_active, k_start))
        k_end = max(0, min(num_active, k_end))

        return k_start, k_end

    def set_prunable_view(self) -> None:
        assert self.run_seed is not None
        self._prunable_view = self.ctx.get_active_structs(seed=int(self.run_seed))

    def get_num_active(self) -> int:
        view = cast(StructView, self._prunable_view)
        return int(len(view.active_structs))

    def apply_interval(self, interval: Interval) -> int:
        view = cast(StructView, self._prunable_view)
        active_structs = view.active_structs

        if not active_structs:
            return 0

        num_active = len(active_structs)
        k_start, k_end = self._interval_to_slice(num_active, interval.start_pct, interval.end_pct)

        if k_end <= k_start:
            return 0

        selected_structs = active_structs[k_start:k_end]
        if not selected_structs:
            return 0

        rows_by_module: dict[nn.Linear, set[int]] = {}

        for module, row_idx in selected_structs:
            if not isinstance(module, nn.Linear):
                continue
            rows_by_module.setdefault(module, set()).add(int(row_idx))

        if not rows_by_module:
            return 0

        pruned_rows_new = 0

        with torch.no_grad():
            for module, rows_set in rows_by_module.items():
                if not rows_set:
                    continue

                rows = sorted(rows_set)
                rows_t = torch.tensor(rows, device=module.weight.device, dtype=torch.long)

                weight = module.weight
                row_was_active = (weight.index_select(0, rows_t).reshape(len(rows), -1) != 0).any(dim=1)

                if module.bias is not None:
                    row_was_active = row_was_active | (module.bias.index_select(0, rows_t) != 0)

                pruned_rows_new += int(row_was_active.sum().item())

                module.weight.index_fill_(0, rows_t, 0)

                if module.bias is not None:
                    module.bias.index_fill_(0, rows_t, 0)

        return int(pruned_rows_new)