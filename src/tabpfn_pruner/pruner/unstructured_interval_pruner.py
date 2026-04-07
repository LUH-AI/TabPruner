from typing import List, Tuple, cast

import torch
import torch.nn as nn

from constants import PrunerName
from context.base_context import BaseContext, WeightView
from pruner.base_interval_pruner import BaseIntervalPruner
from pruner.explorer import Interval


class UnstructuredIntervalPruner(BaseIntervalPruner):
    """
    The unstructured interval pruner prunes intervals of active weights.
    """

    def __init__(self, *, ctx: BaseContext, qt_abs: float) -> None:
        super().__init__(
            name="UnstructuredIntervalPruner",
            shortname=PrunerName.UP_INT,
            ctx=ctx,
            qt_abs=qt_abs
        )

    @staticmethod
    def _interval_to_slice(num_active: int, start_pct: float, end_pct: float) -> Tuple[int, int]:
        """
        Convert an interval in percent into a slice on the active weight list.
        """
        k_start = int(num_active * (start_pct / 100.0))
        k_end = int(num_active * (end_pct / 100.0))

        k_start = max(0, min(num_active, k_start))
        k_end = max(0, min(num_active, k_end))

        return k_start, k_end

    def set_prunable_view(self) -> None:
        """
        Build one fixed weight view for the current root iteration.
        """
        assert self.run_seed is not None
        self._prunable_view = self.ctx.get_active_weights(seed=int(self.run_seed))

    def get_num_active(self) -> int:
        """
        Returns the number of currently active prunable weights
        in the fixed view of this root iteration.
        """
        weights = cast(WeightView, self._prunable_view)
        return int(weights.active_indices.numel())

    def apply_interval(self, interval: Interval) -> int:
        """
        Applies one interval on the fixed active weight view of this root iteration.
        The model state changes cumulatively, but the view stays fixed.
        """
        weights = cast(WeightView, self._prunable_view)

        active_indices = weights.active_indices
        params_to_prune = weights.params_to_prune
        numels_per_param = weights.numels_per_param

        if active_indices is None or active_indices.numel() == 0:
            return 0

        num_active = int(active_indices.numel())
        k_start, k_end = self._interval_to_slice(num_active, interval.start_pct, interval.end_pct)

        if k_end <= k_start:
            return 0

        selected_global = active_indices[k_start:k_end]
        if selected_global.numel() == 0:
            return 0

        selected_global = torch.unique(selected_global.to(dtype=torch.long).view(-1).cpu())
        if selected_global.numel() == 0:
            return 0

        if len(params_to_prune) != len(numels_per_param):
            raise ValueError("params_to_prune und numels_per_param müssen gleich lang sein.")

        pruned_new = 0
        offset = 0

        with torch.no_grad():
            for (module, name), numel in zip(params_to_prune, numels_per_param):
                numel = int(numel)
                if numel <= 0:
                    continue

                lo = offset
                hi = offset + numel

                selected_for_param = selected_global[(selected_global >= lo) & (selected_global < hi)]
                if selected_for_param.numel() == 0:
                    offset = hi
                    continue

                idx_local = (selected_for_param - lo).to(torch.long)

                weight = getattr(module, name)
                if not isinstance(weight, torch.Tensor):
                    offset = hi
                    continue

                flat_weight = weight.view(-1)
                idx_device = idx_local.to(device=weight.device)

                before_non_zero = (flat_weight.index_select(0, idx_device) != 0)
                pruned_new += int(before_non_zero.sum().item())

                flat_weight.index_fill_(0, idx_device, 0)

                offset = hi

        return int(pruned_new)