from typing import List, Tuple, cast, Any

import torch

from constants import PrunerName
from context.base_context import ActiveMLPState, ActivePruningState, BaseContext, WeightView, PrunableView
from pruner.base_interval_pruner import BaseIntervalPruner
from pruner.explorer import Interval


class UnstructuredIntervalPruner(BaseIntervalPruner):
    def __init__(self, *, ctx: BaseContext, qt_abs: float) -> None:
        """Initialize the UnstructuredIntervalPruner with the given context and quality threshold."""
        super().__init__(
            name="UnstructuredIntervalPruner",
            shortname=PrunerName.UP_INT,
            ctx=ctx,
            qt_abs=qt_abs,
        )

    @staticmethod
    def _interval_to_slice(num_active: int, start_pct: float, end_pct: float) -> Tuple[int, int]:
        """Convert a percentage interval to clamped integer start/end indices into the active-weight array."""
        k_start = int(num_active * (start_pct / 100.0))
        k_end = int(num_active * (end_pct / 100.0))

        k_start = max(0, min(num_active, k_start))
        k_end = max(0, min(num_active, k_end))

        return k_start, k_end

    @staticmethod
    def _find_mlp_state(
        pruning_state: ActivePruningState,
        mlp_path: str,
    ) -> ActiveMLPState:
        """Find and return the ActiveMLPState matching the given MLP path, raising RuntimeError if not found."""
        for block_state in pruning_state.blocks:
            for mlp_state in block_state.mlps:
                if mlp_state.path == mlp_path:
                    return mlp_state

        raise RuntimeError(f"No ActiveMLPState found for path: {mlp_path}")

    def set_prunable_view(self) -> PrunableView:
        """Return a WeightView over all currently active (non-zero) weight elements, sorted by magnitude."""
        assert self.run_seed is not None
        return self.ctx.get_active_weights(seed=int(self.run_seed))

    def get_num_active(self, view: PrunableView) -> int:
        """Return the number of active (non-zero) weight elements in the given WeightView."""
        weight_view = cast(WeightView, view)
        return int(weight_view.active_indices.numel())

    def apply_interval(self, model: Any, view: PrunableView, interval: Interval) -> int:
        """Zero out the weight mask entries for active weights falling within the given percentage interval and return the count pruned."""
        if self.ctx.current_pruning_state is None:
            raise RuntimeError("working_state is not initialized.")

        weight_view = cast(WeightView, view)

        active_indices = weight_view.active_indices
        params_to_prune = weight_view.params_to_prune
        numels_per_param = weight_view.numels_per_param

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
            raise ValueError("params_to_prune and numels_per_param must have the same length.")

        pruned_new = 0
        offset = 0
        pruning_state = self.ctx.current_pruning_state

        for mlp_path, numel in zip(params_to_prune, numels_per_param):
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

            mlp_state = self._find_mlp_state(
                pruning_state=pruning_state,
                mlp_path=mlp_path,
            )

            mask = mlp_state.mask
            if not isinstance(mask, torch.Tensor):
                offset = hi
                continue

            flat_mask = mask.view(-1)
            before_active = (flat_mask.index_select(0, idx_local) != 0)
            pruned_new += int(before_active.sum().item())

            flat_mask.index_fill_(0, idx_local, 0)

            offset = hi

        return int(pruned_new)