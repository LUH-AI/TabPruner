from typing import Tuple, cast, Any

import torch

from constants import PrunerName
from context.base_context import ActiveMLPState, ActivePruningState, BaseContext, StructView, PrunableView
from pruner.base_interval_pruner import BaseIntervalPruner
from pruner.explorer import Interval


class StructuredIntervalPruner(BaseIntervalPruner):
    def __init__(self, *, ctx: BaseContext, qt_abs: float) -> None:
        """Initialize the StructuredIntervalPruner with the given context and quality threshold."""
        super().__init__(
            name="StructuredIntervalPruner",
            shortname=PrunerName.SP_INT,
            ctx=ctx,
            qt_abs=qt_abs,
        )

    @staticmethod
    def _interval_to_slice(num_active: int, start_pct: float, end_pct: float) -> Tuple[int, int]:
        """Convert a percentage interval to clamped integer start/end indices into the active-struct array."""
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
        """Return a StructView over all currently active output rows across prunable MLP modules."""
        assert self.run_seed is not None
        return self.ctx.get_active_structs(seed=int(self.run_seed))

    def get_num_active(self, view: PrunableView) -> int:
        """Return the number of active output-row structs in the given StructView."""
        struct_view = cast(StructView, view)
        return int(len(struct_view.active_structs))

    def apply_interval(self, model: Any, view: PrunableView, interval: Interval) -> int:
        """Zero out entire output rows in the mask for active structs falling within the given percentage interval and return the count pruned."""
        if self.ctx.current_pruning_state is None:
            raise RuntimeError("working_state is not initialized.")

        struct_view = cast(StructView, view)
        active_structs = struct_view.active_structs

        if not active_structs:
            return 0

        num_active = len(active_structs)
        k_start, k_end = self._interval_to_slice(num_active, interval.start_pct, interval.end_pct)

        if k_end <= k_start:
            return 0

        selected_structs = active_structs[k_start:k_end]
        if not selected_structs:
            return 0

        rows_by_path: dict[str, set[int]] = {}

        for mlp_path, row_idx in selected_structs:
            rows_by_path.setdefault(mlp_path, set()).add(int(row_idx))

        if not rows_by_path:
            return 0

        pruned_rows_new = 0
        pruning_state = self.ctx.current_pruning_state

        for mlp_path, rows_set in rows_by_path.items():
            if not rows_set:
                continue

            mlp_state = self._find_mlp_state(
                pruning_state=pruning_state,
                mlp_path=mlp_path,
            )

            mask = mlp_state.mask
            if not isinstance(mask, torch.Tensor):
                continue

            rows = sorted(rows_set)
            rows_t = torch.tensor(rows, dtype=torch.long, device=mask.device)

            row_was_active = (mask.index_select(0, rows_t).reshape(len(rows), -1) != 0).any(dim=1)
            pruned_rows_new += int(row_was_active.sum().item())

            mask.index_fill_(0, rows_t, 0)

        return int(pruned_rows_new)