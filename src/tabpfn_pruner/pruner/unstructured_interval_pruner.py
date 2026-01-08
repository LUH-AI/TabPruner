from dataclasses import dataclass
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from pruner.base_interval_pruner import BaseIntervalPruner
from pruner_utils import PrunerUtils, TabPFNContext


@dataclass
class UnstructuredActiveCtx:
    params_to_prune: List[Tuple[nn.Module, str]]
    numels_per_param: List[int]
    active_indices: torch.Tensor


class UnstructuredIntervalPruner(BaseIntervalPruner):
    def __init__(self, *, ctx: TabPFNContext, qt_abs: float, metric: str, average: str) -> None:
        super().__init__(
            name="UnstructuredIntervalPruner",
            shortname="UP",
            log_label="[UP-INT]",
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
        )

    def _collect_active(self, backbone: nn.Module) -> UnstructuredActiveCtx:
        params_to_prune = PrunerUtils.collect_prunable_params(backbone)
        active_indices, numels_per_param = PrunerUtils.build_active_global_indices_for_prunable_params(params_to_prune)
        return UnstructuredActiveCtx(params_to_prune, numels_per_param, active_indices)

    def _num_active(self, active_ctx: UnstructuredActiveCtx) -> int:
        return int(active_ctx.active_indices.numel())

    def _apply_candidate(self, active_ctx: UnstructuredActiveCtx, candidate_mask: torch.Tensor) -> int:
        if candidate_mask.numel() == 0:
            return 0

        sel = candidate_mask.nonzero(as_tuple=False).view(-1).to(torch.long)
        if sel.numel() == 0:
            return 0

        if active_ctx.active_indices is None or active_ctx.active_indices.numel() == 0:
            return 0

        global_indices = active_ctx.active_indices[sel]

        if global_indices.numel() == 0:
            return 0

        global_indices = torch.unique(global_indices.to(dtype=torch.long).view(-1).cpu())
        if global_indices.numel() == 0:
            return 0

        params_to_prune = active_ctx.params_to_prune
        numels_per_param = active_ctx.numels_per_param

        if len(params_to_prune) != len(numels_per_param):
            raise ValueError("params_to_prune und numels_per_param müssen gleich lang sein.")

        pruned_new = 0
        offset = 0

        with torch.no_grad():
            for (module, name), n in zip(params_to_prune, numels_per_param):
                n = int(n)
                if n <= 0:
                    continue

                lo, hi = offset, offset + n

                sel_g = global_indices[(global_indices >= lo) & (global_indices < hi)]
                if sel_g.numel() == 0:
                    offset = hi
                    continue

                idx_local = (sel_g - lo).to(torch.long)

                W: torch.Tensor = getattr(module, name)
                flat_w = W.view(-1)

                idx_dev = idx_local.to(device=W.device)

                before_nz = (flat_w.index_select(0, idx_dev) != 0)
                pruned_new += int(before_nz.sum().item())

                flat_w.index_fill_(0, idx_dev, 0)

                offset = hi

        return int(pruned_new)