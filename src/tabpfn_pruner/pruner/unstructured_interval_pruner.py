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

    def _apply_candidate(self, backbone: nn.Module, active_ctx: UnstructuredActiveCtx, candidate_mask: torch.Tensor) -> None:
        if candidate_mask.numel() == 0:
            return
        sel = candidate_mask.nonzero(as_tuple=False).view(-1)
        if sel.numel() == 0:
            return

        global_indices = active_ctx.active_indices[sel]
        _ = self.up_apply_pruning_by_global_indices(
            params_to_prune=active_ctx.params_to_prune,
            numels_per_param=active_ctx.numels_per_param,
            global_indices=global_indices,
            bake=True,
        )

    def _count_active_now(self, backbone: nn.Module, active_ctx: UnstructuredActiveCtx) -> int:
        return int(PrunerUtils.remaining_active_weights(active_ctx.params_to_prune))

    @staticmethod
    def up_apply_pruning_by_global_indices(
        *,
        params_to_prune: List[Tuple[nn.Module, str]],
        numels_per_param: List[int],
        global_indices: torch.Tensor,
        bake: bool = True,
    ) -> int:
        if global_indices is None:
            return 0
        if not torch.is_tensor(global_indices):
            global_indices = torch.tensor(global_indices, dtype=torch.long)
        global_indices = global_indices.to(dtype=torch.long).view(-1)
        if global_indices.numel() == 0:
            return 0

        if len(params_to_prune) != len(numels_per_param):
            raise ValueError("params_to_prune und numels_per_param müssen gleich lang sein.")

        global_indices = torch.unique(global_indices.cpu())
        pruned_new = 0

        offset = 0
        with torch.no_grad():
            for (module, name), n in zip(params_to_prune, numels_per_param):
                n = int(n)
                if n <= 0:
                    continue

                lo, hi = offset, offset + n
                sel = global_indices[(global_indices >= lo) & (global_indices < hi)]
                if sel.numel() == 0:
                    offset = hi
                    continue

                idx_local = (sel - lo).to(torch.long)
                W: torch.Tensor = getattr(module, name)
                dev = W.device

                mask = getattr(module, f"{name}_mask", None)
                if mask is None:
                    init_mask = torch.ones_like(W, dtype=W.dtype, device=dev)
                    prune.custom_from_mask(module, name, init_mask)
                    mask = getattr(module, f"{name}_mask", None)
                    if mask is None:
                        raise RuntimeError(f"Konnte {name}_mask nicht erzeugen für Modul {module}.")

                flat = mask.view(-1)
                idx_dev = idx_local.to(dev)

                before = flat[idx_dev].clone()
                flat[idx_dev] = 0
                pruned_new += int((before != 0).sum().item())

                offset = hi

        if bake:
            PrunerUtils.bake_pruning(params_to_prune)

        return int(pruned_new)
