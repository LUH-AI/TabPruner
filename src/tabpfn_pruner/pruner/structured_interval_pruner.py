from dataclasses import dataclass
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from pruner.base_interval_pruner import BaseIntervalPruner
from pruner_utils import PrunerUtils, TabPFNContext


@dataclass
class StructuredActiveCtx:
    active_structs: List[Tuple[nn.Linear, int]]


class StructuredIntervalPruner(BaseIntervalPruner):
    def __init__(self, *, ctx: TabPFNContext, qt_abs: float, metric: str, average: str) -> None:
        super().__init__(
            name="StructuredIntervalPruner",
            shortname="SP",
            log_label="[SP-INT]",
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
        )

    def _collect_active(self, backbone: nn.Module) -> StructuredActiveCtx:
        mods = PrunerUtils._collect_prunable_linear_modules(backbone)

        active_structs: List[Tuple[nn.Linear, int]] = []
        with torch.no_grad():
            for m in mods:
                W = m.weight
                mask = getattr(m, "weight_mask", None)
                M = mask if mask is not None else (W != 0).to(W.dtype)

                row_active = (M.view(W.size(0), -1).sum(dim=1) > 0).cpu()
                active_rows = row_active.nonzero(as_tuple=False).view(-1).tolist()
                for r in active_rows:
                    active_structs.append((m, int(r)))

        return StructuredActiveCtx(active_structs=active_structs)

    def _num_active(self, active_ctx: StructuredActiveCtx) -> int:
        return int(len(active_ctx.active_structs))

    def _apply_candidate(self, backbone: nn.Module, active_ctx: StructuredActiveCtx, candidate_mask: torch.Tensor) -> None:
        sel = candidate_mask.nonzero(as_tuple=False).view(-1).to(torch.long)
        if sel.numel() == 0:
            return

        _ = self.sp_apply_pruning_by_structure_indices(
            structures=active_ctx.active_structs,
            indices=sel,
            bake=True,
        )

    def _count_active_now(self, backbone: nn.Module, active_ctx: StructuredActiveCtx) -> int:
        return int(PrunerUtils.get_current_structures_prunable(backbone))

    @staticmethod
    def sp_apply_pruning_by_structure_indices(
        *,
        structures: List[Tuple[nn.Linear, int]],
        indices: torch.Tensor,
        bake: bool = True,
    ) -> int:
        if indices is None:
            return 0
        if not torch.is_tensor(indices):
            indices = torch.tensor(indices, dtype=torch.long)
        indices = indices.to(dtype=torch.long).view(-1)
        if indices.numel() == 0 or not structures:
            return 0

        n_struct = len(structures)
        indices = indices[(indices >= 0) & (indices < n_struct)]
        if indices.numel() == 0:
            return 0

        to_prune: List[Tuple[nn.Linear, int]] = []
        seen = set()
        for i in indices.tolist():
            m, r = structures[int(i)]
            key = (id(m), int(r))
            if key not in seen:
                seen.add(key)
                to_prune.append((m, int(r)))

        pruned_rows_new = 0
        touched_modules = set()

        with torch.no_grad():
            for m, row in to_prune:
                if not isinstance(m, nn.Linear):
                    continue
                W = m.weight
                dev = W.device

                wmask = getattr(m, "weight_mask", None)
                if wmask is None:
                    init_mask = torch.ones_like(W, dtype=W.dtype, device=dev)
                    prune.custom_from_mask(m, "weight", init_mask)
                    wmask = getattr(m, "weight_mask", None)
                    if wmask is None:
                        raise RuntimeError("Konnte weight_mask nicht erzeugen.")

                row_mask = wmask[row, :].view(-1)
                was_active = bool((row_mask != 0).any().item())

                wmask[row, :] = 0

                if getattr(m, "bias", None) is not None:
                    bmask = getattr(m, "bias_mask", None)
                    if bmask is None:
                        init_bmask = torch.ones_like(m.bias, dtype=m.bias.dtype, device=m.bias.device)
                        prune.custom_from_mask(m, "bias", init_bmask)
                        bmask = getattr(m, "bias_mask", None)
                        if bmask is None:
                            raise RuntimeError("Konnte bias_mask nicht erzeugen.")
                    bmask[row] = 0

                if was_active:
                    pruned_rows_new += 1

                touched_modules.add(m)

        if bake:
            for m in touched_modules:
                if hasattr(m, "weight_mask"):
                    prune.remove(m, "weight")
                if hasattr(m, "bias_mask"):
                    prune.remove(m, "bias")

        return int(pruned_rows_new)
