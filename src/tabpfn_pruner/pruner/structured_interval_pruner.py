from dataclasses import dataclass
from typing import List, Tuple
import torch
import torch.nn as nn

from pruner.base_interval_pruner import BaseIntervalPruner
from pruner_utils import TabPFNContext


@dataclass
class StructuredActiveCtx:
    """
    The active context for structured pruning
    Provides an overview of the current pruning for fast overview
    """
    active_structs: List[Tuple[nn.Linear, int]]


class StructuredIntervalPruner(BaseIntervalPruner):
    def __init__(self, *, ctx: TabPFNContext, qt_abs: float, metric: str, average: str) -> None:
        """
        The active context for structured pruning.
        Provides a compact overview of the current active structures.
        """
        super().__init__(
            name="StructuredIntervalPruner",
            shortname="SP",
            log_label="[SP-INT]",
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
        )

    def _collect_prunable_linear_modules(self, backbone: nn.Module) -> List[nn.Linear]:
        """
        Collects all linear modules that are eligible for structured pruning.
        """
        modules: List[nn.Linear] = []
        for name, module in backbone.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not (name.startswith("transformer_encoder.layers.") and ".mlp." in name):
                continue
            if hasattr(module, "weight"):
                modules.append(module)
        return modules

    def _collect_active(self, backbone: nn.Module) -> StructuredActiveCtx:
        """
        Collects all currently active structured pruning candidates from the backbone.
        """
        mods = self._collect_prunable_linear_modules(backbone)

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
        """
        Returns the number of currently active structured pruning candidates.
        """
        return int(len(active_ctx.active_structs))

    def _apply_candidate(self, active_ctx: StructuredActiveCtx, candidate_mask: torch.Tensor) -> int:
        """
        Applies the selected structured pruning candidate mask to the model.
        """
        sel = candidate_mask.nonzero(as_tuple=False).view(-1).to(torch.long)
        if sel.numel() == 0 or not active_ctx.active_structs:
            return 0

        n_struct = len(active_ctx.active_structs)
        sel = sel[(sel >= 0) & (sel < n_struct)]
        if sel.numel() == 0:
            return 0

        rows_by_module: dict[nn.Linear, set[int]] = {}
        for i in sel.tolist():
            m, r = active_ctx.active_structs[int(i)]
            if not isinstance(m, nn.Linear):
                continue
            rows_by_module.setdefault(m, set()).add(int(r))

        if not rows_by_module:
            return 0

        pruned_rows_new = 0

        with torch.no_grad():
            for m, rows_set in rows_by_module.items():
                if not rows_set:
                    continue

                rows = sorted(rows_set)
                rows_t = torch.tensor(rows, device=m.weight.device, dtype=torch.long)

                W = m.weight
                row_was_active = (W.index_select(0, rows_t).reshape(len(rows), -1) != 0).any(dim=1)

                if m.bias is not None:
                    row_was_active = row_was_active | (m.bias.index_select(0, rows_t) != 0)

                pruned_rows_new += int(row_was_active.sum().item())

                m.weight.index_fill_(0, rows_t, 0)

                if m.bias is not None:
                    m.bias.index_fill_(0, rows_t, 0)

        return int(pruned_rows_new)
