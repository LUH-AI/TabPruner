from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, List, Optional

import torch.nn as nn

from constants import PrunerName
from context.base_context import ActivePruningState, BaseContext, ModelSnapshot
from pruner.base_pruner import BasePruner
from pruner.passthrough_bock import BasePassthroughBlock
from pruner.pruner_step import PrunerStep, TransformerBlockPrunerStep


@dataclass
class TransformerBlockCandidate:
    block_idx: int
    tested: bool = False
    success: bool = False
    metric: str = ""
    block_params: int = 0
    snapshot: Optional[ModelSnapshot] = None
    model: Optional[Any] = None
    pruning_state: Optional[ActivePruningState] = None


class TransformerBlockPruner(BasePruner):
    def __init__(self, *, ctx: BaseContext, qt_abs: float) -> None:
        super().__init__(
            name="TransformerBlockPruner",
            shortname=PrunerName.TBP,
            ctx=ctx,
            qt_abs=qt_abs,
        )
        self.blocks: List[TransformerBlockCandidate] = []

    @staticmethod
    def _count_module_params(module: nn.Module) -> int:
        total = 0
        for param in module.parameters():
            if param is None:
                continue
            total += param.numel()
        return int(total)

    def get_pruner_step(self, step_index: int) -> TransformerBlockPrunerStep:
        return TransformerBlockPrunerStep(
            step_index=step_index,
            shortname=self.shortname,
            removed_indices=[b.block_idx for b in self.blocks if b.success],
        )

    def run(self) -> "TransformerBlockPruner":
        ref_block_view = self.ctx.get_transformer_blocks()
        blocks = ref_block_view.container
        path = ref_block_view.path
        order = list(ref_block_view.block_indices)

        self.blocks = [TransformerBlockCandidate(block_idx=i) for i in range(len(blocks))]

        print(f"[{self.shortname}] Container={path} | blocks={len(blocks)}")
        print(f"[{self.shortname}] Prüfreihenfolge: {order}")

        for i in order:
            current_ref_blocks = self.ctx.get_transformer_blocks().container

            if i < 0 or i >= len(current_ref_blocks):
                print(f"[{self.shortname}] skip invalid idx={i}")
                continue

            if isinstance(current_ref_blocks[i], BasePassthroughBlock):
                print(f"[{self.shortname}] skip already-passthrough idx={i}")
                continue

            cand = self.blocks[i]
            cand.block_params = self._count_module_params(current_ref_blocks[i])
            cand.tested = True

            working_before = self.ctx.capture_working_state()
            base_nz = int(self.ctx.get_current_weights_active_abs())

            def apply_pruning(model: Any, block_idx: int = i) -> None:
                block_view = self.ctx.get_transformer_blocks(model)
                model_blocks = block_view.container

                if block_idx < 0 or block_idx >= len(model_blocks):
                    return

                if isinstance(model_blocks[block_idx], BasePassthroughBlock):
                    return

                original = model_blocks[block_idx]
                model_blocks[block_idx] = self.ctx.get_passthrough_block(template=original)

            snap = self.ctx.prune(
                apply_pruning=apply_pruning,
            )

            cand.metric = self.ctx.metric
            cand.snapshot = snap

            cand_Q_val = float(snap.Q_val)
            cand_t_val = float(snap.t_infer_val)
            cand_nz = int(snap.weights_active_abs)

            success = self.ctx.satisfy_qt(cand_Q_val, self.qt_abs) and cand_nz < base_nz
            cand.success = success

            if self.ctx.is_higher_better():
                success_op = ">="
                fail_op = "<"
            else:
                success_op = "<="
                fail_op = ">"

            if cand.success:
                cand.model = copy.deepcopy(self.ctx.model)
                cand.pruning_state = copy.deepcopy(self.ctx.current_pruning_state)

                print(
                    f"[{self.shortname}] REMOVE {i} | params={cand.block_params} | "
                    f"{cand.metric.upper()}={cand_Q_val:.4f} {success_op} QT_abs={self.qt_abs:.4f} | "
                    f"t={cand_t_val:.3f}s"
                )
            else:
                self.ctx.restore_working_state(working_before)
                cand.model = None
                cand.pruning_state = None

                print(
                    f"[{self.shortname}] KEEP   {i} | {cand.metric.upper()}={cand_Q_val:.4f} "
                    f"{fail_op} QT_abs={self.qt_abs:.4f}"
                )

        final_snapshot = self.ctx._measure_snapshot_for_current_working_state()

        self._set_last(
            model=copy.deepcopy(self.ctx.model),
            pruning_state=copy.deepcopy(self.ctx.current_pruning_state),
            snapshot=final_snapshot,
        )

        return self

    def run_from_runner(self, step: PrunerStep) -> "TransformerBlockPruner":
        if not isinstance(step, TransformerBlockPrunerStep):
            raise TypeError(f"{self.shortname}: falscher Step-Typ: {type(step).__name__}")

        removed = sorted({int(i) for i in (step.removed_indices or [])})

        self.blocks = [TransformerBlockCandidate(block_idx=i) for i in removed]

        for i in removed:
            def apply_pruning(model: Any, block_idx: int = i) -> None:
                block_view = self.ctx.get_transformer_blocks(model)
                model_blocks = block_view.container

                if block_idx < 0 or block_idx >= len(model_blocks):
                    return

                if isinstance(model_blocks[block_idx], BasePassthroughBlock):
                    return

                original = model_blocks[block_idx]
                model_blocks[block_idx] = self.ctx.get_passthrough_block(template=original)

            snap = self.ctx.prune(
                apply_pruning=apply_pruning,
            )

            cand = TransformerBlockCandidate(
                block_idx=i,
                tested=True,
                success=True,
                metric=self.ctx.metric,
                snapshot=snap,
                model=copy.deepcopy(self.ctx.model),
                pruning_state=copy.deepcopy(self.ctx.current_pruning_state),
            )
            cand.block_params = 0
            self.blocks.append(cand)

        final_snapshot = self.ctx._measure_snapshot_for_current_working_state()

        self._set_last(
            model=copy.deepcopy(self.ctx.model),
            pruning_state=copy.deepcopy(self.ctx.current_pruning_state),
            snapshot=final_snapshot,
        )

        return self