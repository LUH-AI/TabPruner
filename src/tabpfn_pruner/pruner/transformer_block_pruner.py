from __future__ import annotations

import copy
import io
from dataclasses import dataclass
from typing import Any, List, Optional

import torch
import torch.nn as nn

from constants import PrunerName
from context.base_context import ActivePruningState, BaseContext, ModelSnapshot
from pruner.base_pruner import BasePruner
from pruner.pruner_step import PrunerStep, TransformerBlockPrunerStep


@dataclass
class TransformerBlockCandidate:
    block_idx: int
    tested: bool = False
    success: bool = False
    metric: str = ""
    block_params: int = 0
    block_bytes: int = 0
    snapshot: Optional[ModelSnapshot] = None
    model: Optional[Any] = None
    pruning_state: Optional[ActivePruningState] = None


class TransformerBlockPruner(BasePruner):
    def __init__(self, *, ctx: BaseContext, qt_abs: float) -> None:
        """Initialize the TransformerBlockPruner with the given context and quality threshold."""
        super().__init__(
            name="TransformerBlockPruner",
            shortname=PrunerName.TBP,
            ctx=ctx,
            qt_abs=qt_abs,
        )
        self.blocks: List[TransformerBlockCandidate] = []

    @staticmethod
    def _count_module_params(module: nn.Module) -> int:
        """Return the total number of parameters in the given module."""
        total = 0
        for param in module.parameters():
            if param is not None:
                total += param.numel()
        return int(total)

    @staticmethod
    def _count_module_serialized_bytes(module: nn.Module) -> int:
        """Return the byte size of the module when serialized with torch.save."""
        buffer = io.BytesIO()
        torch.save(module, buffer)
        return len(buffer.getvalue())

    def _materialize_model_from_current_state(self) -> Any:
        """Deep-copy the context model and apply the current pruning state to produce a fully pruned model."""
        model = copy.deepcopy(self.ctx.model)
        self.ctx.run_fast_pruning(
            pruning_state=self.ctx.current_pruning_state,
            model=model,
        )
        return model

    def get_pruner_step(self, step_index: int) -> TransformerBlockPrunerStep:
        """Build and return a TransformerBlockPrunerStep listing all successfully removed block indices."""
        return TransformerBlockPrunerStep(
            step_index=step_index,
            shortname=self.shortname,
            removed_indices=[b.block_idx for b in self.blocks if b.success],
        )

    def run(self) -> "TransformerBlockPruner":
        """Iterate over transformer blocks and greedily remove each one if the quality threshold is still satisfied."""
        ref_block_view = self.ctx.get_transformer_blocks()
        blocks = ref_block_view.container
        path = ref_block_view.path
        order = list(ref_block_view.block_indices)

        self.blocks = [TransformerBlockCandidate(block_idx=i) for i in range(len(blocks))]

        print(f"[{self.shortname}] Container={path} | blocks={len(blocks)}")
        print(f"[{self.shortname}] Prüfreihenfolge: {order}")

        for i in order:
            if self.ctx.current_pruning_state is None:
                raise RuntimeError("working_state is not initialized.")

            if i < 0 or i >= len(self.ctx.current_pruning_state.blocks):
                print(f"[{self.shortname}] skip invalid idx={i}")
                continue

            current_block_state = self.ctx.current_pruning_state.blocks[i]
            if current_block_state.removed:
                print(f"[{self.shortname}] skip already-removed idx={i}")
                continue

            cand = self.blocks[i]
            cand.block_params = self._count_module_params(blocks[i])
            cand.block_bytes = self._count_module_serialized_bytes(blocks[i])
            cand.tested = True

            print(
                f"[{self.shortname}] BLOCK {i} | "
                f"params={cand.block_params:,} | "
                f"serialized_bytes={cand.block_bytes:,} "
                f"({cand.block_bytes / 1024**2:.2f} MB)"
            )

            working_before = self.ctx.capture_working_state()

            def apply_pruning(state: ActivePruningState, block_idx: int = i) -> None:
                if block_idx < 0 or block_idx >= len(state.blocks):
                    return

                block_state = state.blocks[block_idx]
                if block_state.removed:
                    return

                block_state.removed = True

            snap = self.ctx.prune(apply_pruning=apply_pruning)

            cand.metric = self.ctx.metric
            cand.snapshot = snap

            cand_Q_val = float(snap.Q_val)
            cand_t_val = float(snap.t_infer_val)

            success = self.ctx.satisfy_qt(cand_Q_val, self.qt_abs)
            cand.success = success

            if self.ctx.is_higher_better():
                success_op = ">="
                fail_op = "<"
            else:
                success_op = "<="
                fail_op = ">"

            if cand.success:
                cand.pruning_state = copy.deepcopy(self.ctx.current_pruning_state)
                cand.model = self._materialize_model_from_current_state()

                print(
                    f"[{self.shortname}] REMOVE {i} | "
                    f"params={cand.block_params:,} | "
                    f"serialized_bytes={cand.block_bytes:,} "
                    f"({cand.block_bytes / 1024**2:.8f} MB) | "
                    f"{cand.metric.upper()}={cand_Q_val:.4f} "
                    f"{success_op} QT_abs={self.qt_abs:.4f} | "
                    f"t={cand_t_val:.3f}s"
                )
            else:
                self.ctx.restore_working_state(working_before)
                cand.model = None
                cand.pruning_state = None

                print(
                    f"[{self.shortname}] KEEP   {i} | "
                    f"params={cand.block_params:,} | "
                    f"serialized_bytes={cand.block_bytes:,} "
                    f"({cand.block_bytes / 1024**2:.2f} MB) | "
                    f"{cand.metric.upper()}={cand_Q_val:.4f} "
                    f"{fail_op} QT_abs={self.qt_abs:.4f}"
                )

        final_snapshot = self.ctx._measure_snapshot_for_current_working_state()

        self._set_last(
            model=None,
            pruning_state=copy.deepcopy(self.ctx.current_pruning_state),
            snapshot=final_snapshot,
        )

        return self

    def run_from_runner(self, step: PrunerStep) -> "TransformerBlockPruner":
        """Replay block removals from a stored TransformerBlockPrunerStep without re-evaluating quality."""
        if not isinstance(step, TransformerBlockPrunerStep):
            raise TypeError(f"{self.shortname}: falscher Step-Typ: {type(step).__name__}")

        removed = sorted({int(i) for i in (step.removed_indices or [])})

        ref_block_view = self.ctx.get_transformer_blocks()
        blocks = ref_block_view.container

        self.blocks = [TransformerBlockCandidate(block_idx=i) for i in range(len(blocks))]

        for i in removed:
            if self.ctx.current_pruning_state is None:
                raise RuntimeError("working_state is not initialized.")

            if i < 0 or i >= len(self.ctx.current_pruning_state.blocks):
                continue

            cand = self.blocks[i]
            cand.block_params = self._count_module_params(blocks[i])
            cand.block_bytes = self._count_module_serialized_bytes(blocks[i])

            print(
                f"[{self.shortname}] RESTORE BLOCK {i} | "
                f"params={cand.block_params:,} | "
                f"serialized_bytes={cand.block_bytes:,} "
                f"({cand.block_bytes / 1024**2:.2f} MB)"
            )

            def apply_pruning(state: ActivePruningState, block_idx: int = i) -> None:
                if block_idx < 0 or block_idx >= len(state.blocks):
                    return

                state.blocks[block_idx].removed = True

            snap = self.ctx.prune(apply_pruning=apply_pruning)

            cand.tested = True
            cand.success = True
            cand.metric = self.ctx.metric
            cand.snapshot = snap
            cand.pruning_state = copy.deepcopy(self.ctx.current_pruning_state)
            cand.model = self._materialize_model_from_current_state()

        final_snapshot = self.ctx._measure_snapshot_for_current_working_state()

        self._set_last(
            model=None,
            pruning_state=copy.deepcopy(self.ctx.current_pruning_state),
            snapshot=final_snapshot,
        )

        return self

    def get_step_increment(self) -> int:
        """Return the number of blocks that were successfully removed in the last run."""
        return sum(1 for block in self.blocks if block.success)

    def clear_model(self):
        """Release model and pruning state references on this pruner and on every block candidate."""
        super().clear_model()

        for candidate in self.blocks:
            candidate.model = None
            candidate.pruning_state = None