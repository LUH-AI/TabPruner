from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Union

import torch.nn as nn

from constants import PrunerName
from context.base_context import BaseContext, ModelSnapshot
from pruner.base_pruner import BasePruner
from pruner.passthrough_bock import BasePassthroughBlock
from pruner.pruner_step import PrunerStep, TransformerBlockPrunerStep

@dataclass
class TransformerBlockCandidate:
    """
    This is the internal unit for storing a step within the transformer block pruner
    Since a transformer is representing one step in the pipeline, the transformer block pruner is storing
    its own steps in this container
    """
    block_idx: int
    tested: bool = False
    success: bool = False
    metric: str = ""
    block_params: int = 0
    snapshot: Optional[ModelSnapshot] = None
    state: Optional[dict] = None


class TransformerBlockPruner(BasePruner):
    """
    This pruner is able to prune entire transformer blocks
    """
    def __init__(self, *, ctx: BaseContext, qt_abs: float) -> None:
        super().__init__(
            name="TransformerBlockPruner",
            shortname=PrunerName.TBP,
            ctx=ctx,
            qt_abs=qt_abs,
        )

        self.container_path: Optional[str] = None
        self.block_count: Optional[int] = None
        self._backbone: Optional[nn.Module] = None

        self.blocks: List[TransformerBlockCandidate] = []

    @staticmethod
    def _count_module_params(module: nn.Module) -> int:
        """
        Counts all parameters of an arbitrary nn.Module.
        This is intentionally local to the pruner because it is not context-specific.
        """
        total = 0
        for param in module.parameters():
            if param is None:
                continue
            total += param.numel()
        return int(total)

    def _prepare_blocks(
        self,
    ) -> tuple[nn.Module, Union[nn.Sequential, nn.ModuleList], str, List[int]]:
        backbone = self.ctx.find_backbone()
        block_view = self.ctx.get_transformer_blocks()

        blocks = block_view.container
        path = block_view.path
        block_indices = list(block_view.block_indices)

        self._backbone = backbone
        self.container_path = path
        self.block_count = len(blocks)
        self.blocks = [TransformerBlockCandidate(block_idx=i) for i in range(len(blocks))]

        return backbone, blocks, path, block_indices

    def get_pruner_step(self, step_index: int) -> TransformerBlockPrunerStep:
        """
        Returns the transformer block step. Is used for runner json
        """
        return TransformerBlockPrunerStep(
            step_index=step_index,
            shortname=self.shortname,
            removed_indices=[b.block_idx for b in self.blocks if b.success]
        )

    def run(self) -> "TransformerBlockPruner":
        """
        Runs the transformer block pruning process by testing the removal of
        individual blocks and keeping only those that satisfy the quality threshold.
        """
        backbone, blocks, path, order = self._prepare_blocks()

        print(f"[{self.shortname}] Container={path} | blocks={len(blocks)}")
        print(f"[{self.shortname}] Prüfreihenfolge: {order}")

        for i in order:
            if i < 0 or i >= len(blocks):
                print(f"[{self.shortname}] skip invalid idx={i}")
                continue

            if isinstance(blocks[i], BasePassthroughBlock):
                print(f"[{self.shortname}] skip already-passthrough idx={i}")
                continue

            cand = self.blocks[i]
            original = blocks[i]
            cand.block_params = self._count_module_params(original)

            blocks[i] = self.ctx.get_passthrough_block(template=original)
            cand.state = self.ctx.snapshot_state_dict()

            try:
                snap = self.ctx.evaluate_and_snapshot()

                cand.metric = self.ctx.metric
                cand.snapshot = snap
                cand.tested = True

                cand_Q_val = cand.snapshot.Q_val if cand.snapshot is not None else float("-inf")
                cand_t_val = cand.snapshot.t_infer_val if cand.snapshot is not None else 0.0
                cand.success = self.ctx.satisfy_qt(cand_Q_val, self.qt_abs)

                if self.ctx.is_higher_better():
                    success_op = ">="
                    fail_op = "<"
                else:
                    success_op = "<="
                    fail_op = ">"

                if cand.success:
                    print(
                        f"[{self.shortname}] REMOVE {i} | params={cand.block_params} | "
                        f"{cand.metric.upper()}={cand_Q_val:.4f} {success_op} QT_abs={self.qt_abs:.4f} | t={cand_t_val:.3f}s")
                else:
                    blocks[i] = original
                    print(f"[{self.shortname}] KEEP   {i} | {cand.metric.upper()}={cand_Q_val:.4f} {fail_op} QT_abs={self.qt_abs:.4f} (Rollback)")

            except Exception as e:
                blocks[i] = original
                cand.tested = True
                cand.success = False
                cand.snapshot = None
                cand.metric = ""
                cand.state = None
                print(f"[{self.shortname}] ERROR  {i}: {type(e).__name__}: {e} (Rollback)")

        state = self.ctx.snapshot_state_dict()
        snap = self.ctx.evaluate_and_snapshot()
        self._set_last(state=state, snapshot=snap)

        return self

    def run_from_runner(
        self,
        step: PrunerStep,
    ) -> "TransformerBlockPruner":
        """
        Restores a transformer block pruning step by removing the blocks stored
        in the runner step and evaluating the resulting model.
        """
        if not isinstance(step, TransformerBlockPrunerStep):
            raise TypeError(f"{self.shortname}: falscher Step-Typ: {type(step).__name__}")

        removed = sorted({int(i) for i in (step.removed_indices or [])})

        backbone, blocks, path, valid_indices = self._prepare_blocks()
        valid_index_set = set(valid_indices)

        print(f"[{self.shortname}/REPLAY] Container={path} | removed_indices={removed}")

        for i in removed:
            if i not in valid_index_set:
                print(f"[{self.shortname}/REPLAY] skip invalid idx={i}")
                continue

            cand = self.blocks[i]

            if isinstance(blocks[i], BasePassthroughBlock):
                cand.block_params = 0
                cand.tested = True
                cand.success = True
                cand.state = self.ctx.snapshot_state_dict()

                snap = self.ctx.evaluate_and_snapshot()
                cand.metric = self.ctx.metric
                cand.snapshot = snap

                cand_Q_val = float(cand.snapshot.Q_val) if cand.snapshot is not None else float("-inf")
                cand_t_val = float(cand.snapshot.t_infer_val) if cand.snapshot is not None else 0.0

                print(
                    f"[{self.shortname}/REPLAY] already-passthrough {i} | params=0 | "
                    f"{cand.metric.upper()}={cand_Q_val:.4f} | t={cand_t_val:.3f}s"
                )
                continue

            cand.block_params = self._apply_passthrough(blocks, i)
            cand.tested = True
            cand.success = True
            cand.state = self.ctx.snapshot_state_dict()

            snap = self.ctx.evaluate_and_snapshot()
            cand.metric = self.ctx.metric
            cand.snapshot = snap

            cand_Q_val = float(cand.snapshot.Q_val) if cand.snapshot is not None else float("-inf")
            cand_t_val = float(cand.snapshot.t_infer_val) if cand.snapshot is not None else 0.0

            print(
                f"[{self.shortname}/REPLAY] removed {i} | params={cand.block_params} | "
                f"{cand.metric.upper()}={cand_Q_val:.4f} | t={cand_t_val:.3f}s"
            )

        state = self.ctx.snapshot_state_dict()
        snap = self.ctx.evaluate_and_snapshot()
        self._set_last(state=state, snapshot=snap)

        return self

    def _apply_passthrough(self, blocks: Union[nn.Sequential, nn.ModuleList], idx: int) -> int:
        if idx < 0 or idx >= len(blocks):
            return 0
        if isinstance(blocks[idx], BasePassthroughBlock):
            return 0

        original = blocks[idx]
        param_count = self._count_module_params(original)
        blocks[idx] = self.ctx.get_passthrough_block(template=original)
        return int(param_count)