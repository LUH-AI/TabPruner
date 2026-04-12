from __future__ import annotations

import copy
import time
from typing import Any, List, Optional

from context.base_context import ActivePruningState, BaseContext, ModelSnapshot
from iterator.base_iterator import BaseIterator
from iterator.runner_iterator import RunnerIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_step import PrunerStep
from pruner.transformer_block_pruner import TransformerBlockPruner


class PrunerPipeline:
    """
    The pruner pipeline.

    Run this class over an iterator to prune a model context.
    """

    MAX_RUNTIME_SECONDS = 60 * 60

    def __init__(self, iterator: BaseIterator, prepruner: Optional[BasePruner] = None) -> None:
        self.iterator: BaseIterator = iterator

        self.steps: List[BasePruner] = []
        self.step_cfgs: List[Optional[PrunerStep]] = []

        self.base_model: Optional[Any] = None
        self.base_pruning_state: Optional[ActivePruningState] = None

        self.final_model: Optional[Any] = None
        self.final_pruning_state: Optional[ActivePruningState] = None

        self.base_snap: Optional[ModelSnapshot] = None
        self.final_snap: Optional[ModelSnapshot] = None

        self._last_ctx: Optional[BaseContext] = None
        self.prepruner: Optional[BasePruner] = prepruner

        self.canceled_by_time: bool = False

    def run(self, ctx: BaseContext) -> None:
        self._last_ctx = ctx
        self.canceled_by_time = False

        ctx.reset_working_to_base()

        self.base_snap = ctx._measure_snapshot_for_current_working_state()
        self.base_model = copy.deepcopy(ctx.model)
        self.base_pruning_state = copy.deepcopy(ctx.current_pruning_state)

        print("Start Pipeline")
        print(
            f"[PIPE] BASE: Q={self.base_snap.Q_val:.4f} | "
            f"t={self.base_snap.t_infer_val:.3f}s | "
            f"weights_abs={self.base_snap.weights_abs} | "
            f"weights_active_abs={self.base_snap.weights_active_abs}"
        )

        start_ts = time.perf_counter()

        if self.prepruner is not None and not isinstance(self.iterator, RunnerIterator):
            print("Run Prepruner")

            ctx.reset_working_to_base()
            self.prepruner.run()

            ctx.commit()

            self.steps.append(self.prepruner)

            if self.prepruner.last_snapshot is not None:
                snap = self.prepruner.last_snapshot
                print(
                    f"[PIPE] PRE: {self.prepruner.shortname} "
                    f"Q={float(snap.Q_val):.4f} | t={float(snap.t_infer_val):.3f}s | "
                    f"nonzero={int(snap.weights_active_abs)}"
                )
            else:
                ctx.reset_working_to_base()
                snap = ctx._measure_snapshot_for_current_working_state()
                print(
                    f"[PIPE] PRE: {self.prepruner.shortname} "
                    f"(fallback) Q={float(snap.Q_val):.4f} | t={float(snap.t_infer_val):.3f}s | "
                    f"nonzero={int(snap.weights_active_abs)}"
                )

        print("Start pipeline loop")
        while True:
            elapsed = time.perf_counter() - start_ts
            if elapsed >= self.MAX_RUNTIME_SECONDS:
                self.canceled_by_time = True
                print(
                    f"[PIPE] canceled by time | "
                    f"elapsed={elapsed:.2f}s | "
                    f"limit={self.MAX_RUNTIME_SECONDS}s"
                )
                break

            pruner = self.iterator.next(ctx)
            if pruner is None:
                break

            self.steps.append(pruner)

            if pruner.last_snapshot is not None:
                snap = pruner.last_snapshot
                print(
                    f"[PIPE] STEP {self.iterator.step_index}: {pruner.shortname} "
                    f"Q={float(snap.Q_val):.4f} | t={float(snap.t_infer_val):.3f}s | "
                    f"nonzero={int(snap.weights_active_abs)}"
                )
            else:
                ctx.reset_working_to_base()
                snap = ctx._measure_snapshot_for_current_working_state()
                print(
                    f"[PIPE] STEP {self.iterator.step_index}: {pruner.shortname} "
                    f"(fallback) Q={float(snap.Q_val):.4f} | t={float(snap.t_infer_val):.3f}s | "
                    f"nonzero={int(snap.weights_active_abs)}"
                )

        ctx.reset_working_to_base()

        self.final_snap = ctx._measure_snapshot_for_current_working_state()
        self.final_model = copy.deepcopy(ctx.model)
        self.final_pruning_state = copy.deepcopy(ctx.current_pruning_state)

        print(
            f"[PIPE] FINAL: Q={self.final_snap.Q_test:.4f} | "
            f"t={self.final_snap.t_infer_test:.3f}s | "
            f"weights_abs={self.final_snap.weights_abs} | "
            f"weights_active_abs={self.final_snap.weights_active_abs} | "
            f"steps={self.iterator.step_index} | "
            f"canceled_by_time={self.canceled_by_time}"
        )

    def get_runner_steps(self) -> List[PrunerStep]:
        """
        Returns a list of all valid pruner steps within the pipeline.
        """
        out: List[PrunerStep] = []
        for i, p in enumerate(self.steps, start=1):
            step: PrunerStep = p.get_pruner_step(step_index=i)
            out.append(step)
        return out

    def clear_models(self) -> None:
        self.base_model = None
        self.base_pruning_state = None

        self.final_model = None
        self.final_pruning_state = None

        for pruner in self.steps:
            pruner.last_model = None
            pruner.last_pruning_state = None

            if isinstance(pruner, TransformerBlockPruner):
                for block in pruner.blocks:
                    block.model = None
                    block.pruning_state = None