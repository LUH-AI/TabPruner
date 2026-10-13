from __future__ import annotations

import copy
from typing import Any, Callable, List, Optional

from context.base_context import ActivePruningState, BaseContext
from context.model_context import ModelContext, ModelSnapshot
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

    def __init__(self, iterator: Optional[BaseIterator], prepruner: Optional[BasePruner] = None) -> None:
        """Initialise the pipeline with an iterator, an optional prepruner, and empty step/model state."""
        self.iterator: Optional[BaseIterator] = iterator

        self.steps: List[BasePruner] = []
        self.step_cfgs: List[Optional[PrunerStep]] = []

        self.base_model: Optional[Any] = None
        self.base_pruning_state: Optional[ActivePruningState] = None

        self.final_model: Optional[Any] = None
        self.final_pruning_state: Optional[ActivePruningState] = None

        self.base_snap: Optional[ModelSnapshot] = None
        self.final_snap: Optional[ModelSnapshot] = None

        self._last_ctx: Optional[ModelContext] = None
        self.prepruner: Optional[BasePruner] = prepruner

    def run(
        self,
        ctx: ModelContext,
        outer_fold_idx: int,
        on_step_finished: Optional[
            Callable[[PrunerPipeline, Optional[BasePruner], int, int], None]
        ] = None,
        baseline_only: bool = False,
    ) -> None:
        """Run the full pruning pipeline on the context, optionally invoking a callback after each step."""
        self._last_ctx = ctx

        if baseline_only:
            self.base_snap = ctx.measure_baseline_snapshot()
            self.base_model = ctx.model
            self.base_pruning_state = ctx.current_pruning_state if isinstance(ctx, BaseContext) else None
            self.final_snap = self.base_snap
            self.final_model = self.base_model
            self.final_pruning_state = self.base_pruning_state
            if on_step_finished is not None:
                on_step_finished(self, None, 0, outer_fold_idx)
            print(f"[PIPE] BASELINE: Q_test={self.base_snap.Q_test:.4f} | t={self.base_snap.t_infer_test:.3f}s")
            return

        if not isinstance(ctx, BaseContext):
            raise ValueError("This model context does not support pruning; use baseline_only=True.")

        if self.iterator is None:
            raise ValueError("Pruning requires an iterator.")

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

        global_step = 0

        if on_step_finished is not None:
            on_step_finished(self, None, global_step, outer_fold_idx)

        global_step += 1

        if self.prepruner is not None and not isinstance(self.iterator, RunnerIterator):
            print("Run Prepruner")

            ctx.reset_working_to_base()
            self.prepruner.run()

            ctx.commit()
            self.prepruner.last_model = copy.deepcopy(ctx.model)
            self.prepruner.last_pruning_state = copy.deepcopy(ctx.current_pruning_state)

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

            if on_step_finished is not None:
                on_step_finished(self, self.prepruner, global_step, outer_fold_idx)

            global_step += self.prepruner.get_step_increment()

        print("Start pipeline loop")
        while True:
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

            if on_step_finished is not None:
                on_step_finished(self, pruner, global_step, outer_fold_idx)

            global_step += pruner.get_step_increment()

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
        )

    def get_runner_steps(self) -> List[PrunerStep]:
        """Collect and return a PrunerStep record for every pruner that ran in the pipeline."""
        out: List[PrunerStep] = []
        for i, p in enumerate(self.steps, start=1):
            step: PrunerStep = p.get_pruner_step(step_index=i)
            out.append(step)
        return out

    def clear_models(self) -> None:
        """Release all stored model and pruning-state references in the pipeline and in each pruner step."""
        self.base_model = None
        self.base_pruning_state = None

        self.final_model = None
        self.final_pruning_state = None

        for pruner in self.steps:
            pruner.clear_model()
