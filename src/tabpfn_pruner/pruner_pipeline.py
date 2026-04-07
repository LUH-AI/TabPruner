from __future__ import annotations

from typing import List, Optional

from context.base_context import BaseContext, ModelSnapshot
from iterator.base_iterator import BaseIterator
from iterator.runner_iterator import RunnerIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_step import PrunerStep


class PrunerPipeline:
    """
    The pruner pipeline.

    Run this class over an iterator to prune a model context.
    """
    def __init__(self, iterator: BaseIterator, prepruner: Optional[BasePruner] = None) -> None:
        self.iterator: BaseIterator = iterator

        self.steps: List[BasePruner] = []
        self.step_cfgs: List[Optional[PrunerStep]] = []

        self.base_state: Optional[dict] = None
        self.final_state: Optional[dict] = None

        self.base_snap: Optional[ModelSnapshot] = None
        self.final_snap: Optional[ModelSnapshot] = None

        self._last_ctx: Optional[BaseContext] = None
        self.prepruner: Optional[BasePruner] = prepruner

    def run(self, ctx: BaseContext) -> None:
        """
        Starts the pruning process.
        """
        self._last_ctx = ctx

        backbone = ctx.find_backbone()
        self.base_state = ctx.snapshot_state_dict()
        self.base_snap = ctx.evaluate_and_snapshot()

        print(
            f"[PIPE] BASE: Q={self.base_snap.Q_val:.4f} | "
            f"t={self.base_snap.t_infer_val:.3f}s | "
            f"weights_abs={self.base_snap.weights_abs} | "
            f"weights_active_abs={self.base_snap.weights_active_abs}"
        )

        print(self.iterator)

        if self.prepruner is not None and not isinstance(self.iterator, RunnerIterator):
            print("Run Prepruner")
            self.prepruner.run()

            if self.prepruner.last_state is not None:
                backbone.load_state_dict(self.prepruner.last_state)

            self.steps.append(self.prepruner)

            if self.prepruner.last_snapshot is not None:
                snap = self.prepruner.last_snapshot
                print(
                    f"[PIPE] PRE: {self.prepruner.shortname} "
                    f"Q={float(snap.Q_val):.4f} | t={float(snap.t_infer_val):.3f}s | "
                    f"nonzero={int(snap.weights_active_abs)}"
                )

        while True:
            pruner = self.iterator.next(ctx)
            if pruner is None:
                break

            if pruner.last_state is not None:
                backbone.load_state_dict(pruner.last_state)

            self.steps.append(pruner)

            if pruner.last_snapshot is not None:
                snap = pruner.last_snapshot
                print(
                    f"[PIPE] STEP {self.iterator.step_index}: {pruner.shortname} "
                    f"Q={float(snap.Q_val):.4f} | t={float(snap.t_infer_val):.3f}s | "
                    f"nonzero={int(snap.weights_active_abs)}"
                )
            else:
                snap = ctx.evaluate_and_snapshot()
                print(
                    f"[PIPE] STEP {self.iterator.step_index}: {pruner.shortname} "
                    f"(fallback) Q={float(snap.Q_val):.4f} | t={float(snap.t_infer_val):.3f}s | "
                    f"nonzero={int(snap.weights_active_abs)}"
                )

        self.final_state = ctx.snapshot_state_dict()
        self.final_snap = ctx.evaluate_and_snapshot()

        print(
            f"[PIPE] FINAL: Q={self.final_snap.Q_test:.4f} | "
            f"t={self.final_snap.t_infer_test:.3f}s | "
            f"weights_abs={self.final_snap.weights_abs} | "
            f"weights_active_abs={self.final_snap.weights_active_abs} | "
            f"steps={self.iterator.step_index}"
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