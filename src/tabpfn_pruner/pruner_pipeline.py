from __future__ import annotations

from typing import List, Optional


from iterator.base_iterator import BaseIterator
from iterator.runner_iterator import RunnerIterator
from pruner.pruner_step import PrunerStep
from pruner_utils import ModelSnapshot, PrunerUtils, TabPFNContext
from pruner.base_pruner import BasePruner


class PrunerPipeline:
    """
    The pruner pipeline

    Run this class over an iterator to prune a TabPFN model
    """
    def __init__(self, iterator: BaseIterator, prepruner: Optional[BasePruner] = None) -> None:
        self.iterator: BaseIterator = iterator

        self.steps: List[BasePruner] = []
        self.step_cfgs: List[Optional[PrunerStep]] = []

        self.base_state: Optional[dict] = None
        self.final_state: Optional[dict] = None

        self.base_snap: Optional[ModelSnapshot] = None
        self.final_snap: Optional[ModelSnapshot] = None

        self._last_ctx: Optional[TabPFNContext] = None
        self.prepruner: Optional[BasePruner] = prepruner

    def run(self, ctx: TabPFNContext) -> None:
        """
        This function starts the pruning process
        """
        self._last_ctx = ctx

        backbone = PrunerUtils.find_backbone_in_classifier(ctx.clf)
        self.base_state = PrunerUtils.snapshot_state_dict(backbone)
        self.base_snap = PrunerUtils.evaluate_and_snapshot(ctx, self.iterator.metric, self.iterator.average)

        print(f"[PIPE] BASE: Q={self.base_snap.Q_val:.4f} | t={self.base_snap.t_infer_val:.3f}s | weights_abs={self.base_snap.weights_abs}")

        print(self.iterator)
        if self.prepruner is not None and not isinstance(self.iterator, RunnerIterator):
            print("Run Prepruner")
            self.prepruner.run()
            self.steps.append(self.prepruner)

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
                    f"nonzero={int(snap.weights_abs)}"
                )
            else:
                snap = PrunerUtils.evaluate_and_snapshot(ctx, self.iterator.metric, self.iterator.average)
                print(
                    f"[PIPE] STEP {self.iterator.step_index}: {pruner.shortname} "
                    f"(fallback) Q={float(snap.Q_val):.4f} | t={float(snap.t_infer_val):.3f}s | weights_abs={int(snap.weights_abs)}"
                )

        self.final_state = PrunerUtils.snapshot_state_dict(backbone)
        self.final_snap = PrunerUtils.evaluate_and_snapshot(ctx, self.iterator.metric, self.iterator.average)

        print(
            f"[PIPE] FINAL: Q={self.final_snap.Q_test:.4f} | t={self.final_snap.t_infer_test:.3f}s | "
            f"weights_abs={self.final_snap.weights_abs} | steps={self.iterator.step_index}"
        )

    def get_runner_steps(self) -> List[PrunerStep]:
        """
        Returns a list of all valid pruner steps within the pipeline
        """
        out: List[PrunerStep] = []
        for i, p in enumerate(self.steps, start=1):
            step: PrunerStep = p.get_pruner_step(step_index=i)
            out.append(step)
        return out
