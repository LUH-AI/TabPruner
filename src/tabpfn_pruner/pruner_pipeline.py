from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch.nn as nn

from iterator.base_iterator import BaseIterator
from pruner.pruner_step import PrunerStep
from pruner_utils import PrunerUtils, TabPFNContext
from pruner.base_pruner import BasePruner


class PrunerPipeline:
    def __init__(self, iterator: BaseIterator) -> None:
        self.iterator: BaseIterator = iterator

        self.steps: List[BasePruner] = []
        self.step_cfgs: List[Optional[PrunerStep]] = []

        self.base_state: Optional[dict] = None
        self.final_state: Optional[dict] = None

        self.base_Q: Optional[float] = None
        self.base_t: Optional[float] = None
        self.base_nonzero: Optional[int] = None

        self.final_Q: Optional[float] = None
        self.final_t: Optional[float] = None
        self.final_nonzero: Optional[int] = None

        self.iterations: int = 0
        self._last_ctx: Optional[TabPFNContext] = None

    def reset(self) -> None:
        self.steps.clear()
        self.step_cfgs.clear()

        self.base_state = None
        self.final_state = None

        self.base_Q = None
        self.base_t = None
        self.base_nonzero = None

        self.final_Q = None
        self.final_t = None
        self.final_nonzero = None

        self.iterations = 0
        self._last_ctx = None

        self.iterator.reset()

    def _backbone(self, ctx: TabPFNContext) -> nn.Module:
        return PrunerUtils.find_backbone_in_classifier(ctx.clf)

    def _snapshot(self, ctx: TabPFNContext) -> dict:
        return PrunerUtils.snapshot_state_dict(self._backbone(ctx))

    def _restore(self, ctx: TabPFNContext, state: dict) -> None:
        self._backbone(ctx).load_state_dict(state)

    def run(self, ctx: TabPFNContext) -> None:
        self.reset()
        self._last_ctx = ctx

        backbone = self._backbone(ctx)

        self.base_state = PrunerUtils.snapshot_state_dict(backbone)
        _, base_snap = PrunerUtils.evaluate_and_snapshot(
            ctx,
            backbone=backbone,
            metric=self.iterator.metric,
            average=self.iterator.average,
        )
        self.base_Q = float(base_snap.Q)
        self.base_t = float(base_snap.t_infer)
        self.base_nonzero = int(base_snap.weights_abs)

        print(f"[PIPE] BASE: Q={self.base_Q:.4f} | t={self.base_t:.3f}s | nonzero={self.base_nonzero}")

        while True:
            pruner = self.iterator.next(ctx)
            if pruner is None:
                break

            if pruner.last_state is not None:
                backbone.load_state_dict(pruner.last_state)

            self.steps.append(pruner)
            self.iterations += 1

            if pruner.last_snapshot is not None:
                snap = pruner.last_snapshot
                print(
                    f"[PIPE] STEP {self.iterations}: {pruner.shortname} "
                    f"Q={float(snap.Q):.4f} | t={float(snap.t_infer):.3f}s | "
                    f"nonzero={int(snap.weights_abs)}"
                )
            else:
                _, snap = PrunerUtils.evaluate_and_snapshot(
                    ctx,
                    backbone=backbone,
                    metric=self.iterator.metric,
                    average=self.iterator.average,
                )
                print(
                    f"[PIPE] STEP {self.iterations}: {pruner.shortname} "
                    f"(fallback) Q={float(snap.Q):.4f} | t={float(snap.t_infer):.3f}s | weights_abs={int(snap.weights_abs)}"
                )

        self.final_state = PrunerUtils.snapshot_state_dict(backbone)
        _, final_snap = PrunerUtils.evaluate_and_snapshot(
            ctx,
            backbone=backbone,
            metric=self.iterator.metric,
            average=self.iterator.average,
        )
        self.final_Q = float(final_snap.Q)
        self.final_t = float(final_snap.t_infer)
        self.final_weights_abs = int(final_snap.weights_abs)

        print(
            f"[PIPE] FINAL: Q={self.final_Q:.4f} | t={self.final_t:.3f}s | "
            f"weights_abs={self.final_weights_abs} | steps={self.iterations}"
        )

    def get_runner_steps(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for i, p in enumerate(self.steps, start=1):
            step = p.get_pruner_step(step_index=i)
            out.append(step.to_dict())
        return out
