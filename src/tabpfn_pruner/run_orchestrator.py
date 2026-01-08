from __future__ import annotations

import time
from typing import Tuple

from cli_config import RunConfig
from pruner_utils import ModelSnapshot, PrunerUtils, TabPFNContext, QualityResult
from pipeline_builder import PipelineBuilder
from cli_utils import CLI


class RunOrchestrator:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg

    def prepare_context(self) -> Tuple[TabPFNContext, int]:
        ctx: TabPFNContext = PrunerUtils.init_tabpfn(
            openml_id=self.cfg.openml_id,
            target_col=self.cfg.target_col,
            split_pct=self.cfg.split_pct,
            random_state=42,
            device=None,
        )

        backbone = PrunerUtils.find_backbone_in_classifier(ctx.clf)
        base_nonzero = PrunerUtils.get_current_weights_active_abs(backbone)

        print(f"Ausgangszustand: nonzero_total={base_nonzero}")
        print("=" * 60)

        PrunerUtils.print_prunable_weights(backbone)
        print("=" * 60)

        return ctx, int(base_nonzero)

    def evaluate_baseline(self, ctx: TabPFNContext) -> tuple[QualityResult, float, ModelSnapshot]:
        backbone = PrunerUtils.find_backbone_in_classifier(ctx.clf)

        base, base_snapshot = PrunerUtils.evaluate_and_snapshot(
            ctx,
            backbone=backbone,
            metric=self.cfg.metric,
            average=self.cfg.qt_avg,
        )

        qt_abs = base.metric_value * (1.0 - self.cfg.qt_pct / 100.0)

        print(
            f"{base.metric_name.upper()}0={base.metric_value:.4f} | "
            f"{base.metric_name.upper()}_abs={qt_abs:.4f} | "
            f"t_infer_base={base_snapshot.t_infer_val:.3f}s | "
            f"w_abs={base_snapshot.weights_abs} | "
            f"w_prunable={base_snapshot.weights_prunable} | "
            f"s_abs={base_snapshot.structs_abs} | "
            f"s_prunable={base_snapshot.structs_prunable}"
        )

        return base, qt_abs, base_snapshot

    def run_pipeline(self, ctx: TabPFNContext, qt_abs: float):
        pipeline = PipelineBuilder().build(self.cfg, ctx=ctx, qt_abs=qt_abs)

        CLI.start_keyboard_monitor(
            lambda: (
                pipeline.request_stop()
                if hasattr(pipeline, "request_stop")
                else setattr(pipeline, "stop_requested", True)
            )
        )

        print("Pipeline gestartet. Zum Abbrechen 'q' + Enter eingeben (Bestätigung mit 'y').")
        pipeline.run(ctx=ctx)
        return pipeline
