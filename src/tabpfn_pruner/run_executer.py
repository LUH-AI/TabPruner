from typing import List, Optional, Tuple

from cli import CLI
from constants import ClassificationMetric, RegressionMetric, RunMode, SplitName
from context.base_context import BaseContext, QualityResult
from context.context_builder import ContextBuilder
from openml_task import OpenMLTask
from openml_task_builder import OpenMLTaskBuilder
from pipeline_builder import PipelineBuilder
from pruner_pipeline import PrunerPipeline
from run_config import RunConfig
from run_io import RunIO


class RunExecuter:
    """
    Main entry point to execute a pruning pipeline.
    """

    def __init__(self) -> None:
        self.pipeline: PrunerPipeline
        self.pipelines: List[Tuple[int, PrunerPipeline]] = []
        self.io: RunIO
        self.ctx: BaseContext

    def _compute_qt_abs(self, base_quality_result: QualityResult, qt_pct: float) -> float:
        qt_factor = qt_pct / 100.0
        metric = base_quality_result.metric_name.lower()

        if metric in {
            ClassificationMetric.ACCURACY,
            ClassificationMetric.F1,
            ClassificationMetric.AUC,
        }:
            return base_quality_result.metric_value * (1.0 - qt_factor)

        if metric in {
            ClassificationMetric.LOG_LOSS,
            RegressionMetric.MSE,
            RegressionMetric.RMSE,
            RegressionMetric.MAE,
        }:
            return base_quality_result.metric_value * (1.0 + qt_factor)

        raise ValueError(f"Unbekannte Metrik für QT-Berechnung: {metric}")

    def _get_outer_folds_to_run(self, cfg: RunConfig, total_outer: int) -> List[int]:
        runner_outer_fold = cfg.runner_outer_fold

        if runner_outer_fold is None or runner_outer_fold == -1:
            return list(range(total_outer))

        if runner_outer_fold < 0 or runner_outer_fold >= total_outer:
            raise ValueError(
                f"runner_outer_fold={runner_outer_fold} ist ungültig. "
                f"Erlaubt sind -1 oder Werte von 0 bis {total_outer - 1}."
            )

        return [runner_outer_fold]

    def run(self, cfg: RunConfig, task: Optional[OpenMLTask] = None) -> None:
        CLI.configure(verbose=cfg.debug_print)

        self.io = RunIO()
        self.io.create_run_dir()
        self.pipelines = []

        print(cfg)

        with self.io.logging_to_file():
            if cfg.mode in {RunMode.TASK, RunMode.TABARENA}:
                if cfg.openml_task_id is None:
                    raise ValueError(f"mode='{cfg.mode}' benötigt openml_task_id.")
                task = OpenMLTaskBuilder().build_task(cfg.openml_task_id)

            self.ctx = ContextBuilder.build_context(cfg, task=task)

            total_outer = len(self.ctx.outer_fold_runtimes)
            if total_outer <= 0:
                raise ValueError("Keine outer_fold_runtimes vorhanden.")

            outer_folds_to_run = self._get_outer_folds_to_run(cfg, total_outer)

            print(
                f"[RUN] total_outer_folds={total_outer} | "
                f"runner_outer_fold={cfg.runner_outer_fold} | "
                f"execute={outer_folds_to_run}"
            )

            for outer_idx in outer_folds_to_run:
                print(f"\n{'=' * 80}")
                print(f"START OUTER FOLD {outer_idx + 1}/{total_outer}")
                print(f"{'=' * 80}")

                self.ctx.active_outer_fold_idx = outer_idx
                self.ctx.reset_working_to_base()

                print("Compute baseline quality:")
                base_quality_result: QualityResult = self.ctx.compute_quality(SplitName.VAL)
                base_qt_abs = self._compute_qt_abs(base_quality_result, cfg.qt_pct)

                print(
                    f"[RUN] outer_fold={outer_idx} | "
                    f"baseline_Q={base_quality_result.metric_value:.6f} | "
                    f"baseline_t={base_quality_result.duration_time:.4f}s | "
                    f"QT_abs={base_qt_abs:.6f}"
                )

                pipeline = PipelineBuilder().build(cfg, ctx=self.ctx, qt_abs=base_qt_abs)
                pipeline.run(ctx=self.ctx)

                self.io.save_runner_config(cfg, pipeline, outer_idx)
                self.io.save_checkpoints(
                    cfg=cfg,
                    pipeline=pipeline,
                    pruning_state=pipeline.final_pruning_state,
                    outer_fold_idx=outer_idx,
                )
                self.io.save_final_model(pipeline, outer_idx)

                pipeline.clear_models()

                self.pipeline = pipeline
                self.pipelines.append((outer_idx, pipeline))

                print(f"[RUN] outer_fold={outer_idx} done")