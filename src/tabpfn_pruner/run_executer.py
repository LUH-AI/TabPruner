from typing import Optional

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
        self.io: RunIO
        self.ctx: BaseContext

    def run(self, cfg: RunConfig, task: Optional[OpenMLTask] = None) -> None:
        CLI.configure(verbose=cfg.debug_print)

        self.io = RunIO()
        self.io.create_run_dir()

        print(cfg)

        with self.io.logging_to_file():
            if cfg.mode in {RunMode.TASK, RunMode.TABARENA}:
                if cfg.openml_task_id is None:
                    raise ValueError(f"mode='{cfg.mode}' benötigt openml_task_id.")
                task = OpenMLTaskBuilder().build_task(cfg.openml_task_id)

            self.ctx = ContextBuilder.build_context(cfg, task=task)

            base_quality_result: QualityResult = self.ctx.compute_quality(SplitName.VAL)

            qt_factor = cfg.qt_pct / 100.0
            metric = base_quality_result.metric_name.lower()

            if metric in {
                ClassificationMetric.ACCURACY,
                ClassificationMetric.F1,
                ClassificationMetric.AUC,
            }:
                base_qt_abs = base_quality_result.metric_value * (1.0 - qt_factor)

            elif metric in {
                ClassificationMetric.LOG_LOSS,
                RegressionMetric.MSE,
                RegressionMetric.RMSE,
                RegressionMetric.MAE,
            }:
                base_qt_abs = base_quality_result.metric_value * (1.0 + qt_factor)

            else:
                raise ValueError(f"Unbekannte Metrik für QT-Berechnung: {metric}")

            self.pipeline = PipelineBuilder().build(cfg, ctx=self.ctx, qt_abs=base_qt_abs)
            self.pipeline.run(ctx=self.ctx)

            self.io.save_runner_config_if_needed(cfg, self.pipeline)
            self.io.save_final_model(self.pipeline)