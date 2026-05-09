from __future__ import annotations

import threading
from typing import Callable, List, Optional, Tuple

from cli import CLI
from constants import ClassificationMetric, RegressionMetric, RunMode, SplitName
from context.base_context import BaseContext, QualityResult
from context.context_builder import ContextBuilder
from context.tabiclv2_context import TabICLv2_Context
from openml_task import OpenMLTask
from openml_task_builder import OpenMLTaskBuilder
from pipeline_builder import PipelineBuilder
from pruner.base_pruner import BasePruner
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
        self._save_threads: List[threading.Thread] = []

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

    def _join_save_threads(self) -> None:
        for th in self._save_threads:
            th.join()
        self._save_threads.clear()

    def run(
        self,
        cfg: RunConfig,
        task: Optional[OpenMLTask] = None,
        on_step_finished: Optional[
            Callable[[PrunerPipeline, Optional[BasePruner], int, int], None]
        ] = None,
    ) -> None:
        CLI.configure(verbose=cfg.debug_print)

        self.io = RunIO(cfg)
        self.io.create_run_dir()
        self.pipelines = []
        self._save_threads = []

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

                def handle_step_finished(
                    pipeline_obj: PrunerPipeline,
                    pruner: Optional[BasePruner],
                    global_step: int,
                    outer_fold_idx: int,
                ) -> None:
                    def worker() -> None:
                        self.io.save_pipeline_step(
                            pipeline=pipeline_obj,
                            pruner=pruner,
                            global_step=global_step,
                            outer_fold_idx=outer_fold_idx,
                        )

                        if on_step_finished is not None:
                            on_step_finished(
                                pipeline=pipeline_obj,
                                pruner=pruner,
                                global_step=global_step,
                                outer_fold_idx=outer_fold_idx,
                            )
                        
                        if pruner is not None:
                            pruner.clear_model()

                    th = threading.Thread(target=worker)
                    th.start()
                    self._save_threads.append(th)

                try:
                    pipeline.run(
                        ctx=self.ctx,
                        outer_fold_idx=outer_idx,
                        on_step_finished=handle_step_finished,
                    )

                    self.io.save_runner_config(pipeline, outer_idx)
                    self.io.save_final_model(pipeline, outer_idx)

                    self.pipeline = pipeline
                    self.pipelines.append((outer_idx, pipeline))

                    self._join_save_threads()
                    pipeline.clear_models()

                    print(f"[RUN] outer_fold={outer_idx} done")

                finally:
                    self._join_save_threads()