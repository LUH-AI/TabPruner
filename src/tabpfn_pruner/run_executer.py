from __future__ import annotations

import threading
from typing import Callable, List, Optional, Tuple

from cli import CLI
from constants import ClassificationMetric, RegressionMetric, RunMode, SplitName
from context.base_context import BaseContext
from context.context_builder import ContextBuilder
from context.model_context import ModelContext, QualityResult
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
        """Initialise empty pipeline state and thread-tracking list."""
        self.pipeline: PrunerPipeline
        self.pipelines: List[Tuple[int, PrunerPipeline]] = []
        self.io: RunIO
        self.ctx: ModelContext
        self._save_threads: List[threading.Thread] = []
        self._save_errors: List[Exception] = []

    def _compute_qt_abs(self, base_quality_result: QualityResult, qt_pct: float) -> float:
        """Compute the absolute quality threshold by applying qt_pct degradation to the baseline metric."""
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

        raise ValueError(f"Unknown metric for QT computation: {metric}")

    def _get_outer_folds_to_run(self, cfg: RunConfig, total_outer: int) -> List[int]:
        """Return the list of outer fold indices to execute based on the runner_outer_fold setting."""
        runner_outer_fold = cfg.runner_outer_fold

        if runner_outer_fold is None or runner_outer_fold == -1:
            return list(range(total_outer))

        if runner_outer_fold < 0 or runner_outer_fold >= total_outer:
            raise ValueError(
                f"runner_outer_fold={runner_outer_fold} is invalid. "
                f"Allowed values are -1 or 0 to {total_outer - 1}."
            )

        return [runner_outer_fold]

    def _join_save_threads(self) -> None:
        """Wait for all background save threads to finish and clear the thread list."""
        threads, self._save_threads = self._save_threads, []
        for th in threads:
            th.join()
        if self._save_errors:
            errors, self._save_errors = self._save_errors, []
            raise RuntimeError("Saving a pipeline snapshot or its results failed.") from errors[0]

    def run(
        self,
        cfg: RunConfig,
        task: Optional[OpenMLTask] = None,
        on_step_finished: Optional[
            Callable[[PrunerPipeline, Optional[BasePruner], int, int], None]
        ] = None,
    ) -> None:
        """Execute the full pruning pipeline for all outer folds specified in cfg."""
        CLI.configure(verbose=cfg.debug_print)

        self.io = RunIO(cfg)
        self.io.create_run_dir()
        self.pipelines = []
        self._save_threads = []
        self._save_errors = []

        print(cfg)

        with self.io.logging_to_file():
            if cfg.mode in {RunMode.TASK, RunMode.TABARENA}:
                if cfg.openml_task_id is None:
                    raise ValueError(f"mode='{cfg.mode}' requires openml_task_id.")
                task = OpenMLTaskBuilder().build_task(cfg.openml_task_id)

            outer_folds_to_run = self._get_outer_folds_to_run(cfg, cfg.outer_fold)
            self.ctx = ContextBuilder.build_context(cfg, task=task, outer_fold_indices=outer_folds_to_run)

            if not cfg.baseline_only and not isinstance(self.ctx, BaseContext):
                raise ValueError("This model context does not support pruning; use baseline_only=True.")

            total_outer = len(self.ctx.outer_fold_runtimes)
            if total_outer <= 0:
                raise ValueError("No outer_fold_runtimes available.")

            print(
                f"[RUN] total_outer_folds={total_outer} | "
                f"runner_outer_fold={cfg.runner_outer_fold} | "
                f"execute={outer_folds_to_run}"
            )

            for runtime_idx, outer_idx in enumerate(outer_folds_to_run):
                print(f"\n{'=' * 80}")
                print(f"START OUTER FOLD {outer_idx + 1}/{cfg.outer_fold}")
                print(f"{'=' * 80}")

                self.ctx.active_outer_fold_idx = runtime_idx
                if isinstance(self.ctx, BaseContext):
                    self.ctx.reset_working_to_base()

                if cfg.baseline_only:
                    pipeline = PrunerPipeline(iterator=None)
                else:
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
                    """Keep at most one background save and retain each snapshot until it completes."""
                    self._join_save_threads()

                    def worker() -> None:
                        """Save the pipeline step, invoke the optional callback, and release the pruner model."""
                        try:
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
                        except Exception as error:
                            self._save_errors.append(error)
                            return

                        if pruner is not None:
                            pruner.clear_model()
                        elif not cfg.baseline_only:
                            pipeline_obj.base_model = None
                            pipeline_obj.base_pruning_state = None

                    th = threading.Thread(target=worker)
                    th.start()
                    self._save_threads.append(th)

                try:
                    pipeline.run(
                        ctx=self.ctx,
                        outer_fold_idx=outer_idx,
                        on_step_finished=handle_step_finished,
                        baseline_only=cfg.baseline_only,
                    )

                    self._join_save_threads()
                    if not cfg.baseline_only:
                        self.io.save_runner_config(pipeline, outer_idx)
                    self.io.save_final_model(pipeline, outer_idx)

                    self.pipeline = pipeline
                    self.pipelines.append((outer_idx, pipeline))

                    self._join_save_threads()
                    pipeline.clear_models()

                    print(f"[RUN] outer_fold={outer_idx} done")

                finally:
                    self._join_save_threads()
