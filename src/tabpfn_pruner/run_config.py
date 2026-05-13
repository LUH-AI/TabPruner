from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from constants import (
    ClassificationMetric,
    ContextName,
    IteratorType,
    QTAverage,
    RegressionMetric,
    RunMode,
)
from openml_task import OpenMLTask
from pruner.pruner_step import PrunerStep
from pruner_pipeline import PrunerPipeline


@dataclass
class RunConfig:
    qt_pct: float
    seed: int
    outer_fold: int
    inner_fold: int

    mode: str
    iterator: str

    openml_dataset_id: Optional[int] = None
    openml_task_id: Optional[int] = None
    tabarena_suite_id: Optional[int] = None

    pruners: List[str] = field(default_factory=list)
    metric_cl: Optional[str] = ClassificationMetric.ACCURACY
    metric_reg: Optional[str] = RegressionMetric.RMSE
    target_col: Optional[str] = None
    runner_outer_fold: Optional[int] = None

    up_attempts_per_width: int = 5
    sp_attempts_per_width: int = 5
    qt_avg: str = QTAverage.MACRO
    prepruner: Optional[str] = None
    iterations: Optional[int] = None
    explorer_min_intervals: int = 3
    explorer_max_depth: int = 2
    max_intervals_limit: int = 100
    pipeline_order: Optional[List[str]] = None
    pipeline_steps: Optional[List[PrunerStep]] = None
    runner: Optional[str] = None
    debug_print: bool = True
    context: str = ContextName.TABPFN2
    storage_mode: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        params = asdict(self)
        lines = [f"  {k}: {v}" for k, v in params.items()]
        return "RunConfig:\n" + "\n".join(lines)

    @property
    def has_explicit_pipeline(self) -> bool:
        return self.pipeline_steps is not None

    def get_task_metric(self, openml_task: OpenMLTask) -> str:
        if openml_task.dataset_type == 2:
            if self.metric_reg is None:
                raise ValueError("metric_reg ist nicht gesetzt.")
            return self.metric_reg

        if openml_task.dataset_type == 1:
            if self.metric_cl is None:
                raise ValueError("metric_cl ist nicht gesetzt.")
            return self.metric_cl

        raise ValueError(f"Unbekannter dataset_type: {openml_task.dataset_type}")

    def validate(self) -> None:
        self._validate_mode_requirements()

        if self.mode == RunMode.RESTORE:
            self._validate_restore_requirements()
            return

        self._validate_iterator_requirements()

    def _validate_mode_requirements(self) -> None:
        if self.mode == RunMode.TABARENA:
            if self.tabarena_suite_id is None:
                raise ValueError("mode='tabarena' benötigt tabarena_suite_id.")
            if self.openml_task_id is None:
                raise ValueError("mode='tabarena' benötigt openml_task_id.")
            return

        if self.mode == RunMode.TASK:
            if self.openml_task_id is None:
                raise ValueError("mode='task' benötigt openml_task_id.")
            return

        if self.mode == RunMode.DATASET:
            if self.openml_dataset_id is None:
                raise ValueError("mode='dataset' benötigt openml_dataset_id.")
            return

        if self.mode == RunMode.RUNNER:
            if self.runner is None:
                raise ValueError("mode='runner' benötigt runner.")
            if not self.pipeline_steps:
                raise ValueError("mode='runner' benötigt pipeline_steps.")
            return

        if self.mode == RunMode.RESTORE:
            if self.openml_dataset_id is None:
                raise ValueError("mode='restore' benötigt openml_dataset_id.")
            if not self.context:
                raise ValueError("mode='restore' benötigt context.")
            return

        raise ValueError(f"Unbekannter mode: {self.mode}")

    def _validate_restore_requirements(self) -> None:
        if self.context not in ContextName.ALL:
            raise ValueError(
                f"Ungültiger context für restore: {self.context!r}. "
                f"Erlaubt sind: {sorted(ContextName.ALL)}"
            )

        if self.metric_cl is None and self.metric_reg is None:
            raise ValueError("mode='restore' benötigt mindestens metric_cl oder metric_reg.")

    def _validate_iterator_requirements(self) -> None:
        if self.iterator == IteratorType.FIXED:
            if not self.pipeline_order:
                raise ValueError("iterator='fixed' benötigt pipeline_order.")
            return

        if self.iterator == IteratorType.SEARCH:
            if not self.pruners:
                raise ValueError("iterator='search' benötigt mindestens einen Pruner.")
            return

        if self.iterator == IteratorType.RUNNER:
            if not self.pipeline_steps:
                raise ValueError("iterator='runner' benötigt pipeline_steps.")
            return

        raise ValueError(f"Unbekannter iterator: {self.iterator}")

    def to_runner_json(self, pipeline: PrunerPipeline) -> Dict[str, Any]:
        parameters = {
            "mode": self.mode,
            "seed": self.seed,
            "outer_fold": self.outer_fold,
            "inner_fold": self.inner_fold,
            "runner_outer_fold": self.runner_outer_fold,
            "openml_task_id": self.openml_task_id,
            "openml_dataset_id": self.openml_dataset_id,
            "tabarena_suite_id": self.tabarena_suite_id,
            "target_col": self.target_col,
            "metric_cl": self.metric_cl,
            "metric_reg": self.metric_reg,
            "qt_pct": self.qt_pct,
            "qt_avg": self.qt_avg,
            "pipeline_order": self.pipeline_order,
            "iterations": len(pipeline.steps),
            "pruners": self.pruners,
            "iterator": IteratorType.RUNNER,
            "prepruner": self.prepruner,
            "explorer_min_intervals": self.explorer_min_intervals,
            "explorer_max_depth": self.explorer_max_depth,
            "max_intervals_limit": self.max_intervals_limit,
            "up_attempts_per_width": self.up_attempts_per_width,
            "sp_attempts_per_width": self.sp_attempts_per_width,
            "debug_print": self.debug_print,
            "context": self.context,
            "storage_mode": self.storage_mode,
        }

        pipeline_steps = [asdict(step) for step in pipeline.get_runner_steps()]

        return {
            "parameters": parameters,
            "pipeline_steps": pipeline_steps,
        }