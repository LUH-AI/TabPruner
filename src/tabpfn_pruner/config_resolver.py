from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from app_config import AppConfig
from constants import IteratorType, PrunerName, RunMode
from openml_task import OpenMLTask
from openml_task_builder import OpenMLTaskBuilder
from pruner.pruner_step import (
    IntervalPrunerStep,
    PrunerStep,
    TransformerBlockPrunerStep,
)
from run_config import RunConfig


class ConfigResolver:
    def resolve(self, app_cfg: AppConfig) -> RunConfig:
        """Resolve an AppConfig into a fully populated and validated RunConfig."""
        mode = app_cfg.start.mode

        if mode == RunMode.RUNNER:
            return self.resolve_runner_from_path(app_cfg.start.runner_path)

        cfg = RunConfig(
            qt_pct=app_cfg.run.qt_pct,
            seed=app_cfg.run.seed,
            outer_fold=app_cfg.run.outer_fold,
            inner_fold=app_cfg.run.inner_fold,
            runner_outer_fold=app_cfg.run.runner_outer_fold,
            mode=mode,
            iterator=app_cfg.run.iterator,
            baseline_only=app_cfg.run.baseline_only,
            openml_dataset_id=app_cfg.start.openml_dataset_id,
            openml_task_id=app_cfg.start.openml_task_id,
            tabarena_suite_id=app_cfg.start.tabarena_suite_id,
            pruners=list(app_cfg.run.pruners),
            metric_cl=app_cfg.run.metric_cl,
            metric_reg=app_cfg.run.metric_reg,
            target_col=app_cfg.run.target_col,
            up_attempts_per_width=app_cfg.run.up_attempts_per_width,
            sp_attempts_per_width=app_cfg.run.sp_attempts_per_width,
            qt_avg=app_cfg.run.qt_avg,
            prepruner=app_cfg.run.prepruner,
            iterations=app_cfg.run.iterations,
            explorer_min_intervals=app_cfg.run.explorer_min_intervals,
            explorer_max_depth=app_cfg.run.explorer_max_depth,
            max_intervals_limit=app_cfg.run.max_intervals_limit,
            pipeline_order=app_cfg.run.pipeline_order,
            pipeline_steps=None,
            runner=None,
            debug_print=app_cfg.run.debug_print,
            context=app_cfg.run.context,
            storage_mode=list(app_cfg.run.storage_mode),
        )

        if mode == RunMode.RESTORE:
            self._apply_restore_mode(cfg)
            cfg.validate()
            return cfg

        if mode == RunMode.DATASET:
            self._apply_dataset_mode(cfg)
            cfg.validate()
            return cfg

        if mode == RunMode.TASK:
            self._apply_task_mode(cfg)
            cfg.validate()
            return cfg

        if mode == RunMode.TABARENA:
            self._apply_tabarena_mode(cfg)
            cfg.validate()
            return cfg

        raise ValueError(f"Unknown mode: {mode}")

    def _apply_restore_mode(self, cfg: RunConfig) -> None:
        """Clear fields that are irrelevant in restore mode and validate required ones."""
        cfg.tabarena_suite_id = None
        cfg.openml_task_id = None
        cfg.runner = None
        cfg.pipeline_steps = None

        if cfg.openml_dataset_id is None:
            raise ValueError("mode='restore' requires openml_dataset_id.")

        if cfg.context is None:
            raise ValueError("mode='restore' requires context.")

    def _apply_dataset_mode(self, cfg: RunConfig) -> None:
        """Clear task- and suite-related fields when running in dataset mode."""
        cfg.tabarena_suite_id = None
        cfg.openml_task_id = None

    def _apply_task_mode(self, cfg: RunConfig) -> None:
        """Resolve an OpenML task by its ID and populate the cfg with its metadata."""
        if cfg.openml_task_id is None:
            raise ValueError("mode='task' requires openml_task_id.")

        cfg.tabarena_suite_id = None
        self._clear_task_bound_fields(cfg)

        task = OpenMLTaskBuilder().build_task(cfg.openml_task_id)
        self._apply_task_to_cfg(cfg, task)

    def _apply_tabarena_mode(self, cfg: RunConfig) -> None:
        """Validate tabarena requirements and populate cfg from the referenced OpenML task."""
        if cfg.tabarena_suite_id is None:
            raise ValueError("mode='tabarena' requires tabarena_suite_id.")
        if cfg.openml_task_id is None:
            raise ValueError("mode='tabarena' requires openml_task_id.")

        self._clear_task_bound_fields(cfg)

        task = OpenMLTaskBuilder().build_task(cfg.openml_task_id)
        self._apply_task_to_cfg(cfg, task)

    @staticmethod
    def _clear_task_bound_fields(cfg: RunConfig) -> None:
        """Set all fields that are derived from an OpenML task to None."""
        cfg.openml_dataset_id = None
        cfg.target_col = None
        cfg.metric_cl = None
        cfg.metric_reg = None

    @staticmethod
    def _apply_task_to_cfg(cfg: RunConfig, task: OpenMLTask) -> None:
        """Copy dataset ID, target column, and metrics from an OpenMLTask into the config."""
        cfg.openml_dataset_id = task.openml_dataset_id
        cfg.target_col = task.target_col
        cfg.metric_cl = task.metric_cl
        cfg.metric_reg = task.metric_reg

    def resolve_runner_from_path(self, runner_path: Optional[str]) -> RunConfig:
        """Load a runner JSON file from disk and construct a validated RunConfig from it."""
        if runner_path is None:
            raise ValueError("mode='runner' requires runner_path.")

        abs_path = os.path.abspath(runner_path)
        if not os.path.isfile(abs_path):
            raise ValueError(f"Runner file not found: {abs_path}")

        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        params = data["parameters"]
        pipeline_steps = self._parse_runner_steps(data)

        cfg = RunConfig(
            qt_pct=float(params["qt_pct"]),
            seed=int(params["seed"]),
            outer_fold=int(params["outer_fold"]),
            inner_fold=int(params["inner_fold"]),
            runner_outer_fold=int(params["runner_outer_fold"]),
            mode=RunMode.RUNNER,
            iterator=IteratorType.RUNNER,
            openml_dataset_id=self._parse_optional_int(params.get("openml_dataset_id")),
            openml_task_id=self._parse_optional_int(params.get("openml_task_id")),
            tabarena_suite_id=self._parse_optional_int(params.get("tabarena_suite_id")),
            pruners=self._parse_csv_or_list_upper(params.get("pruners")),
            metric_cl=self._parse_optional_lower(params.get("metric_cl")),
            metric_reg=self._parse_optional_lower(params.get("metric_reg")),
            target_col=self._parse_optional_str(params.get("target_col")),
            up_attempts_per_width=int(params["up_attempts_per_width"]),
            sp_attempts_per_width=int(params["sp_attempts_per_width"]),
            qt_avg=str(params["qt_avg"]).strip().lower(),
            prepruner=self._parse_optional_upper(params.get("prepruner")),
            iterations=self._parse_optional_int(params.get("iterations")),
            explorer_min_intervals=int(params["explorer_min_intervals"]),
            explorer_max_depth=int(params["explorer_max_depth"]),
            max_intervals_limit=int(params["max_intervals_limit"]),
            pipeline_order=self._parse_csv_or_list_upper(params.get("pipeline_order")),
            pipeline_steps=pipeline_steps,
            runner=abs_path,
            debug_print=True,
            context=str(params["context"]).strip(),
            storage_mode=params.get("storage_mode"),
        )

        cfg.validate()
        return cfg

    @staticmethod
    def _parse_optional_int(raw: Any) -> Optional[int]:
        """Return raw converted to int, or None if raw is None."""
        if raw is None:
            return None
        return int(raw)

    @staticmethod
    def _parse_optional_str(raw: Any) -> Optional[str]:
        """Return raw stripped as a string, or None if raw is None or blank."""
        if raw is None:
            return None
        value = str(raw).strip()
        return value or None

    @staticmethod
    def _parse_optional_lower(raw: Any) -> Optional[str]:
        """Return raw as a lower-cased stripped string, or None if raw is None or blank."""
        if raw is None:
            return None
        value = str(raw).strip().lower()
        return value or None

    @staticmethod
    def _parse_optional_upper(raw: Any) -> Optional[str]:
        """Return raw as an upper-cased stripped string, or None if raw is None or blank."""
        if raw is None:
            return None
        value = str(raw).strip().upper()
        return value or None

    @staticmethod
    def _parse_csv_or_list_upper(raw: Any) -> List[str]:
        """Parse a comma-separated string or list into an upper-cased list of non-empty strings."""
        if raw is None:
            return []

        if isinstance(raw, list):
            return [str(x).strip().upper() for x in raw if str(x).strip()]

        if isinstance(raw, str):
            return [part.strip().upper() for part in raw.split(",") if part.strip()]

        raise ValueError("Expected list or comma-separated string.")

    @staticmethod
    def _parse_runner_steps(data: Dict[str, Any]) -> List[PrunerStep]:
        """Deserialise the pipeline_steps list from a runner JSON dict into PrunerStep objects."""
        raw = data.get("pipeline_steps")
        if raw is None:
            raise ValueError("Runner file contains no pipeline_steps.")

        steps: List[PrunerStep] = []

        for i, entry in enumerate(raw, start=1):
            step_index = int(entry.get("step_index", entry.get("step", i)))
            shortname = str(entry["shortname"]).strip().upper()

            if shortname == PrunerName.TBP:
                steps.append(
                    TransformerBlockPrunerStep(
                        step_index=step_index,
                        shortname=PrunerName.TBP,
                        removed_indices=[int(x) for x in entry.get("removed_indices", [])],
                    )
                )
                continue

            if shortname in {PrunerName.UP_INT, PrunerName.SP_INT}:
                steps.append(
                    IntervalPrunerStep(
                        step_index=step_index,
                        shortname=shortname,
                        seed=int(entry["seed"]),
                        intervals=[str(x) for x in entry["intervals"]],
                    )
                )
                continue

            raise ValueError(f"Unknown runner step: {shortname}")

        return steps
