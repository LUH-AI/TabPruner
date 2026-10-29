from __future__ import annotations

import json
import os
import tempfile
import uuid
from copy import deepcopy
from typing import Any, Dict, List, Optional

import yaml

from app_config import AppConfig
from constants import RunMode
from openml_task_builder import OpenMLTaskBuilder


class ExperimenterBuilder:
    def build_effective_app_cfg(
        self,
        base_app_cfg: AppConfig,
        parameters: Dict[str, Any],
    ) -> AppConfig:
        """Merge PyExperimenter row parameters into a deep copy of the base AppConfig."""
        app_cfg = deepcopy(base_app_cfg)

        mode = app_cfg.start.mode
        if mode == RunMode.RUNNER:
            return app_cfg

        self._apply_experimenter_as_primary_source(app_cfg, parameters)
        self._apply_mode_special_case(app_cfg)

        return app_cfg

    def build_effective_pyexperimenter_config(
        self,
        app_cfg: AppConfig,
        pyexperimenter_config_path: str,
    ) -> str:
        """Return a path to a (possibly rewritten) PyExperimenter YAML config adjusted for the active run mode."""
        mode = app_cfg.start.mode

        cfg = self._load_yaml(pyexperimenter_config_path)
        keyfields = cfg["PY_EXPERIMENTER"]["Database"]["table"]["keyfields"]
        baseline_values = keyfields.get("baseline_only", {}).get("values", [])
        if app_cfg.run.baseline_only or any(self._parse_bool(value) for value in baseline_values):
            self._validate_baseline_keyfields(keyfields)

        if mode == RunMode.RUNNER:
            runner_path = app_cfg.start.runner_path
            if runner_path is None:
                raise ValueError("mode='runner' requires runner_path in config.yml.")

            return self._inject_runner_parameters(
                pyexperimenter_config_path=pyexperimenter_config_path,
                runner_path=str(runner_path),
            )

        if mode == RunMode.TASK:
            self._neutralize_task_bound_keyfields(keyfields)
            return self._write_temp_yaml(cfg, "task_mode_")

        if mode == RunMode.TABARENA:
            return self._inject_tabarena_task_ids(
                app_cfg=app_cfg,
                pyexperimenter_config_path=pyexperimenter_config_path,
            )

        return pyexperimenter_config_path

    @staticmethod
    def _validate_baseline_keyfields(keyfields: Dict[str, Any]) -> None:
        """Reject pruning grids before PyExperimenter creates baseline experiments."""
        pruning_fields = {
            "qt_pct", "inner_fold", "prepruner", "pipeline_order", "pruners",
            "iterator", "iterations", "explorer_min_intervals", "explorer_max_depth",
            "up_attempts_per_width", "sp_attempts_per_width", "max_intervals_limit",
        }
        unexpected = sorted(pruning_fields.intersection(keyfields))
        if unexpected:
            raise ValueError(
                "Baseline experiments must not contain pruning keyfields: "
                + ", ".join(unexpected)
                + ". Use config/tabpfn_baselines.yml or config/tabpfn_baselines_hard.yml."
            )
        if keyfields.get("baseline_only", {}).get("values") != [1]:
            raise ValueError("Baseline experiments require baseline_only values: [1].")

    def _apply_experimenter_as_primary_source(
        self,
        app_cfg: AppConfig,
        parameters: Dict[str, Any],
    ) -> None:
        """Overwrite AppConfig fields with any non-None values found in the parameters dict."""
        start = app_cfg.start
        run = app_cfg.run

        if "baseline_only" in parameters and parameters["baseline_only"] is not None:
            run.baseline_only = self._parse_bool(parameters["baseline_only"])

        if "openml_task_id" in parameters and parameters["openml_task_id"] is not None:
            start.openml_task_id = int(parameters["openml_task_id"])

        if "openml_dataset_id" in parameters and parameters["openml_dataset_id"] is not None:
            start.openml_dataset_id = int(parameters["openml_dataset_id"])

        if "runner_path" in parameters and parameters["runner_path"] is not None:
            start.runner_path = str(parameters["runner_path"]).strip()

        if "qt_pct" in parameters and parameters["qt_pct"] is not None:
            run.qt_pct = float(parameters["qt_pct"])

        if "seed" in parameters and parameters["seed"] is not None:
            run.seed = int(parameters["seed"])

        if "outer_fold" in parameters and parameters["outer_fold"] is not None:
            run.outer_fold = int(parameters["outer_fold"])
        
        if "inner_fold" in parameters and parameters["inner_fold"] is not None:
            run.inner_fold = int(parameters["inner_fold"])

        if "runner_outer_fold" in parameters and parameters["runner_outer_fold"] is not None:
            run.runner_outer_fold = int(parameters["runner_outer_fold"])

        if "iterations" in parameters and parameters["iterations"] is not None:
            run.iterations = int(parameters["iterations"])

        if "iterator" in parameters and parameters["iterator"] is not None:
            run.iterator = str(parameters["iterator"]).strip().lower()

        if "pruners" in parameters and parameters["pruners"] is not None:
            run.pruners = self._parse_csv_or_list_upper(parameters["pruners"])

        if "pipeline_order" in parameters and parameters["pipeline_order"] is not None:
            run.pipeline_order = self._parse_csv_or_list_upper(parameters["pipeline_order"])

        if "prepruner" in parameters and parameters["prepruner"] is not None:
            run.prepruner = str(parameters["prepruner"]).strip().upper()

        if "target_col" in parameters and parameters["target_col"] is not None:
            value = str(parameters["target_col"]).strip()
            run.target_col = value or None

        if "metric_cl" in parameters and parameters["metric_cl"] is not None:
            run.metric_cl = str(parameters["metric_cl"]).strip().lower()

        if "metric_reg" in parameters and parameters["metric_reg"] is not None:
            run.metric_reg = str(parameters["metric_reg"]).strip().lower()

        if "up_attempts_per_width" in parameters and parameters["up_attempts_per_width"] is not None:
            run.up_attempts_per_width = int(parameters["up_attempts_per_width"])

        if "sp_attempts_per_width" in parameters and parameters["sp_attempts_per_width"] is not None:
            run.sp_attempts_per_width = int(parameters["sp_attempts_per_width"])

        if "qt_avg" in parameters and parameters["qt_avg"] is not None:
            run.qt_avg = str(parameters["qt_avg"]).strip().lower()

        if "explorer_min_intervals" in parameters and parameters["explorer_min_intervals"] is not None:
            run.explorer_min_intervals = int(parameters["explorer_min_intervals"])

        if "explorer_max_depth" in parameters and parameters["explorer_max_depth"] is not None:
            run.explorer_max_depth = int(parameters["explorer_max_depth"])

        if "max_intervals_limit" in parameters and parameters["max_intervals_limit"] is not None:
            run.max_intervals_limit = int(parameters["max_intervals_limit"])

        if "debug_print" in parameters and parameters["debug_print"] is not None:
            run.debug_print = self._parse_bool(parameters["debug_print"])

        if "context" in parameters and parameters["context"] is not None:
            run.context = str(parameters["context"]).strip()

        if "storage_mode" in parameters and parameters["storage_mode"] is not None:
            run.storage_mode = self._parse_storage_mode(parameters["storage_mode"])

    def _apply_mode_special_case(self, app_cfg: AppConfig) -> None:
        """Clear mode-irrelevant fields in the AppConfig based on the active run mode."""
        mode = app_cfg.start.mode

        if mode == RunMode.DATASET:
            app_cfg.start.tabarena_suite_id = None
            app_cfg.start.openml_task_id = None
            return

        if mode == RunMode.TASK:
            app_cfg.start.tabarena_suite_id = None
            app_cfg.start.openml_dataset_id = None
            app_cfg.run.target_col = None
            app_cfg.run.metric_cl = None
            app_cfg.run.metric_reg = None
            return

        if mode == RunMode.TABARENA:
            app_cfg.start.openml_dataset_id = None
            app_cfg.run.target_col = None
            app_cfg.run.metric_cl = None
            app_cfg.run.metric_reg = None
            return

        if mode == RunMode.RUNNER:
            return

        raise ValueError(f"Unknown mode: {mode}")

    def _inject_tabarena_task_ids(
        self,
        app_cfg: AppConfig,
        pyexperimenter_config_path: str,
    ) -> str:
        """Inject all task IDs of a TabArena suite into the YAML keyfields and write a temp file."""
        cfg = self._load_yaml(pyexperimenter_config_path)

        keyfields = cfg["PY_EXPERIMENTER"]["Database"]["table"]["keyfields"]

        suite_id = app_cfg.start.tabarena_suite_id
        if suite_id is None:
            raise ValueError("mode='tabarena' requires tabarena_suite_id.")

        task_ids = OpenMLTaskBuilder().get_task_ids_from_suite(suite_id)
        keyfields["openml_task_id"]["values"] = [int(task_id) for task_id in task_ids]

        self._neutralize_task_bound_keyfields(keyfields)

        return self._write_temp_yaml(cfg, "tabarena_suite_")

    def _inject_runner_parameters(
        self,
        pyexperimenter_config_path: str,
        runner_path: str,
    ) -> str:
        """Load a runner JSON file and inject its parameters as keyfield values into a temp YAML config."""
        cfg = self._load_yaml(pyexperimenter_config_path)

        keyfields = cfg["PY_EXPERIMENTER"]["Database"]["table"]["keyfields"]

        if not runner_path:
            raise ValueError("mode='runner' with py_experimenter requires runner_path.")

        if not os.path.isfile(runner_path):
            raise ValueError(f"Runner file not found: {runner_path}")

        with open(runner_path, "r", encoding="utf-8") as f:
            runner_data = json.load(f)

        params = runner_data["parameters"]

        if "run_id" in keyfields:
            keyfields["run_id"]["values"] = [str(uuid.uuid4())]

        if "runner_path" in keyfields:
            keyfields["runner_path"]["values"] = [runner_path]

        for key, value in params.items():
            if key == "run_id":
                continue
            if key not in keyfields:
                continue

            keyfields[key]["values"] = [self._normalize_yaml_value_for_pyexperimenter(value)]

        return self._write_temp_yaml(cfg, "runner_mode_")

    @staticmethod
    def _neutralize_task_bound_keyfields(keyfields: Dict[str, Any]) -> None:
        """Set the values of task-derived keyfields to [None] so they are ignored by PyExperimenter."""
        for key in ["openml_dataset_id", "target_col", "metric_cl", "metric_reg"]:
            if key in keyfields:
                keyfields[key]["values"] = [None]

    @staticmethod
    def _load_yaml(path: str) -> Dict[str, Any]:
        """Read and parse a YAML file at path and return its contents as a dict."""
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _write_temp_yaml(data: Dict[str, Any], prefix: str) -> str:
        """Serialise data to a named temporary YAML file and return its path."""
        fd, path = tempfile.mkstemp(prefix=prefix, suffix=".yml")
        os.close(fd)

        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)

        return path

    @staticmethod
    def _normalize_yaml_value_for_pyexperimenter(value: Any) -> Any:
        """Convert a list to a comma-joined string so it can be stored as a single YAML scalar."""
        if isinstance(value, list):
            return ",".join(str(x) for x in value)
        return value

    @staticmethod
    def _parse_csv_or_list_upper(raw: Any) -> List[str]:
        """Parse a comma-separated string or list into an upper-cased list of non-empty strings."""
        if isinstance(raw, list):
            return [str(x).strip().upper() for x in raw if str(x).strip()]

        if isinstance(raw, str):
            return [part.strip().upper() for part in raw.split(",") if part.strip()]

        raise ValueError("Experimenter parameter expected list or comma-separated string.")

    @staticmethod
    def _parse_storage_mode(raw: Any) -> List[str]:
        """Parse a comma-separated string or list into a lower-cased list of storage mode names."""
        if isinstance(raw, list):
            return [str(x).strip().lower() for x in raw if str(x).strip()]

        if isinstance(raw, str):
            return [part.strip().lower() for part in raw.split(",") if part.strip()]

        raise ValueError("Experimenter parameter 'storage_mode' expected list or comma-separated string.")

    @staticmethod
    def _parse_bool(raw: Any) -> bool:
        """Convert a raw value (bool, int, or truthy/falsy string) to a Python bool."""
        if isinstance(raw, bool):
            return raw

        value = str(raw).strip().lower()
        if value in {"1", "true", "yes", "y"}:
            return True
        if value in {"0", "false", "no", "n"}:
            return False

        raise ValueError(f"Invalid bool value: {raw!r}")
