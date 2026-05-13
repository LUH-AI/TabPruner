# openml_task_builder.py
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import openml
from openml.study.study import OpenMLBenchmarkSuite

from constants import ClassificationMetric, DatasetType, RegressionMetric
from openml_task import OpenMLTask
from paths import project_path


class OpenMLTaskBuilder:
    def get_task_ids_from_suite(self, suite_id: int) -> List[int]:
        """Return the list of integer task IDs belonging to the given OpenML benchmark suite."""
        suite = self._load_suite(int(suite_id))
        #return [363621] #[363621, 363629] Reg: 363625
        return [int(task_id) for task_id in suite.tasks]

    def build_task(self, openml_task_id: int) -> OpenMLTask:
        """Build an OpenMLTask from the cache or by fetching metadata from OpenML, then cache and return it."""
        task_id = int(openml_task_id)

        cache = self._load_tasks_cache()
        cache_key = str(task_id)

        if cache_key in cache:
            data = cache[cache_key]
            return OpenMLTask(
                openml_task_id=int(data["openml_task_id"]),
                openml_dataset_id=int(data["openml_dataset_id"]),
                openml_dataset_name=str(data["openml_dataset_name"]),
                target_col=str(data["target_col"]),
                dataset_type=int(data["dataset_type"]),
                num_classes=int(data["num_classes"]) if data.get("num_classes") is not None else None,
                metric_cl=data.get("metric_cl"),
                metric_reg=data.get("metric_reg"),
            )

        openml_task = self._build_task_from_openml(task_id)
        cache[cache_key] = {
                "openml_task_id": int(openml_task.openml_task_id),
                "openml_dataset_id": int(openml_task.openml_dataset_id),
                "openml_dataset_name": str(openml_task.openml_dataset_name),
                "target_col": str(openml_task.target_col),
                "dataset_type": int(openml_task.dataset_type),
                "num_classes": openml_task.num_classes,
                "metric_cl": openml_task.metric_cl,
                "metric_reg": openml_task.metric_reg,
            }
        self._save_tasks_cache(cache)
        return openml_task

    @classmethod
    def _load_suite(cls, suite_id: int) -> OpenMLBenchmarkSuite:
        """Load an OpenML benchmark suite from a local pickle cache or download and cache it if absent."""
        path = cls._suite_cache_path(suite_id)
        print("Saving suite to:", path.resolve())

        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f)

        suite = openml.study.get_suite(suite_id)

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(suite, f)

        return suite

    def _build_task_from_openml(self, task_id: int) -> OpenMLTask:
        """Fetch task and dataset metadata from OpenML and construct a fully populated OpenMLTask object."""
        task = openml.tasks.get_task(task_id)
        dataset = openml.datasets.get_dataset(task.dataset_id)

        target_col = self._extract_target_name(task, dataset)
        dataset_type = self._infer_dataset_type(task)
        num_classes = self._extract_num_classes(dataset, dataset_type)

        metric_cl = None
        metric_reg = None

        if dataset_type == DatasetType.CLASSIFICATION:
            if num_classes == 2:
                metric_cl = ClassificationMetric.AUC
            else:
                metric_cl = ClassificationMetric.LOG_LOSS
        elif dataset_type == DatasetType.REGRESSION:
            metric_reg = RegressionMetric.RMSE
        else:
            raise ValueError(f"Unknown dataset_type for task {task_id}: {dataset_type}")

        return OpenMLTask(
            openml_task_id=int(task_id),
            openml_dataset_id=int(task.dataset_id),
            openml_dataset_name=str(dataset.name),
            target_col=str(target_col),
            dataset_type=int(dataset_type),
            num_classes=num_classes,
            metric_cl=metric_cl,
            metric_reg=metric_reg,
        )

    @staticmethod
    def _extract_target_name(task: Any, dataset: Any) -> str:
        """Return the target column name from the task or dataset, raising ValueError if neither provides one."""
        target_name = getattr(task, "target_name", None)
        if target_name is not None and str(target_name).strip():
            return str(target_name)

        default_target = getattr(dataset, "default_target_attribute", None)
        if default_target is not None and str(default_target).strip():
            return str(default_target)

        raise ValueError(f"Could not determine target column for task {task.task_id}.")

    @staticmethod
    def _infer_dataset_type(task: Any) -> int:
        """Determine whether a task is classification or regression by inspecting its task_type or task_type_id attribute."""
        raw_type = getattr(task, "task_type", None)
        if raw_type is not None:
            raw_type_s = str(raw_type).strip().lower()
            if "classification" in raw_type_s:
                return DatasetType.CLASSIFICATION
            if "regression" in raw_type_s:
                return DatasetType.REGRESSION

        raw_type_id = getattr(task, "task_type_id", None)
        if raw_type_id is not None:
            raw_type_id_s = str(raw_type_id).strip().lower()
            if "classification" in raw_type_id_s:
                return DatasetType.CLASSIFICATION
            if "regression" in raw_type_id_s:
                return DatasetType.REGRESSION

        raise ValueError(f"Task type could not be determined for task {task.task_id}.")

    @staticmethod
    def _extract_num_classes(dataset: Any, dataset_type: int) -> Optional[int]:
        """Return the number of classes for a classification dataset from its OpenML qualities, or None for regression or missing data."""
        if dataset_type != DatasetType.CLASSIFICATION:
            return None

        qualities = getattr(dataset, "qualities", None)
        if not qualities:
            return None

        value = qualities.get("NumberOfClasses")
        if value is None:
            return None

        value_s = str(value).strip().lower()
        if value_s in {"", "none", "null", "nan", "?"}:
            return None

        return int(float(value))

    @staticmethod
    def _suite_cache_path(suite_id: int) -> Path:
        """Return the local pickle file path used to cache a benchmark suite by its id."""
        return project_path("openml", "suites", f"suite_id_{int(suite_id)}.pkl")

    @staticmethod
    def _tasks_cache_path() -> Path:
        """Return the local JSON file path used to cache per-task metadata."""
        return project_path("openml", "tasks", "tasks.json")

    @classmethod
    def _load_tasks_cache(cls) -> Dict[str, Any]:
        """Load the tasks JSON cache from disk and return it as a dict, or return an empty dict if the file does not exist."""
        path = cls._tasks_cache_path()

        if not path.exists():
            return {}

        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError(
                f"Invalid format in tasks.json: expected dict, got {type(data).__name__}"
            )

        return data

    @classmethod
    def _save_tasks_cache(cls, data: Dict[str, Any]) -> None:
        """Serialize the tasks dict to the JSON cache file, creating parent directories as needed."""
        path = cls._tasks_cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)