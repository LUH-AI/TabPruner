from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import openml
from openml.study.study import OpenMLBenchmarkSuite

from constants import ClassificationMetric, DatasetType, RegressionMetric
from openml_task import OpenMLTask
from paths import project_path


class OpenMLTaskBuilder:
    def get_task_ids_from_suite(self, suite_id: int) -> List[int]:
        suite = self._load_suite(int(suite_id))
        return [363621] #[363621, 363629]
        return [int(task_id) for task_id in suite.tasks]

    def build_task(self, openml_task_id: int) -> OpenMLTask:
        task_id = int(openml_task_id)

        cache = self._load_tasks_cache()
        cache_key = str(task_id)

        if cache_key in cache:
            return self._task_from_dict(cache[cache_key])

        openml_task = self._build_task_from_openml(task_id)
        cache[cache_key] = self._task_to_dict(openml_task)
        self._save_tasks_cache(cache)
        return openml_task

    @classmethod
    def _load_suite(cls, suite_id: int) -> OpenMLBenchmarkSuite:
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
        task = openml.tasks.get_task(task_id)
        dataset = openml.datasets.get_dataset(task.dataset_id)

        target_col = self._extract_target_name(task, dataset)
        dataset_type = self._infer_dataset_type(task)
        num_classes = self._extract_num_classes(dataset, dataset_type)

        repeats, outer_folds, samples = task.get_split_dimensions()
        if repeats < 1 or outer_folds < 1 or samples < 1:
            raise ValueError(f"Task {task_id} hat keine gültigen Split-Dimensionen.")

        train_indices, test_indices = task.get_train_test_split_indices(
            repeat=0,
            outer_fold=0,
            sample=0,
        )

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
            raise ValueError(f"Unbekannter dataset_type für Task {task_id}: {dataset_type}")

        return OpenMLTask(
            openml_task_id=int(task_id),
            openml_dataset_id=int(task.dataset_id),
            openml_dataset_name=str(dataset.name),
            target_col=str(target_col),
            dataset_type=int(dataset_type),
            num_classes=num_classes,
            metric_cl=metric_cl,
            metric_reg=metric_reg,
            train_indices=np.asarray(train_indices, dtype=int),
            test_indices=np.asarray(test_indices, dtype=int),
        )

    @staticmethod
    def _extract_target_name(task: Any, dataset: Any) -> str:
        target_name = getattr(task, "target_name", None)
        if target_name is not None and str(target_name).strip():
            return str(target_name)

        default_target = getattr(dataset, "default_target_attribute", None)
        if default_target is not None and str(default_target).strip():
            return str(default_target)

        raise ValueError(f"Für Task {task.task_id} konnte keine Target-Spalte bestimmt werden.")

    @staticmethod
    def _infer_dataset_type(task: Any) -> int:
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

        raise ValueError(f"Task-Typ konnte nicht interpretiert werden für Task {task.task_id}.")

    @staticmethod
    def _extract_num_classes(dataset: Any, dataset_type: int) -> Optional[int]:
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
    def _task_from_dict(data: Dict[str, Any]) -> OpenMLTask:
        return OpenMLTask(
            openml_task_id=int(data["openml_task_id"]),
            openml_dataset_id=int(data["openml_dataset_id"]),
            openml_dataset_name=str(data["openml_dataset_name"]),
            target_col=str(data["target_col"]),
            dataset_type=int(data["dataset_type"]),
            num_classes=int(data["num_classes"]) if data.get("num_classes") is not None else None,
            metric_cl=data.get("metric_cl"),
            metric_reg=data.get("metric_reg"),
            train_indices=np.asarray(data["train_indices"], dtype=int),
            test_indices=np.asarray(data["test_indices"], dtype=int),
        )

    @staticmethod
    def _task_to_dict(task: OpenMLTask) -> Dict[str, Any]:
        return {
            "openml_task_id": int(task.openml_task_id),
            "openml_dataset_id": int(task.openml_dataset_id),
            "openml_dataset_name": str(task.openml_dataset_name),
            "target_col": str(task.target_col),
            "dataset_type": int(task.dataset_type),
            "num_classes": task.num_classes,
            "metric_cl": task.metric_cl,
            "metric_reg": task.metric_reg,
            "train_indices": task.train_indices.tolist(),
            "test_indices": task.test_indices.tolist(),
        }

    @staticmethod
    def _suite_cache_path(suite_id: int) -> Path:
        return project_path("openml", "suites", f"suite_id_{int(suite_id)}.pkl")

    @staticmethod
    def _tasks_cache_path() -> Path:
        return project_path("openml", "tasks", "tasks.json")

    @classmethod
    def _load_tasks_cache(cls) -> Dict[str, Any]:
        path = cls._tasks_cache_path()

        if not path.exists():
            return {}

        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError(f"Ungültiges Format in tasks.json: erwartet Dict, bekam {type(data).__name__}")

        return data

    @classmethod
    def _save_tasks_cache(cls, data: Dict[str, Any]) -> None:
        path = cls._tasks_cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)