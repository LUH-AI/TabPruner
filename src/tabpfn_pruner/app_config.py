from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

from constants import (
    ClassificationMetric,
    ContextName,
    ExecutionBackend,
    IteratorType,
    PrunerName,
    QTAverage,
    RegressionMetric,
    RunMode,
    StorageMode,
)


@dataclass
class ExecutionConfig:
    backend: str


@dataclass
class StartConfig:
    mode: str
    tabarena_suite_id: Optional[int] = None
    openml_task_id: Optional[int] = None
    openml_dataset_id: Optional[int] = None
    runner_path: Optional[str] = None
    restore_path: Optional[str] = None


@dataclass
class RunDefaults:
    qt_pct: float
    seed: int
    outer_fold: int
    inner_fold: int

    iterator: str
    pruners: List[str] = field(default_factory=list)
    pipeline_order: Optional[List[str]] = None
    prepruner: Optional[str] = None
    iterations: Optional[int] = None

    metric_cl: str = ClassificationMetric.ACCURACY
    metric_reg: str = RegressionMetric.RMSE
    qt_avg: str = QTAverage.MACRO
    target_col: Optional[str] = None
    runner_outer_fold: Optional[int] = None

    up_attempts_per_width: int = 5
    sp_attempts_per_width: int = 5
    explorer_min_intervals: int = 3
    explorer_max_depth: int = 2
    max_intervals_limit: int = 100

    debug_print: bool = True
    context: str = ContextName.TABPFN2
    storage_mode: List[str] = field(default_factory=list)


@dataclass
class AppConfig:
    execution: ExecutionConfig
    start: StartConfig
    run: RunDefaults


class AppConfigLoader:
    @classmethod
    def load(cls, path: str) -> AppConfig:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        execution_raw = raw["execution"]
        start_raw = raw["start"]
        run_raw = raw["run"]

        execution = ExecutionConfig(
            backend=cls._parse_backend(execution_raw["backend"])
        )

        start = StartConfig(
            mode=cls._parse_mode(start_raw["mode"]),
            tabarena_suite_id=cls._parse_optional_int(start_raw.get("tabarena_suite_id")),
            openml_task_id=cls._parse_optional_int(start_raw.get("openml_task_id")),
            openml_dataset_id=cls._parse_optional_int(start_raw.get("openml_dataset_id")),
            runner_path=cls._parse_optional_str(start_raw.get("runner_path")),
            restore_path=cls._parse_optional_str(start_raw.get("restore_path"))
        )

        run = RunDefaults(
            qt_pct=cls._parse_qt_pct(run_raw["qt_pct"]),
            seed=int(run_raw["seed"]),
            outer_fold=int(run_raw["outer_fold"]),
            inner_fold=int(run_raw["inner_fold"]),
            runner_outer_fold=int(run_raw.get("runner_outer_fold", -1)),
            iterator=cls._parse_iterator(run_raw["iterator"]),
            pruners=cls._parse_pruners(run_raw.get("pruners", list(PrunerName.ALL))),
            pipeline_order=cls._parse_pipeline_order(run_raw.get("pipeline_order")),
            prepruner=cls._parse_optional_upper(run_raw.get("prepruner")),
            iterations=cls._parse_optional_int(run_raw.get("iterations")),
            metric_cl=cls._parse_metric_cl(run_raw.get("metric_cl", ClassificationMetric.ACCURACY)),
            metric_reg=cls._parse_metric_reg(run_raw.get("metric_reg", RegressionMetric.RMSE)),
            qt_avg=cls._parse_qt_avg(run_raw.get("qt_avg", QTAverage.MACRO)),
            target_col=cls._parse_optional_str(run_raw.get("target_col")),
            up_attempts_per_width=int(run_raw.get("up_attempts_per_width", 5)),
            sp_attempts_per_width=int(run_raw.get("sp_attempts_per_width", 5)),
            explorer_min_intervals=int(run_raw.get("explorer_min_intervals", 3)),
            explorer_max_depth=int(run_raw.get("explorer_max_depth", 2)),
            max_intervals_limit=int(run_raw.get("max_intervals_limit", 100)),
            debug_print=cls._parse_bool(run_raw.get("debug_print", True)),
            context=cls._parse_context(run_raw.get("context", ContextName.TABPFN2)),
            storage_mode=cls._parse_storage_mode(run_raw.get("storage_mode", [])),
        )

        return AppConfig(
            execution=execution,
            start=start,
            run=run,
        )

    @staticmethod
    def _parse_bool(raw: Any) -> bool:
        if isinstance(raw, bool):
            return raw
        raise ValueError(f"Ungültiger Bool-Wert: {raw!r}")

    @staticmethod
    def _parse_optional_int(raw: Any) -> Optional[int]:
        if raw is None:
            return None
        return int(raw)

    @staticmethod
    def _parse_optional_str(raw: Any) -> Optional[str]:
        if raw is None:
            return None
        value = str(raw).strip()
        return value or None

    @staticmethod
    def _parse_optional_upper(raw: Any) -> Optional[str]:
        if raw is None:
            return None
        value = str(raw).strip().upper()
        return value or None

    @staticmethod
    def _parse_qt_pct(raw: Any) -> float:
        value = float(raw)
        if not (0.0 <= value < 100.0):
            raise ValueError("qt_pct muss im Intervall [0, 100) liegen.")
        return value

    @staticmethod
    def _parse_mode(raw: Any) -> str:
        value = str(raw).strip().lower()
        if value not in RunMode.ALL:
            raise ValueError(f"Unbekannter mode: {value}")
        return value

    @staticmethod
    def _parse_backend(raw: Any) -> str:
        value = str(raw).strip().lower()
        if value not in ExecutionBackend.ALL:
            raise ValueError(f"Unbekannter backend: {value}")
        return value

    @staticmethod
    def _parse_iterator(raw: Any) -> str:
        value = str(raw).strip().lower()
        if value not in IteratorType.ALL:
            raise ValueError(f"Unbekannter iterator: {value}")
        return value

    @staticmethod
    def _parse_metric_cl(raw: Any) -> str:
        value = str(raw).strip().lower()
        if value not in ClassificationMetric.ALL:
            raise ValueError(f"Unbekannte Cl Metrik: {value}")
        return value

    @staticmethod
    def _parse_metric_reg(raw: Any) -> str:
        value = str(raw).strip().lower()
        if value not in RegressionMetric.ALL:
            raise ValueError(f"Unbekannte Reg Metrik: {value}")
        return value

    @staticmethod
    def _parse_qt_avg(raw: Any) -> str:
        value = str(raw).strip().lower()
        if value not in QTAverage.ALL:
            raise ValueError(f"Unbekannter qt_avg: {value}")
        return value

    @staticmethod
    def _parse_context(raw: Any) -> str:
        value = str(raw).strip()
        if value not in ContextName.ALL:
            raise ValueError(f"Unbekannter context: {value}")
        return value

    @staticmethod
    def _parse_pruners(raw: Any) -> List[str]:
        if isinstance(raw, list):
            values = [str(x).strip().upper() for x in raw if str(x).strip()]
        else:
            raise ValueError("pruners muss eine Liste sein.")

        if not values:
            raise ValueError("pruners darf nicht leer sein.")

        seen = set()
        result = []

        for value in values:
            if value not in PrunerName.ALL:
                raise ValueError(f"Unbekannter Pruner: {value}")
            if value not in seen:
                seen.add(value)
                result.append(value)

        return result

    @staticmethod
    def _parse_pipeline_order(raw: Any) -> Optional[List[str]]:
        if raw is None:
            return None

        if not isinstance(raw, list):
            raise ValueError("pipeline_order muss eine Liste oder null sein.")

        values = [str(x).strip().upper() for x in raw if str(x).strip()]

        if not values:
            return None

        if len(set(values)) != len(values):
            raise ValueError("pipeline_order darf keine Duplikate enthalten.")

        return values

    @staticmethod
    def _parse_storage_mode(raw: Any) -> List[str]:
        if raw is None:
            return []

        if not isinstance(raw, list):
            raise ValueError("storage_mode muss eine Liste sein.")

        values: List[str] = []
        seen = set()

        for item in raw:
            value = str(item).strip().lower()
            if value not in StorageMode.ALL:
                raise ValueError(f"Ungültiger storage_mode: {value}")
            if value not in seen:
                seen.add(value)
                values.append(value)

        return values