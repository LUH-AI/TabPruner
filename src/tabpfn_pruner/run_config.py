from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional, Any, Dict, List, Set, ClassVar
import argparse
import json
import os

from pruner.pruner_step import (
    PrunerStep,
    IntervalPrunerStep,
    TransformerBlockPrunerStep,
)
from pruner_pipeline import PrunerPipeline

FIXED_MARKER = "_EXE_FIXED_"


@dataclass
class RunConfig:
    """
    This class is used as config container. 
    All configuration are parsed here and then used during process
    This class can be created by to factory functions: from_parameter, from_args
    """
    SUPPORTED_METRICS: ClassVar[Set[str]] = {"ac", "f1", "auc"}
    SUPPORTED_QT_AVG: ClassVar[Set[str]] = {"micro", "macro"}
    SUPPORTED_ITERATORS: ClassVar[Set[str]] = {"search", "fixed", "runner"}
    DEFAULT_PRUNERS: ClassVar[List[str]] = ["TBP", "UP", "SP"]

    openml_id: int
    qt_pct: float

    pruners: List[str] = field(default_factory=lambda: RunConfig.DEFAULT_PRUNERS.copy())
    metric: str = "ac"
    target_col: Optional[str] = None
    iterations: Optional[int] = None
    up_attempts_per_width: int = 5
    sp_attempts_per_width: int = 5
    qt_avg: str = "macro"
    split_pct: List[int] = field(default_factory=lambda: [60, 20, 20])
    iterator: str = "search"
    prepruner: Optional[str] = None
    explorer_min_intervals: int = 3
    explorer_max_depth: int = 2
    pipeline_order: Optional[List[str]] = None
    pipeline_steps: Optional[List[PrunerStep]] = None
    runner: Optional[str] = None
    debug_print: bool = True

    def __str__(self) -> str:
        params = asdict(self)
        lines = [f"{k}: {v}" for k, v in params.items()]
        return "RunConfig:\n" + "\n".join(lines)

    @property
    def has_explicit_pipeline(self) -> bool:
        return self.pipeline_steps is not None

    def validate(self) -> None:
        if self.iterator == "fixed":
            if self.pruners != [FIXED_MARKER]:
                raise ValueError(
                    f"iterator='fixed' erfordert pruners=[{FIXED_MARKER!r}], bekommen: {self.pruners}"
                )
            if not self.pipeline_order:
                raise ValueError("iterator='fixed' benötigt pipeline_order.")

        elif self.iterator == "search":
            if not self.pruners:
                raise ValueError("iterator='search' benötigt mindestens einen Pruner.")
            if FIXED_MARKER in self.pruners:
                raise ValueError(f"iterator='search' darf {FIXED_MARKER!r} nicht in pruners enthalten.")

        elif self.iterator == "runner":
            if not self.pipeline_steps:
                raise ValueError("iterator='runner' benötigt pipeline_steps.")

    @classmethod
    def from_parameters(
        cls,
        raw_params: Dict[str, Any],
        *,
        pipeline_steps: Optional[List[PrunerStep]] = None,
        runner: Optional[str] = None,
    ) -> "RunConfig":
        """
        This function is used as factory function for creating a RunConfig.
        This function needs an dictionary with already valid parameter names.
        Non valid parameters are skipped and default config is used.
        """
        params = cls._normalize_parameters(raw_params)

        if pipeline_steps is not None:
            params["pipeline_steps"] = pipeline_steps
        if runner is not None:
            params["runner"] = runner

        cfg = cls(**params)
        cfg.validate()
        return cfg


    @classmethod
    def from_args(cls, argv: Optional[List[str]] = None) -> "RunConfig":
        """
        This function is used as factory function for creating a RunConfig.
        This funktion uses the args from the consol.
        """
        runner_parser = argparse.ArgumentParser(add_help=False)
        runner_parser.add_argument("--runner", type=str)
        runner_args, remaining_argv = runner_parser.parse_known_args(argv)

        if runner_args.runner is not None:
            if remaining_argv:
                print("Hinweis: Zusätzliche Parameter werden bei --runner ignoriert.")
            return cls._from_runner(runner_args.runner)

        parser = argparse.ArgumentParser(description="Pruning-Experimente für TabPFN.")
        parser.add_argument("--openml-id", type=int, required=True)
        parser.add_argument("--qt-pct", type=float, required=True)

        parser.add_argument("--target-col", type=str)
        parser.add_argument("--metric", type=str)
        parser.add_argument("--iterations", type=int)
        parser.add_argument("--up-attempts-per-width", type=int)
        parser.add_argument("--sp-attempts-per-width", type=int)
        parser.add_argument("--qt-avg", type=str)
        parser.add_argument("--split-pct", type=str)
        parser.add_argument("--iterator", type=str)
        parser.add_argument("--prepruner", type=str)
        parser.add_argument("--explorer-min-intervals", type=int)
        parser.add_argument("--explorer-max-depth", type=int)
        parser.add_argument("--pipeline-order", type=str)
        parser.add_argument("--pruners", type=str)
        parser.add_argument("--debug-print", type=str)

        args = parser.parse_args(argv)

        raw_params = {
            "openml_id": args.openml_id,
            "qt_pct": args.qt_pct,
            "target_col": args.target_col,
            "metric": args.metric,
            "iterations": args.iterations,
            "up_attempts_per_width": args.up_attempts_per_width,
            "sp_attempts_per_width": args.sp_attempts_per_width,
            "qt_avg": args.qt_avg,
            "split_pct": args.split_pct,
            "iterator": args.iterator,
            "prepruner": args.prepruner,
            "explorer_min_intervals": args.explorer_min_intervals,
            "explorer_max_depth": args.explorer_max_depth,
            "pipeline_order": args.pipeline_order,
            "pruners": args.pruners,
            "debug_print": args.debug_print,
        }

        raw_params = {k: v for k, v in raw_params.items() if v is not None}
        return cls.from_parameters(raw_params)


    @classmethod
    def _from_runner(cls, runner_path: str) -> "RunConfig":
        """
        This function can be used to create the RunConfig from the runner json
        """
        abs_path = os.path.abspath(runner_path)
        if not os.path.isfile(abs_path):
            raise ValueError(f"Runner-Datei nicht gefunden: {abs_path}")

        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        params = data["parameters"]
        pipeline_steps = cls._parse_runner_steps(data)

        return cls.from_parameters(
            params,
            pipeline_steps=pipeline_steps,
            runner=abs_path,
        )

    @classmethod
    def _normalize_parameters(cls, raw: Dict[str, Any]) -> Dict[str, Any]:
        normalized: Dict[str, Any] = {}

        if "openml_id" in raw:
            normalized["openml_id"] = int(raw["openml_id"])

        if "qt_pct" in raw:
            normalized["qt_pct"] = cls._parse_qt_pct(raw["qt_pct"])

        if "pruners" in raw:
            normalized["pruners"] = cls._parse_pruners(raw["pruners"])

        if "metric" in raw:
            normalized["metric"] = cls._parse_metric(raw["metric"])

        if "target_col" in raw:
            normalized["target_col"] = raw["target_col"]

        if "iterations" in raw:
            normalized["iterations"] = int(raw["iterations"])

        if "up_attempts_per_width" in raw:
            normalized["up_attempts_per_width"] = int(raw["up_attempts_per_width"])

        if "sp_attempts_per_width" in raw:
            normalized["sp_attempts_per_width"] = int(raw["sp_attempts_per_width"])

        if "qt_avg" in raw:
            normalized["qt_avg"] = cls._parse_qt_avg(raw["qt_avg"])

        if "split_pct" in raw:
            normalized["split_pct"] = cls._parse_split_pct(raw["split_pct"])

        if "iterator" in raw:
            normalized["iterator"] = cls._parse_iterator(raw["iterator"])

        if "prepruner" in raw:
            normalized["prepruner"] = cls._parse_prepruner(raw["prepruner"])

        if "explorer_min_intervals" in raw:
            normalized["explorer_min_intervals"] = int(raw["explorer_min_intervals"])

        if "explorer_max_depth" in raw:
            normalized["explorer_max_depth"] = int(raw["explorer_max_depth"])

        if "pipeline_order" in raw:
            normalized["pipeline_order"] = cls._parse_pipeline_order(raw["pipeline_order"])

        if "debug_print" in raw:
            normalized["debug_print"] = cls._parse_bool(raw["debug_print"])

        return normalized
    
    def to_runner_json(self, pipeline: PrunerPipeline) -> dict:
        parameters = {
            "openml_id": self.openml_id,
            "target_col": self.target_col,
            "metric": self.metric,
            "qt_pct": self.qt_pct,
            "qt_avg": self.qt_avg,
            "split_pct": self.split_pct,
            "pipeline_order": self.pipeline_order,
            "iterations": len(pipeline.steps),
            "pruners": self.pruners,
            "iterator": "runner",
            "prepruner": self.prepruner,
            "explorer_min_intervals": self.explorer_min_intervals,
            "explorer_max_depth": self.explorer_max_depth,
            "up_attempts_per_width": self.up_attempts_per_width,
            "sp_attempts_per_width": self.sp_attempts_per_width,
            "debug_print": self.debug_print,
        }

        pipeline_steps = [asdict(step) for step in pipeline.get_runner_steps()]

        return {
            "parameters": parameters,
            "pipeline_steps": pipeline_steps,
        }

    @staticmethod
    def _parse_bool(raw: Any) -> bool:
        if isinstance(raw, bool):
            return raw
        s = str(raw).strip().lower()
        if s in {"1", "true"}:
            return True
        if s in {"0", "false"}:
            return False
        raise ValueError(f"Ungültiger Bool-Wert: {raw!r}")

    @classmethod
    def _parse_metric(cls, raw: Any) -> str:
        value = str(raw).strip().lower()
        if value not in cls.SUPPORTED_METRICS:
            raise ValueError(f"Unbekannte Metrik: {value}")
        return value

    @classmethod
    def _parse_qt_avg(cls, raw: Any) -> str:
        value = str(raw).strip().lower()
        if value not in cls.SUPPORTED_QT_AVG:
            raise ValueError(f"Unbekannter qt_avg: {value}")
        return value

    @staticmethod
    def _parse_qt_pct(raw: Any) -> float:
        value = float(raw)
        if not (0.0 <= value < 100.0):
            raise ValueError("qt_pct muss im Intervall [0, 100) liegen.")
        return value

    @classmethod
    def _parse_pruners(cls, raw: Any) -> List[str]:
        if isinstance(raw, list):
            parts = [str(p).strip().upper() for p in raw if str(p).strip()]
        else:
            parts = [p.strip().upper() for p in str(raw).split(",") if p.strip()]

        seen = set()
        result = []
        for p in parts:
            if p not in seen:
                seen.add(p)
                result.append(p)

        if not result:
            raise ValueError("pruners darf nicht leer sein.")

        return result

    @classmethod
    def _parse_iterator(cls, raw: Any) -> str:
        value = str(raw).strip().lower()
        if value not in cls.SUPPORTED_ITERATORS:
            raise ValueError(f"Unbekannter iterator: {value}")
        return value

    @staticmethod
    def _parse_prepruner(raw: Any) -> Optional[str]:
        value = str(raw).strip().upper()
        return value or None

    @staticmethod
    def _parse_split_pct(raw: Any) -> List[int]:
        if isinstance(raw, list):
            values = [int(x) for x in raw]
        else:
            values = [int(x.strip()) for x in str(raw).split(",") if x.strip()]

        if len(values) != 3 or sum(values) != 100 or any(v <= 0 for v in values):
            raise ValueError("split_pct muss aus 3 positiven Werten bestehen und 100 ergeben.")

        return values

    @staticmethod
    def _parse_pipeline_order(raw: Any) -> Optional[List[str]]:
        if raw is None:
            return None

        if isinstance(raw, list):
            values = [str(x).strip().upper() for x in raw if str(x).strip()]
        else:
            values = [x.strip().upper() for x in str(raw).split(",") if x.strip()]

        if not values:
            return None

        if len(set(values)) != len(values):
            raise ValueError("pipeline_order darf keine Duplikate enthalten.")

        return values

    @staticmethod
    def _parse_runner_steps(data: Dict[str, Any]) -> Optional[List[PrunerStep]]:
        raw = data.get("pipeline_steps")
        if raw is None:
            return None

        steps: List[PrunerStep] = []

        for i, entry in enumerate(raw, start=1):
            step_index = int(entry.get("step_index", entry.get("step", i)))
            shortname = str(entry["shortname"]).strip().upper()

            if shortname == "TBP":
                steps.append(
                    TransformerBlockPrunerStep(
                        step_index=step_index,
                        shortname="TBP",
                        removed_indices=[int(x) for x in entry.get("removed_indices", [])],
                    )
                )
            else:
                steps.append(
                    IntervalPrunerStep(
                        step_index=step_index,
                        shortname=shortname,
                        seed=int(entry["seed"]),
                        intervals=[str(x) for x in entry["intervals"]]
                    )
                )

        return steps