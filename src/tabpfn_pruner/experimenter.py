from __future__ import annotations

from typing import Dict, Any, Optional
import json

from py_experimenter.result_processor import ResultProcessor

from cli_config import RunConfig, parse_pipeline_order
from run_io import RunIO
from run_reporter import RunReporter
from run_orchestrator import RunOrchestrator

import os


def get_project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class ExperimentRunner:
    def __init__(self, parameters: Dict[str, Any]):
        self.cfg: RunConfig = self._build_run_config(parameters)

    def _build_run_config(self, p: Dict[str, Any]) -> RunConfig:
        pruners = [
            s.strip().upper()
            for s in str(p.get("pruners", "tbp,up,sp")).split(",")
            if s.strip()
        ]

        iterations_raw = p.get("iterations", None)
        iterations: Optional[int] = None if iterations_raw is None else int(iterations_raw)

        iterator = str(p.get("iterator", "search")).strip().lower()
        prepruner_raw = p.get("prepruner", None)
        prepruner = str(prepruner_raw).strip().upper() if prepruner_raw else None

        explorer_min_intervals = int(p.get("explorer_min_intervals", 3))
        explorer_max_depth = int(p.get("explorer_max_depth", 2))

        cfg = RunConfig(
            openml_id=int(p["openml_id"]),
            target_col=p.get("target_col", None),

            metric=str(p.get("metric", "ac")),
            qt_pct=float(p.get("qt_pct", 10.0)),
            qt_avg=str(p.get("qt_avg", "macro")),
            test_size=float(p.get("test_size", 0.2)),
            pipeline_order=parse_pipeline_order(p.get("pipeline_order", None)),
            iterations=iterations,

            iterator=iterator,
            prepruner=prepruner,
            explorer_min_intervals=explorer_min_intervals,
            explorer_max_depth=explorer_max_depth,

            pruners=pruners,

            up_num_intervals=int(p.get("up_num_intervals", 10)),
            up_attempts_per_width=int(p.get("up_attempts_per_width", 5)),

            sp_num_intervals=int(p.get("sp_num_intervals", 10)),
            sp_attempts_per_width=int(p.get("sp_attempts_per_width", 5)),

            runner=None,
            pipeline_steps=None,
        )
        return cfg

    @staticmethod
    def _snap_to_dict(snap: Any) -> Dict[str, Any]:
        if snap is None:
            return {}
        if hasattr(snap, "to_dict") and callable(getattr(snap, "to_dict")):
            try:
                d = snap.to_dict()
                return d if isinstance(d, dict) else {}
            except Exception:
                return {}
        out: Dict[str, Any] = {}
        for k in (
            "weights_abs",
            "weights_prunable",
            "structs_abs",
            "structs_prunable",
            "weights_active_abs",
            "structs_active_abs",
            "t_infer",
            "Q",
        ):
            if hasattr(snap, k):
                out[k] = getattr(snap, k)
        return out

    def run(self, result_processor: ResultProcessor) -> None:
        project_root = get_project_root()
        io = RunIO(project_root)
        reporter = RunReporter()
        orchestrator = RunOrchestrator(self.cfg)

        run_dir, log_path, timestamp = io.create_run_dir()

        with io.logging_to_file(log_path):
            reporter.print_run_header(self.cfg, timestamp, run_dir, log_path)

            ctx, base_nonzero = orchestrator.prepare_context()
            base, qt_abs, base_snapshot = orchestrator.evaluate_baseline(ctx)

            pipeline = orchestrator.run_pipeline(ctx, qt_abs)

            result_processor.process_results({
                "final_Q": float(pipeline.final_Q),
                "final_infer_time_s": float(pipeline.final_t),
                "iterations_done": int(pipeline.iterations),
            })

            result_processor.process_logs({"base_snapshot": base_snapshot.to_dict()})

            for idx, pruner in enumerate(getattr(pipeline, "steps", []) or [], start=1):
                step_dict: Dict[str, Any] = {}
                if hasattr(pruner, "get_pruner_step"):
                    try:
                        step_obj = pruner.get_pruner_step(step_index=idx)
                        if step_obj is not None and hasattr(step_obj, "to_dict"):
                            step_dict = step_obj.to_dict() or {}
                    except Exception:
                        step_dict = {}
                elif hasattr(pruner, "to_runner_step_dict"):
                    try:
                        step_dict = pruner.to_runner_step_dict(step_index=idx) or {}
                    except Exception:
                        step_dict = {}

                seed_val = int(step_dict.get("seed", 0) or 0)
                intervals_val = step_dict.get("intervals", []) or []

                snap = getattr(pruner, "last_snapshot", None)
                snap_d = self._snap_to_dict(snap)

                result_processor.process_logs({
                    "pipeline_steps": {
                        "step": int(step_dict.get("step", idx) or idx),
                        "kind": str(getattr(pruner, "shortname", "") or getattr(pruner, "name", "") or ""),
                        "seed": seed_val,
                        "intervals_json": json.dumps(intervals_val),
                        "weights_abs": int(snap_d.get("weights_abs", 0) or 0),
                        "weights_prunable": int(snap_d.get("weights_prunable", 0) or 0),
                        "structs_abs": int(snap_d.get("structs_abs", 0) or 0),
                        "structs_prunable": int(snap_d.get("structs_prunable", 0) or 0),
                        "weights_active_abs": int(snap_d.get("weights_active_abs", 0) or 0),
                        "structs_active_abs": int(snap_d.get("structs_active_abs", 0) or 0),
                        "t_infer": float(snap_d.get("t_infer", 0.0) or 0.0),
                        "Q": float(snap_d.get("Q", 0.0) or 0.0),
                    }
                })

            io.save_runner_config_if_needed(self.cfg, pipeline, run_dir, timestamp)
            io.save_checkpoints(pipeline, run_dir, base_nonzero, base.metric_name)
            io.save_final_model(pipeline, run_dir)

        print(f"Log-Datei erstellt: {log_path}")
        print(f"Artefakte liegen in: {run_dir}")
