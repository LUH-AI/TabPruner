from __future__ import annotations

from typing import Dict, Any, Optional
import json

from py_experimenter.result_processor import ResultProcessor

from cli_config import RunConfig, parse_pipeline_order
from pruner.transformer_block_pruner import TransformerBlockPruner
from pruner_pipeline import PrunerPipeline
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

        split_raw = p.get("split_pct", [60, 20, 20])

        if isinstance(split_raw, int):
            raise ValueError(
                "split_pct wurde als einzelner int übergeben (z.B. 60). "
            )

        if isinstance(split_raw, str):
            parts = [x.strip() for x in split_raw.split(",") if x.strip()]
            split_pct = [int(x) for x in parts]
        else:
            split_pct = [int(x) for x in split_raw]

        if len(split_pct) != 3:
            raise ValueError("split_pct muss GENAU 3 Werte enthalten: [context, pruning_val, final_test].")
        if any(x <= 0 for x in split_pct):
            raise ValueError("split_pct: alle Werte müssen > 0 sein.")
        if sum(split_pct) != 100:
            raise ValueError("split_pct: Summe muss 100 ergeben.")

        cfg = RunConfig(
            openml_id=int(p["openml_id"]),
            target_col=p.get("target_col", None),
            metric=str(p.get("metric", "ac")),
            qt_pct=float(p.get("qt_pct", 10.0)),
            qt_avg=str(p.get("qt_avg", "macro")),
            split_pct=split_pct,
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

            pipeline: PrunerPipeline = orchestrator.run_pipeline(ctx, qt_abs)

            result_processor.process_results({
                "final_Q_test": float(pipeline.final_Q_test),
                "final_infer_time_test_s": float(pipeline.final_t_test),
                "iterations_done": int(pipeline.iterations),
            })

            global_step: int = 0

            result_processor.process_logs({
                "pipeline_steps": {
                    "step": global_step,
                    "kind": "BASE",
                    "weights_abs": base_snapshot.weights_abs,
                    "weights_prunable": base_snapshot.weights_prunable,
                    "structs_abs": base_snapshot.structs_abs,
                    "structs_prunable": base_snapshot.structs_prunable,
                    "weights_active_abs": base_snapshot.weights_active_abs,
                    "structs_active_abs": base_snapshot.structs_active_abs,
                    "t_infer_val": base_snapshot.t_infer_val,
                    "Q_val": base_snapshot.Q_val,
                    "t_infer_test": base_snapshot.t_infer_test,
                    "Q_test": base_snapshot.Q_test,
                    "meta": "",
                }
            })

            global_step += 1

            for pruner in pipeline.steps:
                if isinstance(pruner, TransformerBlockPruner):
                    for block in pruner.blocks:
                        if not block.success:
                            continue

                        snap = block.snapshot
                        if snap is None:
                            continue

                        result_processor.process_logs({
                            "pipeline_steps": {
                                "step": global_step,
                                "kind": pruner.shortname,
                                "weights_abs": snap.weights_abs,
                                "weights_prunable": snap.weights_prunable,
                                "structs_abs": snap.structs_abs,
                                "structs_prunable": snap.structs_prunable,
                                "weights_active_abs": snap.weights_active_abs,
                                "structs_active_abs": snap.structs_active_abs,
                                "t_infer_val": snap.t_infer_val,
                                "Q_val": snap.Q_val,
                                "t_infer_test": snap.t_infer_test,
                                "Q_test": snap.Q_test,
                                "meta": json.dumps({"block_idx": block.block_idx}),
                            }
                        })

                        global_step += 1

                    continue

                step_obj = pruner.get_pruner_step(step_index=global_step)
                step_dict: Dict[str, Any] = step_obj.to_dict() or {}

                snap = pruner.last_snapshot

                result_processor.process_logs({
                    "pipeline_steps": {
                        "step": global_step,
                        "kind": pruner.shortname,
                        "weights_abs": snap.weights_abs,
                        "weights_prunable": snap.weights_prunable,
                        "structs_abs": snap.structs_abs,
                        "structs_prunable": snap.structs_prunable,
                        "weights_active_abs": snap.weights_active_abs,
                        "structs_active_abs": snap.structs_active_abs,
                        "t_infer_val": snap.t_infer_val,
                        "Q_val": snap.Q_val,
                        "t_infer_test": snap.t_infer_test,
                        "Q_test": snap.Q_test,
                        "meta": json.dumps(step_dict),
                    }
                })

                global_step += 1

            io.save_runner_config_if_needed(self.cfg, pipeline, run_dir, timestamp)
            io.save_checkpoints(pipeline, run_dir, base_nonzero, base.metric_name)
            io.save_final_model(pipeline, run_dir)

        print(f"Log-Datei erstellt: {log_path}")
        print(f"Artefakte liegen in: {run_dir}")
