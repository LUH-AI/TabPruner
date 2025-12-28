from __future__ import annotations

from typing import Dict, Any, Optional
import json
import os

from py_experimenter.result_processor import ResultProcessor

from cli_config import RunConfig, parse_pipeline_order
from pruner_pipeline import PrunerPipeline
from cli import prepare_context, evaluate_baseline, print_run_header

from cli import (
    get_project_root,
    create_run_dir,
    logging_to_file,
    save_runner_config_if_needed,
    save_checkpoints,
    save_final_model,
)


class ExperimentRunner:
    def __init__(self, parameters: Dict[str, Any]):
        self.cfg: RunConfig = self._build_run_config(parameters)

    def _build_run_config(self, p: Dict[str, Any]) -> RunConfig:
        pruners = [
            s.strip()
            for s in str(p.get("pruners", "tbp,up,sp")).split(",")
            if s.strip()
        ]

        iterations_raw = p.get("iterations", None)
        iterations: Optional[int] = None if iterations_raw is None else int(iterations_raw)

        pipeline_order_raw = p.get("pipeline_order", None)
        pipeline_order = None
        if pipeline_order_raw is not None:
            s = str(pipeline_order_raw).strip()
            if s:
                pipeline_order = s


        cfg = RunConfig(
            openml_id=int(p["openml_id"]),
            target_col=p.get("target_col", None),

            metric=str(p.get("metric", "ac")),
            qt_pct=float(p.get("qt_pct", 10.0)),
            qt_avg=str(p.get("qt_avg", "macro")),
            test_size=float(p.get("test_size", 0.2)),
            pipeline_order=parse_pipeline_order(p.get("pipeline_order", None)),
            iterations=iterations,

            pruners=pruners,

            up_num_intervals=int(p.get("up_num_intervals", 10)),
            up_num_seeds=int(p.get("up_num_seeds", 5)),
            up_attempts_per_width=int(p.get("up_attempts_per_width", 5)),

            sp_num_intervals=int(p.get("sp_num_intervals", 10)),
            sp_num_seeds=int(p.get("sp_num_seeds", 5)),
            sp_attempts_per_width=int(p.get("sp_attempts_per_width", 5)),

            runner=None,
        )
        return cfg

    def run(self, result_processor: ResultProcessor) -> None:
        project_root = get_project_root()
        run_dir, log_path, timestamp = create_run_dir(project_root)

        with logging_to_file(log_path):
            print_run_header(self.cfg, run_dir, timestamp, log_path)

            ctx, base_nonzero = prepare_context(self.cfg)
            _, qt_abs, base_snapshot = evaluate_baseline(ctx, self.cfg)

            pipeline_runner = PrunerPipeline(cfg=self.cfg)
            pipeline = pipeline_runner.run(ctx=ctx, qt_abs=qt_abs)

            result_processor.process_results({
                "final_Q": float(pipeline.final_Q),
                "final_infer_time_s": float(pipeline.final_infer_time_s),
                "iterations_done": int(pipeline.iterations),
            })

            result_processor.process_logs({"base_snapshot": base_snapshot})

            tb = pipeline.transformer_pruner
            if tb is not None:
                events = getattr(tb, "removed_events", None) or []
                for ev in events:
                    block_index = ev.get("block_idx") if isinstance(ev, dict) else getattr(ev, "block_idx", None)
                    if block_index is None:
                        continue

                    result_processor.process_logs({
                        "tbp_removed_blocks": {
                            "block_index": int(block_index),
                            "weights_abs": int(ev.get("weights_abs", 0)),
                            "weights_prunable": int(ev.get("weights_prunable", 0)),
                            "structs_abs": int(ev.get("structs_abs", 0)),
                            "structs_prunable": int(ev.get("structs_prunable", 0)),
                            "weights_active_abs": int(ev.get("weights_active_abs", 0)),
                            "structs_active_abs": int(ev.get("structs_active_abs", 0)),
                            "t_infer": float(ev.get("t_infer", 0.0)),
                            "Q": float(ev.get("Q", 0.0)),
                        }
                    })

            for idx, cp in enumerate(pipeline.checkpoints[1:], start=1):
                meta = cp.get("meta") or {}
                runner = meta.get("runner") if isinstance(meta, dict) else {}
                runner = runner or {}

                result_processor.process_logs({
                    "pipeline_steps": {
                        "step": int(runner.get("step", idx)),
                        "kind": str(cp.get("kind", "")),
                        "seed": int(runner.get("seed", 0)),
                        "intervals_json": json.dumps(runner.get("intervals", []) or []),

                        "weights_abs": int(cp.get("weights_abs", 0)),
                        "weights_prunable": int(cp.get("weights_prunable", 0)),
                        "structs_abs": int(cp.get("structs_abs", 0)),
                        "structs_prunable": int(cp.get("structs_prunable", 0)),
                        "weights_active_abs": int(cp.get("weights_active_abs", 0)),
                        "structs_active_abs": int(cp.get("structs_active_abs", 0)),

                        "t_infer": float(cp.get("t_infer", 0.0)),
                        "Q": float(cp.get("Q", 0.0)),
                    }
                })

            save_runner_config_if_needed(self.cfg, pipeline_runner, run_dir, timestamp)
            save_checkpoints(pipeline, run_dir, base_nonzero, self.cfg.metric)
            save_final_model(pipeline, run_dir)

        print(f"Log-Datei erstellt: {log_path}")
        print(f"Artefakte liegen in: {run_dir}")
