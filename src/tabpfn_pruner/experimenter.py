from __future__ import annotations

from typing import Dict, Any, Optional
import json

from py_experimenter.result_processor import ResultProcessor

from cli_config import RunConfig, build_config_from_parameters, parse_pipeline_order
from pruner.transformer_block_pruner import TransformerBlockPruner
from pruner_pipeline import PrunerPipeline
from pruner_utils import TabPFNContext
from run_io import RunIO
from run_reporter import RunReporter
from run_orchestrator import RunOrchestrator

import os


def get_project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class ExperimentRunner:
    def __init__(self, parameters: Dict[str, Any]):
        self.cfg: RunConfig = build_config_from_parameters(parameters)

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

            cp_name = f"checkpoint{global_step:03d}_BASE_{timestamp}"
            bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip = io.save_checkpoint(
                state=pipeline.base_state,
                run_dir=run_dir,
                checkpoint_name=cp_name,
            )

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
                    "memory_bytes_raw": bytes_raw,
                    "memory_bytes_sparsity": bytes_sparsity,
                    "memory_bytes_raw_zip": bytes_raw_zip,
                    "memory_bytes_sparsity_zip": bytes_sparsity_zip,
                    "ram_val_before_bytes": base_snapshot.ram_val_before_bytes,
                    "ram_val_peak_bytes": base_snapshot.ram_val_peak_bytes,
                    "vram_alloc_val_before_bytes": base_snapshot.vram_alloc_val_before_bytes,
                    "vram_alloc_val_peak_bytes": base_snapshot.vram_alloc_val_peak_bytes,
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

                        cp_name = f"checkpoint{global_step:03d}_{pruner.shortname}_block{block.block_idx}_{timestamp}"
                        bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip = io.save_checkpoint(
                            state=block.state,
                            run_dir=run_dir,
                            checkpoint_name=cp_name,
                        )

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
                                "memory_bytes_raw": bytes_raw,
                                "memory_bytes_sparsity": bytes_sparsity,
                                "memory_bytes_raw_zip": bytes_raw_zip,
                                "memory_bytes_sparsity_zip": bytes_sparsity_zip,
                                "ram_val_before_bytes": base_snapshot.ram_val_before_bytes,
                                "ram_val_peak_bytes": base_snapshot.ram_val_peak_bytes,
                                "vram_alloc_val_before_bytes": base_snapshot.vram_alloc_val_before_bytes,
                                "vram_alloc_val_peak_bytes": base_snapshot.vram_alloc_val_peak_bytes,
                                "meta": json.dumps({"block_idx": block.block_idx}),
                            }
                        })

                        global_step += 1

                    continue

                step_obj = pruner.get_pruner_step(step_index=global_step)
                step_dict: Dict[str, Any] = step_obj.to_dict() or {}

                snap = pruner.last_snapshot

                cp_name = f"checkpoint{global_step:03d}_{pruner.shortname}_{timestamp}"
                bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip = io.save_checkpoint(
                    state=pruner.last_state,
                    run_dir=run_dir,
                    checkpoint_name=cp_name,
                )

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
                        "memory_bytes_raw": bytes_raw,
                        "memory_bytes_sparsity": bytes_sparsity,
                        "memory_bytes_raw_zip": bytes_raw_zip,
                        "memory_bytes_sparsity_zip": bytes_sparsity_zip,
                        "ram_val_before_bytes": base_snapshot.ram_val_before_bytes,
                        "ram_val_peak_bytes": base_snapshot.ram_val_peak_bytes,
                        "vram_alloc_val_before_bytes": base_snapshot.vram_alloc_val_before_bytes,
                        "vram_alloc_val_peak_bytes": base_snapshot.vram_alloc_val_peak_bytes,
                        "meta": json.dumps(step_dict),
                    }
                })

                global_step += 1

            io.save_runner_config_if_needed(self.cfg, pipeline, run_dir, timestamp)
            io.save_final_model(pipeline, run_dir)

        print(f"Log-Datei erstellt: {log_path}")
        print(f"Artefakte liegen in: {run_dir}")
