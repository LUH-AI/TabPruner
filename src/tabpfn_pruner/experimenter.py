from __future__ import annotations

from dataclasses import asdict
from typing import Dict, Any
import json

from py_experimenter.result_processor import ResultProcessor

from run_config import RunConfig
from pruner.base_pruner import BasePruner
from pruner.transformer_block_pruner import TransformerBlockPruner
from pruner_pipeline import PrunerPipeline
from pruner_utils import ModelSnapshot
from run_executer import RunExecuter
from run_io import RunIO
from pruner.pruner_step import PrunerStep

class ExperimentRunner:
    def __init__(self, parameters: Dict[str, Any], result_processor: ResultProcessor):
        self.cfg: RunConfig = RunConfig.from_parameters(parameters)
        self.result_processor: ResultProcessor = result_processor

    def run(self) -> None:
        """
        Creating and starting the run executer
        """
        run_executer: RunExecuter = RunExecuter()
        run_executer.run(self.cfg, self._save_checkpoints)

    def _save_checkpoints(
        self,
        io: RunIO,
        pipeline: PrunerPipeline,
    ) -> None:
        """
        This function will be executed by the run executer after the pruning to save the steps in the
        database and the checkpoints as files
        """
        global_step = 0
        global_step = self._save_baseline_checkpoint(
            io=io,
            pipeline=pipeline,
            result_processor=self.result_processor,
            global_step=global_step,
        )

        for pruner in pipeline.steps:
            if isinstance(pruner, TransformerBlockPruner):
                global_step = self._save_tbp_checkpoints(
                    io=io,
                    pruner=pruner,
                    base_snapshot=pipeline.base_snap,
                    result_processor=self.result_processor,
                    global_step=global_step,
                )
                continue

            global_step = self._save_pruner_checkpoint(
                io=io,
                pruner=pruner,
                base_snapshot=pipeline.base_snap,
                result_processor=self.result_processor,
                global_step=global_step,
            )

    def _save_baseline_checkpoint(
        self,
        io: RunIO,
        pipeline: PrunerPipeline,
        result_processor: ResultProcessor,
        global_step: int,
    ) -> int:
        base_snapshot: ModelSnapshot = pipeline.base_snap
        cp_name = f"checkpoint{global_step:03d}_BASE_{io.timestamp}"
        bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip = io.save_checkpoint(
            state=pipeline.base_state,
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

        return global_step + 1

    def _save_pruner_checkpoint(
        self,
        io: RunIO,
        pruner: BasePruner,
        base_snapshot: ModelSnapshot,
        result_processor: ResultProcessor,
        global_step: int,
    ) -> int:
        snap = pruner.last_snapshot
        pruner_step: PrunerStep = pruner.get_pruner_step(step_index=global_step)

        cp_name = f"checkpoint{global_step:03d}_{pruner.shortname}_{io.timestamp}"
        bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip = io.save_checkpoint(
            state=pruner.last_state,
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
                "meta": json.dumps(asdict(pruner_step)),
            }
        })

        return global_step + 1
    
    def _save_tbp_checkpoints(
        self,
        io: RunIO,
        pruner: TransformerBlockPruner,
        base_snapshot: ModelSnapshot,
        result_processor: ResultProcessor,
        global_step: int,
    ) -> int:
        for block in pruner.blocks:
            if not block.success or block.snapshot is None:
                continue

            snap = block.snapshot
            cp_name = f"checkpoint{global_step:03d}_{pruner.shortname}_block{block.block_idx}_{io.timestamp}"
            bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip = io.save_checkpoint(
                state=block.state,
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

        return global_step