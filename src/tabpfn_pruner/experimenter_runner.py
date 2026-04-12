from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Dict, Optional

from py_experimenter.result_processor import ResultProcessor

from app_config import AppConfig
from config_resolver import ConfigResolver
from constants import FIXED_MARKER, IteratorType, RunMode
from context.base_context import ModelSnapshot
from dataset import Dataset
from openml_task_builder import OpenMLTaskBuilder
from pruner.base_pruner import BasePruner
from pruner.pruner_step import PrunerStep
from pruner.transformer_block_pruner import TransformerBlockPruner
from pruner_pipeline import PrunerPipeline
from run_config import RunConfig
from run_executer import RunExecuter
from run_io import RunIO


class ExperimenterRunner:
    def __init__(
        self,
        app_cfg: AppConfig,
        result_processor: ResultProcessor,
    ) -> None:
        self.app_cfg = app_cfg
        self.result_processor = result_processor
        self.run_executer: Optional[RunExecuter] = None
        self.cfg: Optional[RunConfig] = None

    def run(self, parameters: Dict[str, Any]) -> None:
        self.cfg = self._build_run_config(parameters)

        if self._should_skip_run():
            self._save_skipped_results()
            return

        self.run_executer = RunExecuter()
        self.run_executer.run(self.cfg)

        self._save_checkpoints_in_db()
        self._save_run_results()

    def _build_run_config(self, parameters: Dict[str, Any]) -> RunConfig:
        if self.app_cfg.start.mode == RunMode.RUNNER:
            runner_path = str(parameters.get("runner_path")).strip()
            return ConfigResolver().resolve_runner_from_path(runner_path)

        return ConfigResolver().resolve(self.app_cfg)

    def _should_skip_run(self) -> bool:
        if self.cfg is None:
            raise ValueError("cfg ist nicht gesetzt.")

        if self.cfg.mode == RunMode.TABARENA:
            if self.cfg.openml_dataset_id is not None:
                meta = Dataset.get_meta_from_id(self.cfg.openml_dataset_id)
                num_samples = int(meta["num_samples"])

                if num_samples > 2500 and self.cfg.seed >= 3:
                    print(
                        f"[SKIP] dataset_id={self.cfg.openml_dataset_id} | "
                        f"num_samples={num_samples} | seed={self.cfg.seed}"
                    )
                    return True

        if self.cfg.iterator == IteratorType.FIXED:
            if self.cfg.pruners != [FIXED_MARKER]:
                print(
                    f"[SKIP] iterator='fixed' erfordert pruners=[{FIXED_MARKER!r}], "
                    f"bekommen: {self.cfg.pruners}"
                )
                return True

        elif self.cfg.iterator == IteratorType.SEARCH:
            if FIXED_MARKER in self.cfg.pruners:
                print(
                    f"[SKIP] iterator='search' darf {FIXED_MARKER!r} "
                    f"nicht in pruners enthalten."
                )
                return True

        return False

    def _was_any_pipeline_canceled_by_time(self) -> int:
        if self.run_executer is None:
            return 0

        if not self.run_executer.pipelines:
            return 0

        return int(any(pipeline.canceled_by_time for _, pipeline in self.run_executer.pipelines))

    def _save_skipped_results(self) -> None:
        if self.cfg is None:
            raise ValueError("cfg ist nicht gesetzt.")

        if self.cfg.openml_dataset_id is None:
            raise ValueError("Für skipped results fehlt openml_dataset_id.")

        meta = Dataset.get_meta_from_id(self.cfg.openml_dataset_id)

        task_type = None
        if self.cfg.openml_task_id is not None:
            task = OpenMLTaskBuilder().build_task(self.cfg.openml_task_id)
            task_type = task.dataset_type

        self.result_processor.process_results({
            "final_mode": self.cfg.mode,
            "final_tabarena_suite_id": self.cfg.tabarena_suite_id,
            "final_target_col": self.cfg.target_col,
            "final_metric_cl": self.cfg.metric_cl,
            "final_metric_reg": self.cfg.metric_reg,
            "final_task_type": task_type,
            "final_openml_dataset_id": self.cfg.openml_dataset_id,
            "final_openml_dataset_name": meta["dataset_name"],
            "final_Q_test": None,
            "final_infer_time_test_s": None,
            "final_iterations_done": 0,
            "final_skipped": 1,
            "final_canceled_by_time": 0,
        })

    def _save_run_results(self) -> None:
        if self.cfg is None or self.run_executer is None:
            raise ValueError("Run wurde noch nicht ausgeführt.")
        if not self.run_executer.pipelines:
            raise ValueError("Es wurden keine Pipelines ausgeführt.")

        _, last_pipeline = self.run_executer.pipelines[-1]
        if last_pipeline.final_snap is None:
            raise ValueError("final_snap ist None.")

        final_snap = last_pipeline.final_snap
        iterations_done = len(last_pipeline.steps)

        self.result_processor.process_results({
            "final_mode": self.cfg.mode,
            "final_tabarena_suite_id": self.cfg.tabarena_suite_id,
            "final_target_col": self.cfg.target_col,
            "final_metric_cl": self.cfg.metric_cl,
            "final_metric_reg": self.cfg.metric_reg,
            "final_task_type": self.run_executer.ctx.dataset.dataset_type,
            "final_openml_dataset_id": self.run_executer.ctx.dataset.dataset_id,
            "final_openml_dataset_name": self.run_executer.ctx.dataset.dataset_name,
            "final_Q_test": final_snap.Q_test,
            "final_infer_time_test_s": final_snap.t_infer_test,
            "final_iterations_done": iterations_done,
            "final_skipped": 0,
            "final_canceled_by_time": self._was_any_pipeline_canceled_by_time(),
        })

    def _save_checkpoints_in_db(self) -> None:
        if self.cfg is None or self.run_executer is None:
            raise ValueError("Run wurde noch nicht ausgeführt.")

        for outer_idx, pipeline in self.run_executer.pipelines:
            global_step = 0
            global_step = self._save_baseline_checkpoint_in_db(
                pipeline=pipeline,
                global_step=global_step,
                outer_idx=outer_idx,
            )

            for pruner in pipeline.steps:
                if isinstance(pruner, TransformerBlockPruner):
                    global_step = self._save_tbp_checkpoints_in_db(
                        pipeline=pipeline,
                        pruner=pruner,
                        global_step=global_step,
                        outer_fold_idx=outer_idx,
                    )
                    continue

                global_step = self._save_pruner_checkpoint_in_db(
                    pipeline=pipeline,
                    pruner=pruner,
                    global_step=global_step,
                    outer_fold_idx=outer_idx,
                )

    def _save_baseline_checkpoint_in_db(
        self,
        pipeline: PrunerPipeline,
        global_step: int,
        outer_idx: int,
    ) -> int:
        if pipeline.base_snap is None:
            raise ValueError("pipeline.base_snap ist None.")

        base_snapshot: ModelSnapshot = pipeline.base_snap

        self.result_processor.process_logs({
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
                "memory_bytes_raw": base_snapshot.bytes_raw,
                "memory_bytes_sparsity": base_snapshot.bytes_sparsity,
                "memory_bytes_raw_zip": base_snapshot.bytes_raw_zip,
                "memory_bytes_sparsity_zip": base_snapshot.bytes_sparsity_zip,
                "ram_val_before_bytes": base_snapshot.ram_val_before_bytes,
                "ram_val_peak_bytes": base_snapshot.ram_val_peak_bytes,
                "vram_alloc_val_before_bytes": base_snapshot.vram_alloc_val_before_bytes,
                "vram_alloc_val_peak_bytes": base_snapshot.vram_alloc_val_peak_bytes,
                "outer_fold_idx": outer_idx,
                "canceled_by_time": int(pipeline.canceled_by_time),
                "meta": "",
            }
        })

        return global_step + 1

    def _save_pruner_checkpoint_in_db(
        self,
        pipeline: PrunerPipeline,
        pruner: BasePruner,
        global_step: int,
        outer_fold_idx: Optional[int],
    ) -> int:
        if pruner.last_snapshot is None:
            return global_step

        snap = pruner.last_snapshot
        pruner_step: PrunerStep = pruner.get_pruner_step(step_index=global_step)

        meta = asdict(pruner_step)

        self.result_processor.process_logs({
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
                "memory_bytes_raw": snap.bytes_raw,
                "memory_bytes_sparsity": snap.bytes_sparsity,
                "memory_bytes_raw_zip": snap.bytes_raw_zip,
                "memory_bytes_sparsity_zip": snap.bytes_sparsity_zip,
                "ram_val_before_bytes": snap.ram_val_before_bytes,
                "ram_val_peak_bytes": snap.ram_val_peak_bytes,
                "vram_alloc_val_before_bytes": snap.vram_alloc_val_before_bytes,
                "vram_alloc_val_peak_bytes": snap.vram_alloc_val_peak_bytes,
                "outer_fold_idx": outer_fold_idx,
                "canceled_by_time": int(pipeline.canceled_by_time),
                "meta": json.dumps(meta),
            }
        })

        return global_step + 1

    def _save_tbp_checkpoints_in_db(
        self,
        pipeline: PrunerPipeline,
        pruner: TransformerBlockPruner,
        global_step: int,
        outer_fold_idx: Optional[int],
    ) -> int:
        for block in pruner.blocks:
            if not block.success or block.snapshot is None:
                continue

            snap = block.snapshot

            self.result_processor.process_logs({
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
                    "memory_bytes_raw": snap.bytes_raw,
                    "memory_bytes_sparsity": snap.bytes_sparsity,
                    "memory_bytes_raw_zip": snap.bytes_raw_zip,
                    "memory_bytes_sparsity_zip": snap.bytes_sparsity_zip,
                    "ram_val_before_bytes": snap.ram_val_before_bytes,
                    "ram_val_peak_bytes": snap.ram_val_peak_bytes,
                    "vram_alloc_val_before_bytes": snap.vram_alloc_val_before_bytes,
                    "vram_alloc_val_peak_bytes": snap.vram_alloc_val_peak_bytes,
                    "outer_fold_idx": outer_fold_idx,
                    "canceled_by_time": int(pipeline.canceled_by_time),
                    "meta": json.dumps({
                        "block_idx": block.block_idx
                    }),
                }
            })

            global_step += 1

        return global_step