from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

import numpy as np
from py_experimenter.result_processor import ResultProcessor

from app_config import AppConfig
from config_resolver import ConfigResolver
from constants import FIXED_MARKER, ContextName, DatasetType, IteratorType, RunMode
from context.base_context import ModelSnapshot
from context.baseline_context import BASELINE_CONTEXTS, BaselineContext
from dataset import Dataset
from openml_task import OpenMLTask
from openml_task_builder import OpenMLTaskBuilder
from pruner.base_pruner import BasePruner
from pruner.pruner_step import PrunerStep
from pruner.transformer_block_pruner import TransformerBlockPruner
from pruner_pipeline import PrunerPipeline
from run_config import RunConfig
from run_executer import RunExecuter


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

        skip, message = self._should_skip_run()

        if skip:
            self._save_skipped_results(message)
            return

        self.run_executer = RunExecuter()
        self.run_executer.run(
            self.cfg,
            on_step_finished=self._on_pipeline_step_finished,
        )

        self._save_run_results()

    def _build_run_config(self, parameters: Dict[str, Any]) -> RunConfig:
        if self.app_cfg.start.mode == RunMode.RUNNER:
            return ConfigResolver().resolve_runner_from_path(self.app_cfg.start.runner_path)

        return ConfigResolver().resolve(self.app_cfg)

    def _should_skip_run(self) -> Tuple[bool, Optional[str]]:
        if self.cfg is None:
            raise ValueError("cfg ist nicht gesetzt.")
        
        task: Optional[OpenMLTask] = None

        if self.cfg.openml_task_id is not None:
            task = OpenMLTaskBuilder().build_task(self.cfg.openml_task_id)

        if self.cfg.baseline_only and task is not None:
            meta = Dataset.get_meta_from_id(self.cfg.openml_dataset_id)
            num_samples = int(meta["num_samples"])
            if self.cfg.mode == RunMode.TABARENA and num_samples > 2500 and self.cfg.seed >= 3:
                return True, "too many samples for additional seeds. TabArena rules"
            train_rows = num_samples - num_samples // self.cfg.outer_fold
            num_features = meta.get("num_features")
            if num_features is None:
                dataset = Dataset.load_from_openml(
                    self.cfg.openml_dataset_id, self.cfg.target_col, task.dataset_type,
                )
                num_features = len(dataset.X.columns)
            reason = BASELINE_CONTEXTS[self.cfg.context].unsupported_reason(
                task.dataset_type, train_rows, int(num_features), task.num_classes,
            )
            return reason is not None, reason

        if self.cfg.mode == RunMode.TABARENA:
            if task is None:
                raise ValueError("mode='tabarena' requires openml_task_id.")
        
            if self.cfg.context in {
                ContextName.TABPFN2, ContextName.TABPFN2_5, ContextName.TABPFN2_6, ContextName.TABPFN3,
            }:
                if self.cfg.openml_task_id == 363691:
                    print(
                        f"[SKIP] model={self.cfg.context} | "
                        f"task={self.cfg.openml_task_id}"
                    )
                    return True, "contains string features. TabPFN cannot handle string"

            if self.cfg.openml_dataset_id is not None:
                meta = Dataset.get_meta_from_id(self.cfg.openml_dataset_id)

                num_samples = int(meta["num_samples"])
                num_features = int(meta["num_features"])

                if num_samples > 2500 and self.cfg.seed >= 3:
                    print(
                        f"[SKIP] dataset_id={self.cfg.openml_dataset_id} | "
                        f"samples={num_samples} | seed={self.cfg.seed}"
                    )
                    return True, "too many samples for additional seeds. TabArena rules"

                if self.cfg.context == ContextName.TABPFN2:
                    if num_samples > 10_000:
                        print(
                            f"[SKIP] model={self.cfg.context} | "
                            f"samples={num_samples}"
                        )
                        return True, "samples exceed 10k limit"

                    if num_features > 500:
                        print(
                            f"[SKIP] model={self.cfg.context} | "
                            f"features={num_features}"
                        )
                        return True, "features exceed 500 limit"

                    if task.dataset_type == DatasetType.CLASSIFICATION:
                        if task.num_classes > 10:
                            print(
                                f"[SKIP] model={self.cfg.context} | "
                                f"classes={task.num_classes}"
                            )
                            return True, "too many classes (>10)"

                elif self.cfg.context == ContextName.TABICLV2:
                    if num_samples > 100_000:
                        print(
                            f"[SKIP] model={self.cfg.context} | "
                            f"samples={num_samples}"
                        )
                        return True, "samples exceed 100k limit"

                    if num_features > 500:
                        print(
                            f"[SKIP] model={self.cfg.context} | "
                            f"features={num_features}"
                        )
                        return True, "features exceed 500 limit"

                elif self.cfg.context in {ContextName.TABPFN2_5, ContextName.TABPFN2_6}:
                    if num_samples > 100_000:
                        print(
                            f"[SKIP] model={self.cfg.context} | "
                            f"samples={num_samples}"
                        )
                        return True, "samples exceed 100k limit"

                    if num_features > 2_000:
                        print(
                            f"[SKIP] model={self.cfg.context} | "
                            f"features={num_features}"
                        )
                        return True, "features exceed 2000 limit"

        if (
            self.cfg.mode == RunMode.TABARENA and not self.cfg.baseline_only
            and self.cfg.context in {ContextName.TABPFN3, ContextName.TABPFN3_5, ContextName.TABPFN3_5_FAST}
        ):
            meta = Dataset.get_meta_from_id(self.cfg.openml_dataset_id)
            train_rows = int(meta["num_samples"]) - int(meta["num_samples"]) // self.cfg.outer_fold
            reason = BASELINE_CONTEXTS[self.cfg.context].unsupported_reason(
                task.dataset_type, train_rows, int(meta["num_features"]), task.num_classes,
            )
            if reason is not None:
                return True, reason

        if self.cfg.baseline_only:
            return False, None

        if self.cfg.iterator == IteratorType.FIXED:
            if self.cfg.pruners != [FIXED_MARKER]:
                print(f"[SKIP] iterator=fixed | pruners={self.cfg.pruners}")
                return True, "invalid pruner setup for fixed iterator"

        elif self.cfg.iterator == IteratorType.SEARCH:
            if FIXED_MARKER in self.cfg.pruners:
                print(f"[SKIP] iterator=search | contains FIXED")
                return True, "fixed marker not allowed in search"

        return False, None

    def _is_retryable_db_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()

        retry_markers = [
            "timeout",
            "timed out",
            "lock wait timeout",
            "deadlock",
            "lost connection",
            "server has gone away",
            "connection refused",
            "connection aborted",
            "connection reset",
            "operationalerror",
            "interfaceerror",
            "could not connect",
            "too many connections",
        ]

        return any(marker in msg for marker in retry_markers)

    def _retry_db_call(
        self,
        fn,
        *args,
        label: str,
        max_attempts: int = 5,
        sleep_seconds: float = 2.0,
        **kwargs,
    ) -> bool:
        for attempt in range(1, max_attempts + 1):
            try:
                fn(*args, **kwargs)
                return True
            except Exception as e:
                retryable = self._is_retryable_db_error(e)

                if not retryable:
                    print(f"[DB][{label}] Nicht-retrybarer Fehler: {e}")
                    return False

                if attempt >= max_attempts:
                    print(
                        f"[DB][{label}] Not saved after {max_attempts} attempts: {e}"
                    )
                    return False

                print(
                    f"[DB][{label}] Versuch {attempt}/{max_attempts} fehlgeschlagen: {e} | "
                    f"neuer Versuch in {sleep_seconds:.1f}s"
                )
                time.sleep(sleep_seconds)

        return False

    def _save_skipped_results(self, messsage: str) -> None:
        if self.cfg is None:
            raise ValueError("cfg ist nicht gesetzt.")

        if self.cfg.openml_dataset_id is None:
            raise ValueError("Für skipped results fehlt openml_dataset_id.")

        meta = Dataset.get_meta_from_id(self.cfg.openml_dataset_id)

        task_type = None
        if self.cfg.openml_task_id is not None:
            task = OpenMLTaskBuilder().build_task(self.cfg.openml_task_id)
            task_type = task.dataset_type

        self._retry_db_call(
            self.result_processor.process_results,
            {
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
                "final_skipped_message": messsage
            },
            label="process_results/skipped",
        )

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

        self._retry_db_call(
            self.result_processor.process_results,
            {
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
                "final_skipped_message": ""
            },
            label="process_results/final",
        )

    def _on_pipeline_step_finished(
        self,
        *,
        pipeline: PrunerPipeline,
        pruner: Optional[BasePruner],
        global_step: int,
        outer_fold_idx: int,
    ) -> None:
        if pruner is None:
            if pipeline.base_snap is None:
                raise ValueError("pipeline.base_snap ist None.")

            self._log_snapshot(
                global_step=global_step,
                kind="BASE",
                snap=pipeline.base_snap,
                outer_fold_idx=outer_fold_idx,
                meta=(
                    self.run_executer.ctx.model_metadata()
                    if self.cfg.baseline_only and isinstance(self.run_executer.ctx, BaselineContext) else {}
                ),
            )
            return

        if isinstance(pruner, TransformerBlockPruner):
            for block in pruner.blocks:
                if not block.success or block.snapshot is None:
                    continue

                self._log_snapshot(
                    global_step=global_step,
                    kind=pruner.shortname,
                    snap=block.snapshot,
                    outer_fold_idx=outer_fold_idx,
                    meta={"block_idx": block.block_idx},
                )
                global_step += 1
            return

        if pruner.last_snapshot is None:
            return

        pruner_step: PrunerStep = pruner.get_pruner_step(step_index=global_step)

        self._log_snapshot(
            global_step=global_step,
            kind=pruner.shortname,
            snap=pruner.last_snapshot,
            outer_fold_idx=outer_fold_idx,
            meta=asdict(pruner_step),
        )

    def _log_snapshot(
        self,
        *,
        global_step: int,
        kind: str,
        snap: ModelSnapshot,
        outer_fold_idx: int,
        meta: Dict[str, Any],
    ) -> None:
        self._retry_db_call(
            self.result_processor.process_logs,
            {
                "pipeline_steps": {
                    "step": global_step,
                    "kind": kind,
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
                    "meta": json.dumps(meta),
                }
            },
            label=f"process_logs/{kind}/step_{global_step}",
        )
