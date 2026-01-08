from __future__ import annotations

import os
import json
import shutil
from dataclasses import asdict
from datetime import datetime
from contextlib import contextmanager
from typing import Any, Dict, Tuple, Optional

import sys
import torch

from cli_config import RunConfig
from pruner_pipeline import PrunerPipeline
from pruner_utils import ModelSnapshot, PrunerUtils
from cli_utils import Tee


class RunIO:
    def __init__(self, project_root: str) -> None:
        self.project_root = project_root

    def create_run_dir(self) -> Tuple[str, str, str]:
        base_dir = os.path.join(self.project_root, "artifacts", "runs")
        os.makedirs(base_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        run_dir = os.path.join(base_dir, f"run_{timestamp}")
        os.makedirs(run_dir, exist_ok=True)

        log_path = os.path.join(run_dir, f"tabpfn_prune_log_{timestamp}.txt")
        return run_dir, log_path, timestamp

    @contextmanager
    def logging_to_file(self, log_path: str):
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        log_file = open(log_path, "w", encoding="utf-8")

        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)

        try:
            yield
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log_file.close()

    def save_runner_config_if_needed(
        self,
        cfg: RunConfig,
        pipeline,
        run_dir: str,
        timestamp: str,
    ) -> None:
        if cfg.runner is not None:
            src = cfg.runner
            if not os.path.isfile(src):
                print(f"Warnung: Runner-JSON '{src}' existiert nicht und kann nicht kopiert werden.")
                return

            dst_name = os.path.basename(src)
            dst_path = os.path.join(run_dir, dst_name)

            try:
                shutil.copy2(src, dst_path)
                print(f"Runner-JSON aus vorherigem Lauf kopiert: {dst_path}")
            except Exception as e:
                print(f"Warnung: Konnte Runner-JSON '{src}' nicht nach '{dst_path}' kopieren: {e}")
            return

        runner_info = self.build_runner_json(cfg, pipeline)
        runner_filename = f"runner_config_{timestamp}.json"
        runner_path = os.path.join(run_dir, runner_filename)

        with open(runner_path, "w", encoding="utf-8") as f:
            json.dump(runner_info, f, indent=2)

        print(f"Runner-JSON gespeichert: {runner_path}")

    def build_runner_json(self, cfg: RunConfig, pipeline: PrunerPipeline) -> dict:
        effective_iterations = len(getattr(pipeline, "steps", []) or [])

        parameters = {
            "openml_id": cfg.openml_id,
            "target_col": cfg.target_col,
            "metric": cfg.metric,
            "qt_pct": cfg.qt_pct,
            "qt_avg": cfg.qt_avg,
            "split_pct": cfg.split_pct,
            "pipeline_order": cfg.pipeline_order,

            "iterations": effective_iterations,

            "pruners": cfg.pruners,
            "iterator": cfg.iterator,
            "prepruner": cfg.prepruner,
            "explorer_min_intervals": cfg.explorer_min_intervals,
            "explorer_max_depth": cfg.explorer_max_depth,

            "up_num_intervals": cfg.up_num_intervals,
            "up_attempts_per_width": cfg.up_attempts_per_width,

            "sp_num_intervals": cfg.sp_num_intervals,
            "sp_attempts_per_width": cfg.sp_attempts_per_width,
        }

        pipeline_steps = pipeline.get_runner_steps()

        return {
            "parameters": parameters,
            "pipeline_steps": pipeline_steps,
        }


    def save_checkpoints(
        self,
        pipeline: PrunerPipeline,
        run_dir: str,
        base_nonzero: int,
        base_metric_name: str,
    ) -> None:
        checkpoints_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(checkpoints_dir, exist_ok=True)

        for i, pruner in enumerate(pipeline.steps, start=1):

            snap: ModelSnapshot = pruner.last_snapshot

            nonzero_cp = snap.weights_active_abs
            Q = snap.Q_test
            t_infer = snap.t_infer_test

            pct_pruned = 0.0
            if base_nonzero > 0:
                pct_pruned = 100.0 * (base_nonzero - nonzero_cp) / base_nonzero

            quality_pct = Q * 100.0

            fname = (
                f"checkpoint{i}_"
                f"ParameterPruned={pct_pruned:.2f}_"
                f"Quality={quality_pct:.2f}.pt"
            )
            checkpoint_path = os.path.join(checkpoints_dir, fname)
            torch.save(pruner.last_state, checkpoint_path)

            sparse_fname = fname.replace(".pt", "_sparse.pt")
            sparse_path = os.path.join(checkpoints_dir, sparse_fname)
            sparse_ckpt = self._state_dict_to_sparse_checkpoint(pruner.last_state)
            torch.save(sparse_ckpt, sparse_path)

            print(
                f"Checkpoint gespeichert: {checkpoint_path} | "
                f"{base_metric_name.upper()}={Q:.4f} "
                f"({quality_pct:.2f}%) | "
                f"t_infer={t_infer:.3f}s | "
                f"nonzero={nonzero_cp}\n"
                f"  -> Sparsity-Checkpoint: {sparse_path}"
            )

    def save_final_model(self, pipeline: PrunerPipeline, run_dir: str) -> str:
        final_path = os.path.join(run_dir, "pruned_tab_pfn_final.pt")
        torch.save(pipeline.final_state, final_path)
        print(f"Final gespeichert: {final_path}")
        return final_path

    
    def _state_dict_to_sparse_checkpoint(self, sd: Dict[str, Any], *, sparsify_if_nz_frac_leq: float = 0.30) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "__format__": "sparse_state_dict_v2",
            "__torch_version__": torch.__version__,
            "tensors": {},
            "cfg": {"sparsify_if_nz_frac_leq": float(sparsify_if_nz_frac_leq)},
        }
        tensors: Dict[str, Any] = out["tensors"]


        for k, v in sd.items():
            if not torch.is_tensor(v):
                tensors[k] = {"non_tensor": True, "value": v}
                continue

            t = v.detach().cpu()
            shape = tuple(t.shape)
            dtype_str = str(t.dtype)

            if t.numel() == 0:
                tensors[k] = {"shape": shape, "dtype": dtype_str, "is_empty": True}
                continue

            flat = t.reshape(-1)
            idx = (flat != 0).nonzero(as_tuple=False).reshape(-1)
            nnz = int(idx.numel())
            n = int(flat.numel())

            if nnz == 0:
                tensors[k] = {"shape": shape, "dtype": dtype_str, "all_zero": True}
                continue

            nz_frac = nnz / n

            if nz_frac > sparsify_if_nz_frac_leq:
                tensors[k] = {
                    "shape": shape,
                    "dtype": dtype_str,
                    "dense": True,
                    "values": t,
                    "nnz": nnz,
                    "n": n,
                    "nz_frac": float(nz_frac),
                }
                continue

            vals = flat[idx]
            tensors[k] = {
                "shape": shape,
                "dtype": dtype_str,
                "dense": False,
                "indices": idx.to(torch.int32),
                "values": vals,
                "nnz": nnz,
                "n": n,
                "nz_frac": float(nz_frac),
            }

        return out
    

    @staticmethod
    def dense_state_dict_from_sparse(sparse_ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        fmt = sparse_ckpt.get("__format__", "")
        if fmt not in ("sparse_state_dict_v1", "sparse_state_dict_v2"):
            raise ValueError("Unbekanntes Sparse-Checkpoint-Format.")

        tensors_in = sparse_ckpt.get("tensors", {})
        dense: Dict[str, torch.Tensor] = {}

        for k, info in tensors_in.items():
            if info.get("non_tensor", False):
                continue

            shape = tuple(info.get("shape", ()))
            dtype_str = info.get("dtype", "torch.float32")
            dtype = getattr(torch, dtype_str.split(".")[-1]) if dtype_str.startswith("torch.") else torch.float32

            if info.get("is_empty", False):
                dense[k] = torch.empty(shape, dtype=dtype)
                continue

            if info.get("all_zero", False):
                dense[k] = torch.zeros(shape, dtype=dtype)
                continue

            if info.get("dense", False):
                dense[k] = info["values"].to(dtype)
                continue

            idx = info["indices"].to(torch.long)
            vals = info["values"].to(dtype)

            flat = torch.zeros(int(torch.prod(torch.tensor(shape))), dtype=dtype)
            flat[idx] = vals
            dense[k] = flat.view(shape)

        return dense