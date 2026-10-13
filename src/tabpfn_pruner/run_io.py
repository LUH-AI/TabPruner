from __future__ import annotations

import copy
import io
import json
import shutil
import sys
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from constants import ContextName, StorageMode
from context.base_context import (
    ActiveMLPState,
    ActivePruningState,
    ActiveTransformerBlockState,
)
from context.model_context import ModelSnapshot
from paths import PROJECT_ROOT, project_path
from pruner.base_pruner import BasePruner
from pruner.transformer_block_pruner import TransformerBlockPruner
from pruner_pipeline import PrunerPipeline
from run_config import RunConfig


class Tee(io.TextIOBase):
    """
    This class controls the io streams.
    """

    def __init__(self, *streams: io.TextIOBase) -> None:
        """Store the output streams that will receive duplicated writes."""
        self.streams = streams

    def write(self, data: str) -> int:
        """Write data to all streams and flush each one, returning the number of characters written."""
        for s in self.streams:
            s.write(data)
        for s in self.streams:
            s.flush()
        return len(data)

    def flush(self) -> None:
        """Flush all underlying streams."""
        for s in self.streams:
            s.flush()


class RunIO:
    """
    This class manages the io.
    """

    def __init__(self, cfg: RunConfig) -> None:
        """Initialize RunIO with a run configuration and empty run directory state."""
        self.run_dir: Path
        self.log_path: Path
        self.timestamp: str
        self.project_root: Path = PROJECT_ROOT
        self.cfg = cfg
        self._last_storage_modes: set[str] = set(cfg.storage_mode or [])

    def create_run_dir(self) -> None:
        """
        Create the standard dirs.
        """
        base_dir = project_path("artifacts", "runs")
        base_dir.mkdir(parents=True, exist_ok=True)

        self.timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
        run_id = uuid.uuid4().hex[:8]

        run_name = f"run_{self.timestamp}_{run_id}"
        self.run_dir = base_dir / run_name
        self.run_dir.mkdir(parents=True, exist_ok=False)

        self.log_path = self.run_dir / f"tabpfn_prune_log_{self.timestamp}_{run_id}.txt"

    @contextmanager
    def logging_to_file(self):
        """
        The logging manager writes in file and console if allowed.
        """
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        log_file = open(self.log_path, "w", encoding="utf-8")

        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)

        try:
            yield
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log_file.close()

    def save_runner_config(
        self,
        pipeline: PrunerPipeline,
        outer_fold_idx: int,
    ) -> None:
        """
        Saves the runner json to the location set in instance.
        """
        if self.cfg.runner is not None:
            src = Path(self.cfg.runner)
            if not src.is_file():
                print(f"Warning: Runner JSON '{src}' does not exist and cannot be copied.")
                return

            dst_path = self.run_dir / f"runner_config_fold_{outer_fold_idx}_{src.name}"

            try:
                shutil.copy2(src, dst_path)
                print(f"Runner JSON copied from previous run: {dst_path}")
            except Exception as e:
                print(f"Warning: Could not copy Runner JSON '{src}' to '{dst_path}': {e}")
            return

        self.cfg.runner_outer_fold = outer_fold_idx
        runner_info = self.cfg.to_runner_json(pipeline=pipeline)
        runner_path = self.run_dir / f"runner_config_fold_{outer_fold_idx}_{self.timestamp}.json"

        with open(runner_path, "w", encoding="utf-8") as f:
            json.dump(runner_info, f, indent=2)

        print(f"Runner JSON saved: {runner_path}")

    def get_step_dir(self, step_name: str) -> Path:
        """Return the path to a named step subdirectory within the run directory, creating it if needed."""
        step_dir = self.run_dir / step_name
        step_dir.mkdir(parents=True, exist_ok=True)
        return step_dir

    def _get_fold_dir(self, base_dir_name: str, outer_fold_idx: int) -> Path:
        """Return the path to a per-fold subdirectory under a named base directory, creating it if needed."""
        fold_dir = self.run_dir / base_dir_name / f"fold_{outer_fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        return fold_dir

    def _build_checkpoint_name(
        self,
        *,
        global_step: int,
        outer_fold_idx: int,
        label: str,
    ) -> str:
        """Build a unique checkpoint directory name from the global step, fold index, label, and run timestamp."""
        return f"checkpoint{global_step:03d}_fold_{outer_fold_idx}_{label}_{self.timestamp}"
    
    def _serialize_model(self, model: Any) -> bytes:
        """Serialize a model to raw bytes, using a wrapped checkpoint format for TabICLv2 models."""
        buffer = io.BytesIO()

        if self.cfg.context in {ContextName.TABICL, ContextName.TABICLV2}:
            checkpoint = {
                "__format__": "tabiclv2_model_with_backbone_v1",
                "wrapper": model,
                "backbone_attr": "model_",
                "backbone": model.model_,
            }
            torch.save(checkpoint, buffer)
        else:
            torch.save(model, buffer)

        return buffer.getvalue()


    def _restore_model_checkpoint(self, checkpoint: Any) -> Any:
        """Unwrap a TabICLv2 checkpoint dict and restore its backbone attribute, or return the checkpoint as-is."""
        if (
            isinstance(checkpoint, dict)
            and checkpoint.get("__format__") == "tabiclv2_model_with_backbone_v1"
        ):
            model = checkpoint["wrapper"]
            setattr(model, checkpoint["backbone_attr"], checkpoint["backbone"])
            return model

        return checkpoint


    def _materialize_model_for_checkpoint(
        self,
        *,
        pipeline: PrunerPipeline,
        model: Any,
        pruning_state: Optional[ActivePruningState],
    ) -> Any:
        """Return a deep copy of the model with pruning applied for TabICLv2, or the original model otherwise."""
        if pruning_state is None:
            return model

        if self.cfg.context != ContextName.TABICLV2:
            return model

        if pipeline._last_ctx is None:
            raise RuntimeError("pipeline._last_ctx is None. Model cannot be materialized.")

        model_to_save = copy.deepcopy(model)

        pipeline._last_ctx.run_fast_pruning(
            pruning_state=pruning_state,
            model=model_to_save,
        )

        return model_to_save

    def save_snapshot_checkpoint(
        self,
        *,
        pipeline: PrunerPipeline,
        snapshot: ModelSnapshot,
        model: Any,
        pruning_state: Optional[ActivePruningState],
        label: str,
        global_step: int,
        outer_fold_idx: int,
    ) -> str:
        """Save a model checkpoint for a given snapshot, populate its byte-size fields, and return the checkpoint name."""
        checkpoint_name = self._build_checkpoint_name(
            global_step=global_step,
            outer_fold_idx=outer_fold_idx,
            label=label,
        )

        bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip = self.save_checkpoint(
            pipeline=pipeline,
            model=model,
            pruning_state=pruning_state,
            checkpoint_name=checkpoint_name,
            outer_fold_idx=outer_fold_idx,
        )

        snapshot.bytes_raw = bytes_raw
        snapshot.bytes_sparsity = bytes_sparsity
        snapshot.bytes_raw_zip = bytes_raw_zip
        snapshot.bytes_sparsity_zip = bytes_sparsity_zip

        return checkpoint_name

    def save_pipeline_step(
        self,
        *,
        pipeline: PrunerPipeline,
        pruner: Optional[BasePruner],
        global_step: int,
        outer_fold_idx: int,
    ) -> None:
        """Save the checkpoint(s) associated with a single pipeline step, dispatching on pruner type."""
        if pruner is None:
            if pipeline.base_snap is None:
                raise ValueError("pipeline.base_snap is None.")
            if pipeline.base_model is None:
                raise ValueError("pipeline.base_model is None.")

            self.save_snapshot_checkpoint(
                snapshot=pipeline.base_snap,
                model=pipeline.base_model,
                pruning_state=pipeline.base_pruning_state,
                label="BASE",
                global_step=global_step,
                outer_fold_idx=outer_fold_idx,
                pipeline=pipeline
            )
            return

        if isinstance(pruner, TransformerBlockPruner):
            step = global_step

            for block in pruner.blocks:
                if not block.success or block.snapshot is None or block.model is None:
                    continue

                self.save_snapshot_checkpoint(
                    snapshot=block.snapshot,
                    model=block.model,
                    pruning_state=block.pruning_state,
                    label=f"{pruner.shortname}_block{block.block_idx}",
                    global_step=step,
                    outer_fold_idx=outer_fold_idx,
                    pipeline=pipeline
                )
                step += 1
            return

        if pruner.last_snapshot is None or pruner.last_model is None:
            return

        self.save_snapshot_checkpoint(
            snapshot=pruner.last_snapshot,
            model=pruner.last_model,
            pruning_state=pruner.last_pruning_state,
            label=pruner.shortname,
            global_step=global_step,
            outer_fold_idx=outer_fold_idx,
            pipeline=pipeline
        )

    def save_checkpoint(
        self,
        *,
        pipeline: PrunerPipeline,
        model: Any,
        pruning_state: Optional[ActivePruningState],
        checkpoint_name: str,
        outer_fold_idx: int,
    ) -> Tuple[int, Optional[int], int, Optional[int]]:
        """Serialize and write the model and sparse pruning state to disk according to the configured storage modes, returning their raw and zipped byte sizes."""
        fold_dir = self._get_fold_dir("checkpoints", outer_fold_idx)
        step_dir = fold_dir / checkpoint_name
        step_dir.mkdir(parents=True, exist_ok=True)

        model_path = step_dir / "model.pt"
        model_zip_path = step_dir / "model.pt.zip"
        pruning_state_sparse_path = step_dir / "pruning_state_sparse.pt"
        pruning_state_sparse_zip_path = step_dir / "pruning_state_sparse.pt.zip"

        model_to_save = self._materialize_model_for_checkpoint(
            pipeline=pipeline,
            model=model,
            pruning_state=pruning_state,
        )

        raw_model_bytes = self._serialize_model(model_to_save)
        bytes_raw = len(raw_model_bytes)

        zipped_model_bytes = self._zip_to_bytes(raw_model_bytes)
        bytes_raw_zip = len(zipped_model_bytes)

        sparse_pruning_bytes, zipped_sparse_pruning_bytes = self._serialize_pruning_state(pruning_state)
        bytes_sparsity = len(sparse_pruning_bytes) if sparse_pruning_bytes is not None else None
        bytes_sparsity_zip = len(zipped_sparse_pruning_bytes) if zipped_sparse_pruning_bytes is not None else None

        if not self._last_storage_modes:
            return bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip

        if StorageMode.NORMAL in self._last_storage_modes:
            with open(model_path, "wb") as f:
                f.write(raw_model_bytes)

            if sparse_pruning_bytes is not None:
                with open(pruning_state_sparse_path, "wb") as f:
                    f.write(sparse_pruning_bytes)

        if StorageMode.ZIPPED in self._last_storage_modes:
            with open(model_zip_path, "wb") as f:
                f.write(zipped_model_bytes)

            if zipped_sparse_pruning_bytes is not None:
                with open(pruning_state_sparse_zip_path, "wb") as f:
                    f.write(zipped_sparse_pruning_bytes)

        return bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip

    def _serialize_pruning_state(
        self, pruning_state: Optional[ActivePruningState]
    ) -> Tuple[Optional[bytes], Optional[bytes]]:
        """Serialize available pruning state; baseline models have no mask artifact."""
        if pruning_state is None:
            return None, None
        buffer = io.BytesIO()
        torch.save(self._pruning_state_to_sparse_checkpoint(pruning_state), buffer)
        raw = buffer.getvalue()
        return raw, self._zip_to_bytes(raw)

    def _zip_to_bytes(self, data: bytes) -> bytes:
        """Compress raw bytes with DEFLATE (falling back to STORED) and return the resulting ZIP archive as bytes."""
        buffer = io.BytesIO()
        compression = zipfile.ZIP_DEFLATED
        try:
            with zipfile.ZipFile(buffer, mode="w", compression=compression, compresslevel=9) as zf:
                zf.writestr("data.pt", data)
        except (TypeError, RuntimeError):
            with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("data.pt", data)
        return buffer.getvalue()

    def save_final_model(self, pipeline: PrunerPipeline, outer_fold_idx: int) -> str:
        """
        Saves the final model checkpoint.
        Structure:
        - final/fold_n/
        """
        if pipeline.final_model is None:
            raise ValueError("pipeline.final_model is None and cannot be saved.")
        if pipeline.final_snap is None:
            raise ValueError("pipeline.final_snap is None and cannot be saved.")

        final_dir = self._get_fold_dir("final", outer_fold_idx)

        final_model_path = final_dir / f"model_fold_{outer_fold_idx}.pt"
        final_model_zip_path = final_dir / f"model_fold_{outer_fold_idx}.pt.zip"
        final_pruning_state_sparse_path = final_dir / f"pruning_state_sparse_fold_{outer_fold_idx}.pt"
        final_pruning_state_sparse_zip_path = final_dir / f"pruning_state_sparse_fold_{outer_fold_idx}.pt.zip"

        raw_model_bytes = self._serialize_model(pipeline.final_model)

        zipped_model_bytes = self._zip_to_bytes(raw_model_bytes)

        sparse_pruning_bytes, zipped_sparse_pruning_bytes = self._serialize_pruning_state(pipeline.final_pruning_state)

        pipeline.final_snap.bytes_raw = len(raw_model_bytes)
        pipeline.final_snap.bytes_sparsity = len(sparse_pruning_bytes) if sparse_pruning_bytes is not None else None
        pipeline.final_snap.bytes_raw_zip = len(zipped_model_bytes)
        pipeline.final_snap.bytes_sparsity_zip = (
            len(zipped_sparse_pruning_bytes) if zipped_sparse_pruning_bytes is not None else None
        )

        if not self._last_storage_modes:
            print("Final not saved because storage_mode is empty.")
            return str(final_model_path)

        if StorageMode.NORMAL in self._last_storage_modes:
            with open(final_model_path, "wb") as f:
                f.write(raw_model_bytes)

            if sparse_pruning_bytes is not None:
                with open(final_pruning_state_sparse_path, "wb") as f:
                    f.write(sparse_pruning_bytes)

        if StorageMode.ZIPPED in self._last_storage_modes:
            with open(final_model_zip_path, "wb") as f:
                f.write(zipped_model_bytes)

            if zipped_sparse_pruning_bytes is not None:
                with open(final_pruning_state_sparse_zip_path, "wb") as f:
                    f.write(zipped_sparse_pruning_bytes)

        print(f"Final saved: {final_dir}")
        return str(final_model_path)

    def save_step_metadata(
        self,
        *,
        step_name: str,
        data: Dict[str, Any],
    ) -> Path:
        """
        Saves metadata json inside one step directory.
        """
        step_dir = self.get_step_dir(step_name)
        meta_path = step_dir / "meta.json"

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        return meta_path

    def load_checkpoint(
        self,
        *,
        checkpoint_dir: Path,
        zipped: bool = False,
        map_location: str = "cpu",
    ) -> Tuple[Any, Optional[ActivePruningState]]:
        """
        Loads a stored checkpoint from one step directory.
        """
        checkpoint_dir = Path(checkpoint_dir)

        if zipped:
            model_zip_path = checkpoint_dir / "model.pt.zip"
            if not model_zip_path.is_file():
                raise FileNotFoundError(f"Zipped model not found: {model_zip_path}")

            with zipfile.ZipFile(model_zip_path, "r") as zf:
                raw_bytes = zf.read("data.pt")

            checkpoint = torch.load(
                io.BytesIO(raw_bytes),
                map_location=map_location,
                weights_only=False,
            )
            model = self._restore_model_checkpoint(checkpoint)

        else:
            model_path = checkpoint_dir / "model.pt"
            if not model_path.is_file():
                raise FileNotFoundError(f"Model not found: {model_path}")

            checkpoint = torch.load(
                model_path,
                map_location=map_location,
                weights_only=False,
            )
            model = self._restore_model_checkpoint(checkpoint)

        pruning_state: Optional[ActivePruningState] = None

        if zipped:
            pruning_state_sparse_zip_path = checkpoint_dir / "pruning_state_sparse.pt.zip"

            if pruning_state_sparse_zip_path.is_file():
                with zipfile.ZipFile(pruning_state_sparse_zip_path, "r") as zf:
                    raw_bytes = zf.read("data.pt")

                sparse_pruning_state = torch.load(
                    io.BytesIO(raw_bytes),
                    map_location=map_location,
                    weights_only=False,
                )
                pruning_state = self.dense_pruning_state_from_sparse(
                    sparse_pruning_state,
                    device=map_location,
                )

        else:
            pruning_state_sparse_path = checkpoint_dir / "pruning_state_sparse.pt"

            if pruning_state_sparse_path.is_file():
                sparse_pruning_state = torch.load(
                    pruning_state_sparse_path,
                    map_location=map_location,
                    weights_only=False,
                )
                pruning_state = self.dense_pruning_state_from_sparse(
                    sparse_pruning_state,
                    device=map_location,
                )

        return model, pruning_state

    def _pruning_state_to_sparse_checkpoint(
        self,
        pruning_state: Optional[ActivePruningState],
    ) -> Dict[str, Any]:
        """Convert an ActivePruningState into a sparse, serializable dictionary by storing only non-zero mask indices."""
        out: Dict[str, Any] = {
            "__format__": "sparse_pruning_state_v1",
            "__torch_version__": torch.__version__,
            "blocks": [],
        }

        if pruning_state is None:
            out["is_none"] = True
            return out

        blocks_out: List[Dict[str, Any]] = out["blocks"]

        for block in pruning_state.blocks:
            block_out: Dict[str, Any] = {
                "path": block.path,
                "removed": bool(block.removed),
                "mlps": [],
            }

            for mlp in block.mlps:
                mask = mlp.mask
                if mask is None:
                    mlp_out = {
                        "path": mlp.path,
                        "mask_is_none": True,
                    }
                    block_out["mlps"].append(mlp_out)
                    continue

                mask_cpu = mask.detach().cpu()
                shape = tuple(mask_cpu.shape)
                flat = mask_cpu.reshape(-1)
                idx = (flat != 0).nonzero(as_tuple=False).reshape(-1)

                mlp_out = {
                    "path": mlp.path,
                    "shape": shape,
                    "indices": idx.to(torch.int32),
                }
                block_out["mlps"].append(mlp_out)

            blocks_out.append(block_out)

        return out

    def dense_pruning_state_from_sparse(
        self,
        sparse_ckpt: Dict[str, Any],
        *,
        device: Any = None,
    ) -> Optional[ActivePruningState]:
        """Reconstruct a dense ActivePruningState from a sparse checkpoint dictionary, restoring full mask tensors from stored indices."""
        fmt = sparse_ckpt.get("__format__", "")
        if fmt != "sparse_pruning_state_v1":
            raise ValueError("Unknown sparse pruning state format.")

        if sparse_ckpt.get("is_none", False):
            return None

        blocks_in = sparse_ckpt.get("blocks", [])
        blocks_out: List[ActiveTransformerBlockState] = []

        for block_info in blocks_in:
            mlps_out: List[ActiveMLPState] = []

            for mlp_info in block_info.get("mlps", []):
                if mlp_info.get("mask_is_none", False):
                    mlps_out.append(
                        ActiveMLPState(
                            path=mlp_info["path"],
                            mask=None,
                        )
                    )
                    continue

                shape = tuple(mlp_info["shape"])
                indices = mlp_info["indices"].to(torch.long)

                total = 1
                for dim in shape:
                    total *= int(dim)

                mask_flat = torch.zeros(total, dtype=torch.float32)
                if indices.numel() > 0:
                    mask_flat[indices] = 1.0

                mask = mask_flat.view(shape)

                if device is not None:
                    mask = mask.to(device)

                mlps_out.append(
                    ActiveMLPState(
                        path=mlp_info["path"],
                        mask=mask,
                    )
                )

            blocks_out.append(
                ActiveTransformerBlockState(
                    path=block_info["path"],
                    removed=bool(block_info.get("removed", False)),
                    mlps=mlps_out,
                )
            )

        return ActivePruningState(blocks=blocks_out)
