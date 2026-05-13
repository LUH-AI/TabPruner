from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Optional

import torch

from context.context_builder import ContextBuilder
from context.base_context import ActivePruningState, BaseContext
from run_config import RunConfig
from run_io import RunIO


class RestoreExecuter:
    def __init__(self, cfg: RunConfig) -> None:
        """Initialize the RestoreExecuter with a run configuration and a RunIO helper."""
        self.cfg: RunConfig = cfg
        self.io = RunIO(cfg)

    def restore(self, restore_path: str) -> Path:
        """Load a sparse pruning state from disk, apply it to a freshly built context, evaluate, and save the restored model."""
        restore_path = restore_path.strip().strip('"').strip("'")

        print(f"Path: {restore_path}")
        src = Path(restore_path)

        if not src.is_file():
            raise FileNotFoundError(f"Restore file not found: {src}")

        pruning_state = self._load_sparse_pruning_state(src)
        if pruning_state is None:
            raise ValueError("No pruning_state found in the restore file.")

        print("Building context as in normal mode ...")
        ctx = ContextBuilder.build_context(self.cfg)

        self._set_restore_outer_fold(ctx)

        print("Running fast_pruning on restore model ...")
        ctx.run_fast_pruning(
            pruning_state=pruning_state,
            model=ctx.model,
        )

        print("Evaluating restored model ...")
        active_outer = ctx.active_outer_fold_runtime

        test_result = ctx.compute_quality_on_fold_runtime(
            active_outer.outer_fold.test_fold,
            active_outer.outer_model,
        )

        print()
        print("=" * 80)
        print("RESTORED MODEL QUALITY")
        print("=" * 80)
        print(f"Test quality:      {test_result.metric_value}")
        print(f"Test duration:     {test_result.duration_time}")
        print("=" * 80)

        out_path = self._build_output_path(src)
        torch.save(ctx.model, out_path)

        print(f"Restore model saved: {out_path}")
        return out_path

    def _set_restore_outer_fold(self, ctx: BaseContext) -> None:
        """Set the active outer fold index on the context to the value specified in the run config."""
        if ctx.base_state is None:
            raise RuntimeError("base_state is not initialized.")

        outer_idx = int(self.cfg.runner_outer_fold)

        if outer_idx == -1:
            raise ValueError(
                "Restore requires a concrete runner_outer_fold. "
                "runner_outer_fold=-1 is only meaningful for normal runs."
            )

        if outer_idx < 0 or outer_idx >= len(ctx.base_state.outer_fold_runtimes):
            raise IndexError(
                f"runner_outer_fold={outer_idx} is invalid. "
                f"Available range is 0 to {len(ctx.base_state.outer_fold_runtimes) - 1}."
            )

        ctx.active_outer_fold_idx = outer_idx
        ctx.reset_working_to_base()

    def _load_sparse_pruning_state(self, path: Path) -> Optional[ActivePruningState]:
        """Deserialize a sparse pruning state checkpoint from a .pt or .pt.zip file and convert it to a dense ActivePruningState."""
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                raw_bytes = zf.read("data.pt")

            sparse_ckpt = torch.load(
                io.BytesIO(raw_bytes),
                map_location="cpu",
                weights_only=False,
            )
        else:
            sparse_ckpt = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

        return self.io.dense_pruning_state_from_sparse(
            sparse_ckpt,
            device="cpu",
        )

    def _build_output_path(self, src: Path) -> Path:
        """Derive the output .pt path for the restored model by appending '_restored_model' to the source filename stem."""
        if src.name.endswith(".pt.zip"):
            return src.with_name(src.name[:-7] + "_restored_model.pt")

        if src.suffix == ".pt":
            return src.with_name(src.stem + "_restored_model.pt")

        return src.with_name(src.name + "_restored_model.pt")