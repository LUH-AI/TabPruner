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
        self.cfg: RunConfig = cfg
        self.io = RunIO(cfg)

    def restore(self, restore_path: str) -> Path:
        restore_path = restore_path.strip().strip('"').strip("'")

        print(f"Pfad: {restore_path}")
        src = Path(restore_path)

        if not src.is_file():
            raise FileNotFoundError(f"Restore-Datei nicht gefunden: {src}")

        pruning_state = self._load_sparse_pruning_state(src)
        if pruning_state is None:
            raise ValueError("Kein pruning_state in der Restore-Datei gefunden.")

        print("Baue Context wie im normalen Modus ...")
        ctx = ContextBuilder.build_context(self.cfg)

        self._set_restore_outer_fold(ctx)

        print("Führe fast_pruning auf Restore-Modell aus ...")
        ctx.run_fast_pruning(
            pruning_state=pruning_state,
            model=ctx.model,
        )

        print("Evaluiere restored model ...")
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

        print(f"Restore-Modell gespeichert: {out_path}")
        return out_path

    def _set_restore_outer_fold(self, ctx: BaseContext) -> None:
        if ctx.base_state is None:
            raise RuntimeError("base_state ist nicht initialisiert.")

        outer_idx = int(self.cfg.runner_outer_fold)

        if outer_idx == -1:
            raise ValueError(
                "Restore benötigt einen konkreten runner_outer_fold. "
                "runner_outer_fold=-1 ist nur für normale Runs sinnvoll."
            )

        if outer_idx < 0 or outer_idx >= len(ctx.base_state.outer_fold_runtimes):
            raise IndexError(
                f"runner_outer_fold={outer_idx} ist ungültig. "
                f"Verfügbar sind 0 bis {len(ctx.base_state.outer_fold_runtimes) - 1}."
            )

        ctx.active_outer_fold_idx = outer_idx
        ctx.reset_working_to_base()

    def _load_sparse_pruning_state(self, path: Path) -> Optional[ActivePruningState]:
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
        if src.name.endswith(".pt.zip"):
            return src.with_name(src.name[:-7] + "_restored_model.pt")

        if src.suffix == ".pt":
            return src.with_name(src.stem + "_restored_model.pt")

        return src.with_name(src.name + "_restored_model.pt")