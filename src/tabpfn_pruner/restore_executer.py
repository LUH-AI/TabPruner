from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Optional

import torch

from config_resolver import ConfigResolver
from context.context_builder import ContextBuilder
from context.base_context import ActivePruningState, BaseContext
from run_config import RunConfig
from run_io import RunIO


class RestoreExecuter:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg: RunConfig = cfg
        self.io = RunIO(cfg)

    def restore(self, restore_path: str) -> Path:
        src = Path(restore_path)
        if not src.is_file():
            raise FileNotFoundError(f"Restore-Datei nicht gefunden: {src}")

        pruning_state = self._load_sparse_pruning_state(src)
        if pruning_state is None:
            raise ValueError("Kein pruning_state in der Restore-Datei gefunden.")

        print("Baue Restore-Context ...")
        ctx = ContextBuilder.build_restore_context(self.cfg)

        print("Führe fast_pruning auf Restore-Modell aus ...")
        ctx.run_fast_pruning(pruning_state=pruning_state, model=ctx.model)

        out_path = self._build_output_path(src)
        torch.save(ctx.model, out_path)

        print(f"Restore-Modell gespeichert: {out_path}")
        return out_path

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

        return self.io.dense_pruning_state_from_sparse(sparse_ckpt, device="cpu")

    def _build_output_path(self, src: Path) -> Path:
        if src.name.endswith(".pt.zip"):
            return src.with_name(src.name[:-7] + "_restored_model.pt")
        if src.suffix == ".pt":
            return src.with_name(src.stem + "_restored_model.pt")
        return src.with_name(src.name + "_restored_model.pt")