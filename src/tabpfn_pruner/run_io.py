from __future__ import annotations

import io
import json
import shutil
import sys
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from constants import StorageMode
from paths import PROJECT_ROOT, project_path
from pruner_pipeline import PrunerPipeline
from run_config import RunConfig


class Tee(io.TextIOBase):
    """
    This class controls the io streams
    """
    def __init__(self, *streams: io.TextIOBase) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for s in self.streams:
            s.write(data)
        for s in self.streams:
            s.flush()
        return len(data)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


class RunIO:
    """
    This class manages the io
    """
    def __init__(self) -> None:
        self.run_dir: Path
        self.log_path: Path
        self.timestamp: str
        self.project_root: Path = PROJECT_ROOT

    def create_run_dir(self) -> None:
        """
        Create the standard dirs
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
        The logging manager writes in file and console if allowed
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

    def save_runner_config_if_needed(
        self,
        cfg: RunConfig,
        pipeline,
    ) -> None:
        """
        Saves the runner json to the location set in instance
        """
        if cfg.runner is not None:
            src = Path(cfg.runner)
            if not src.is_file():
                print(f"Warnung: Runner-JSON '{src}' existiert nicht und kann nicht kopiert werden.")
                return

            dst_path = self.run_dir / src.name

            try:
                shutil.copy2(src, dst_path)
                print(f"Runner-JSON aus vorherigem Lauf kopiert: {dst_path}")
            except Exception as e:
                print(f"Warnung: Konnte Runner-JSON '{src}' nicht nach '{dst_path}' kopieren: {e}")
            return

        runner_info = cfg.to_runner_json(pipeline=pipeline)
        runner_path = self.run_dir / f"runner_config_{self.timestamp}.json"

        with open(runner_path, "w", encoding="utf-8") as f:
            json.dump(runner_info, f, indent=2)

        print(f"Runner-JSON gespeichert: {runner_path}")

    def save_checkpoint(
        self,
        *,
        cfg: RunConfig,
        state: Dict[str, Any],
        checkpoint_name: str,
    ) -> Tuple[int, int, int, int]:

        checkpoints_dir = self.run_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        storage_modes = set(cfg.storage_mode or [])

        def _zip_bytes(data: bytes) -> int:
            buffer = io.BytesIO()
            compression = zipfile.ZIP_DEFLATED
            try:
                with zipfile.ZipFile(buffer, mode="w", compression=compression, compresslevel=9) as zf:
                    zf.writestr("data.pt", data)
            except (TypeError, RuntimeError):
                with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_STORED) as zf:
                    zf.writestr("data.pt", data)
            return len(buffer.getvalue())

        # -------- RAW --------
        raw_buffer = io.BytesIO()
        torch.save(state, raw_buffer)
        raw_bytes_data = raw_buffer.getvalue()
        bytes_raw = len(raw_bytes_data)
        bytes_raw_zip = _zip_bytes(raw_bytes_data)

        # -------- SPARSE --------
        sparse_ckpt = self._state_dict_to_sparse_checkpoint(state)

        sparse_buffer = io.BytesIO()
        torch.save(sparse_ckpt, sparse_buffer)
        sparse_bytes_data = sparse_buffer.getvalue()
        bytes_sparsity = len(sparse_bytes_data)
        bytes_sparsity_zip = _zip_bytes(sparse_bytes_data)

        # -------- OPTIONAL FILE SAVE --------
        if StorageMode.NORMAL in storage_modes:
            raw_path = checkpoints_dir / f"{checkpoint_name}.pt"
            sparse_path = checkpoints_dir / f"{checkpoint_name}_sparse.pt"

            with open(raw_path, "wb") as f:
                f.write(raw_bytes_data)

            with open(sparse_path, "wb") as f:
                f.write(sparse_bytes_data)

        if StorageMode.ZIPPED in storage_modes:
            raw_zip_path = checkpoints_dir / f"{checkpoint_name}.pt.zip"
            sparse_zip_path = checkpoints_dir / f"{checkpoint_name}_sparse.pt.zip"

            with open(raw_zip_path, "wb") as f:
                f.write(self._zip_to_bytes(raw_bytes_data))

            with open(sparse_zip_path, "wb") as f:
                f.write(self._zip_to_bytes(sparse_bytes_data))

        return bytes_raw, bytes_sparsity, bytes_raw_zip, bytes_sparsity_zip
    
    def _zip_to_bytes(self, data: bytes) -> bytes:
        buffer = io.BytesIO()
        compression = zipfile.ZIP_DEFLATED
        try:
            with zipfile.ZipFile(buffer, mode="w", compression=compression, compresslevel=9) as zf:
                zf.writestr("data.pt", data)
        except (TypeError, RuntimeError):
            with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("data.pt", data)
        return buffer.getvalue()

    def save_final_model(self, pipeline: PrunerPipeline) -> str:
        """
        Saves the given final state
        Location is set in instance
        """
        final_path = self.run_dir / "pruned_tab_pfn_final.pt"
        torch.save(pipeline.final_state, final_path)
        print(f"Final gespeichert: {final_path}")
        return str(final_path)

    def _state_dict_to_sparse_checkpoint(
        self,
        sd: Dict[str, Any],
        *,
        sparsify_if_nz_frac_leq: float = 0.30,
    ) -> Dict[str, Any]:
        """
        Saves the given state with the given name in sparsity mode if possible
        Sparsity would only work, if number of non-zero weights is < sparsify_if_nz_frac_leq percent
        Location is set in instance
        """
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

    def dense_state_dict_from_sparse(
        self,
        sparse_ckpt: Dict[str, Any],
        *,
        device: Any = None,
    ) -> Dict[str, Any]:
        """
        Restores a state that was saved in sparsity mode
        """
        fmt = sparse_ckpt.get("__format__", "")
        if fmt not in ("sparse_state_dict_v1", "sparse_state_dict_v2"):
            raise ValueError("Unbekanntes Sparse-Checkpoint-Format.")

        tensors_in = sparse_ckpt.get("tensors", {})
        dense: Dict[str, Any] = {}

        for k, info in tensors_in.items():
            if info.get("non_tensor", False):
                dense[k] = info.get("value", None)
                continue

            shape = tuple(info.get("shape", ()))
            dtype_str = info.get("dtype", "torch.float32")

            if not isinstance(dtype_str, str) or not dtype_str.startswith("torch."):
                raise ValueError(f"{k}: Unerwarteter dtype-String: {dtype_str}")
            dtype_name = dtype_str.split(".", 1)[1]
            if not hasattr(torch, dtype_name):
                raise ValueError(f"{k}: Unbekannter torch dtype: {dtype_str}")
            dtype = getattr(torch, dtype_name)

            if info.get("is_empty", False):
                t = torch.empty(shape, dtype=dtype, device=device)
                dense[k] = t
                continue

            if info.get("all_zero", False):
                t = torch.zeros(shape, dtype=dtype, device=device)
                dense[k] = t
                continue

            if info.get("dense", False):
                t = info["values"].to(dtype=dtype, device=device)
                dense[k] = t
                continue

            idx = info["indices"].to(torch.long)
            vals = info["values"].to(dtype=dtype)

            n = 1
            for s in shape:
                n *= int(s)

            if idx.numel() != vals.numel():
                raise ValueError(f"{k}: indices/values length mismatch ({idx.numel()} vs {vals.numel()})")
            if idx.numel() > 0:
                if int(idx.min()) < 0 or int(idx.max()) >= n:
                    raise ValueError(f"{k}: index out of bounds (n={n}, min={int(idx.min())}, max={int(idx.max())})")

            flat = torch.zeros(n, dtype=dtype)
            flat[idx] = vals
            t = flat.view(shape)

            if device is not None:
                t = t.to(device)

            dense[k] = t

        return dense