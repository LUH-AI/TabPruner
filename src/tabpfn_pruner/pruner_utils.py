from __future__ import annotations

import copy
import os
import threading
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Set, Callable, TypeVar

import numpy as np
import pandas as pd
import psutil
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from tabpfn import TabPFNClassifier
import torch
import torch.nn as nn
import openml
from pathlib import Path


SUPPORTED_METRICS: Set[str] = {"ac", "f1", "auc"}
T = TypeVar("T")

@dataclass
class TabPFNContext:
    """
    This is the context class for the tabpfn
    """
    clf: TabPFNClassifier

    X_context: pd.DataFrame
    y_context: np.ndarray

    X_val: pd.DataFrame
    y_val: np.ndarray

    X_test: pd.DataFrame
    y_test: np.ndarray

    target_used: str
    device: str

@dataclass
class ModelSnapshot:
    """
    This model snapshot is used for statistical use for the database of the gain some
    reference points
    """
    weights_abs: int
    weights_prunable: int
    structs_abs: int
    structs_prunable: int
    weights_active_abs: int
    structs_active_abs: int
    Q_val: float
    t_infer_val: float
    Q_test: Optional[float] = None
    t_infer_test: Optional[float] = None
    ram_val_before_bytes: Optional[int] = None
    ram_val_peak_bytes: Optional[int] = None

    vram_alloc_val_before_bytes: Optional[int] = None
    vram_alloc_val_peak_bytes: Optional[int] = None
    
    def print(self, *, log_label: str, tag: Optional[str] = None) -> None:
        t = tag or "SNAP"
        print(
            f"{log_label} SNAP {t} | "
            f"weights_active_abs={int(self.weights_active_abs)} | "
            f"structs_active_abs={int(self.structs_active_abs)} | "
            f"weights_prunable={int(self.weights_prunable)} | "
            f"structs_prunable={int(self.structs_prunable)}"
        )

@dataclass
class QualityResult:
    metric_name: str
    metric_value: float

class PrunerUtils:
    """
    This class contains functions to evaluation or measuring
    """
    @staticmethod
    def _resolve_device(prefer: Optional[str] = None) -> str:
        if prefer in {"cpu", "cuda"}:
            return prefer
        try:
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @staticmethod
    def _load_openml_dataset(
        openml_id: int,
        target_override: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Returns the dataframe of the given openml id
        First tries offline if cached
        Second tries to download and then stores is to cache
        """
        cache_dir = (Path(__file__).resolve().parent / "../../openml/data").resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)

        parquet_path = cache_dir / f"{openml_id}.parquet"

        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)
            target_name = target_override or str(df.columns[-1])
            print(f"[LOCAL] OpenML {openml_id} geladen aus: {parquet_path}")
            return df, target_name

        print(f"[ONLINE] Lade OpenML-Datensatz {openml_id} ...")
        ds = openml.datasets.get_dataset(openml_id)
        target_name: str = target_override or ds.default_target_attribute

        X, y, _, _ = ds.get_data(target=target_name)
        df: pd.DataFrame = pd.concat([X, y.rename(target_name)], axis=1)

        df.to_parquet(parquet_path, index=False)

        print(
            f"[CACHE] Gespeichert: {ds.name} | Zeilen: {df.shape[0]} | "
            f"Spalten: {df.shape[1]} | Target: {target_name} -> {parquet_path}"
        )
        return df, target_name


    @staticmethod
    def init_tabpfn(
        openml_id: int,
        target_col: Optional[str] = None,
        split_pct: List[int] = None,
        random_state: int = 42,
        device: Optional[str] = None,
    ) -> TabPFNContext:
        """
        Initialize a tabpfn
        In-context learning phase of tabpfn
        Splits the into context, val, test
        """
        t0: float = time.perf_counter()

        if split_pct is None:
            split_pct = [60, 20, 20]

        if len(split_pct) != 3:
            raise ValueError("split_pct muss GENAU 3 Werte enthalten: [context, pruning_val, final_test].")
        if any(v <= 0 for v in split_pct):
            raise ValueError("split_pct: alle Werte müssen > 0 sein.")
        if sum(split_pct) != 100:
            raise ValueError("split_pct: Summe muss 100 ergeben.")

        ctx_pct, val_pct, test_pct = split_pct
        test_size_total = test_pct / 100.0
        val_size_of_trainval = val_pct / (ctx_pct + val_pct)

        data_frame, target_used = PrunerUtils._load_openml_dataset(
            openml_id=openml_id,
            target_override=target_col,
        )

        x: pd.DataFrame = data_frame.drop(columns=[target_used])
        y: np.ndarray = data_frame[target_used].to_numpy()
        print(f"Feature-Matrix: {x.shape} | Zielvektor: {y.shape}")

        print(f"Erzeuge 3-Split (context/val/test) = {ctx_pct}/{val_pct}/{test_pct} ...")

        X_trainval, X_test, y_trainval, y_test = train_test_split(
            x,
            y,
            test_size=test_size_total,
            random_state=random_state,
            stratify=y,
        )

        X_context, X_val, y_context, y_val = train_test_split(
            X_trainval,
            y_trainval,
            test_size=val_size_of_trainval,
            random_state=random_state,
            stratify=y_trainval,
        )

        print(
            f"Context: {X_context.shape[0]} | "
            f"Pruning-Val: {X_val.shape[0]} | "
            f"Final-Test: {X_test.shape[0]}"
        )

        dev: str = PrunerUtils._resolve_device(device)

        clf: TabPFNClassifier = TabPFNClassifier(
            device=dev,
            ignore_pretraining_limits=False,
        )
        print("Initialisiere TabPFN")
        t_fit: float = time.perf_counter()
        clf.fit(X_context, y_context)
        print(f"Initialisierung abgeschlossen. Dauer: {time.perf_counter() - t_fit:.2f}s")
        print(f"Gesamtzeit init: {time.perf_counter() - t0:.2f}s")

        return TabPFNContext(
            clf=clf,
            X_context=X_context,
            y_context=y_context,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            target_used=target_used,
            device=dev,
        )
    
    @staticmethod
    def measure_step_ram_bytes(
        fn: Callable[[], T],
        *,
        sample_interval_s: float = 0.005,
    ) -> Tuple[T, int, int, int]:
        """
        Measures RAM usage before and during the execution of a function.
        """
        proc = psutil.Process(os.getpid())
        rss_before = int(proc.memory_info().rss)
        peak = rss_before
        done = False

        def sampler() -> None:
            nonlocal peak
            while not done:
                rss = int(proc.memory_info().rss)
                if rss > peak:
                    peak = rss
                time.sleep(sample_interval_s)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        try:
            out = fn()
        finally:
            done = True
            th.join(timeout=1.0)

        return out, rss_before, int(peak)
    
    @staticmethod
    def measure_peak_rss_bytes(
        fn: Callable[[], T],
        *,
        sample_interval_s: float = 0.005,
    ) -> Tuple[T, int]:
        """
        Measures the peak RAM usage while executing a function.
        """
        proc = psutil.Process(os.getpid())
        peak = int(proc.memory_info().rss)
        done = False

        def sampler() -> None:
            nonlocal peak
            while not done:
                rss = int(proc.memory_info().rss)
                if rss > peak:
                    peak = rss
                time.sleep(sample_interval_s)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        try:
            out = fn()
        finally:
            done = True
            th.join(timeout=1.0)

        return out, int(peak)

    @staticmethod
    def measure_peak_vram_bytes_cuda(
        fn: Callable[[], T],
        *,
        empty_cache: bool = True,
    ) -> Tuple[T, int, int]:
        """
        Measures the peak CUDA VRAM usage while executing a function.
        """
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA ist nicht verfügbar, kann VRAM nicht messen.")

        torch.cuda.synchronize()
        if empty_cache:
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        out = fn()

        torch.cuda.synchronize()
        peak_alloc = int(torch.cuda.max_memory_allocated())
        peak_res = int(torch.cuda.max_memory_reserved())
        return out, peak_alloc, peak_res

    @staticmethod
    def compute_quality(
        ctx: TabPFNContext,
        metric: str,
        average: str = "macro",
        split: str = "val",  # "val" or "test"
    ) -> QualityResult:
        """
        Evaluates the current tabpfn context of the given metric, average and ether on val oder test set
        """
        m: str = metric.lower()
        if m not in SUPPORTED_METRICS:
            raise ValueError(f"Unbekannte Metrik: {m}. Erlaubt: {sorted(SUPPORTED_METRICS)}")

        split_l = str(split).strip().lower()
        if split_l == "val":
            X_eval = ctx.X_val
            y_true = ctx.y_val
        elif split_l == "test":
            X_eval = ctx.X_test
            y_true = ctx.y_test
        else:
            raise ValueError("split muss 'val' oder 'test' sein.")

        y_proba: np.ndarray = ctx.clf.predict_proba(X_eval)
        y_pred: np.ndarray = np.argmax(y_proba, axis=1)

        classes: Optional[np.ndarray] = getattr(ctx.clf, "classes_", None)

        if classes is not None:
            if y_true.dtype.kind in ("U", "S", "O"):
                class_to_idx: dict = {label: idx for idx, label in enumerate(classes)}
                y_true_idx: np.ndarray = np.array([class_to_idx[val] for val in y_true], dtype=int)
            else:
                class_to_idx = {label: idx for idx, label in enumerate(classes)}
                y_true_idx = np.array([class_to_idx.get(val, val) for val in y_true], dtype=int)
        else:
            y_true_idx = y_true

        if m == "ac":
            val: float = float(accuracy_score(y_true_idx, y_pred))

        elif m == "f1":
            val = float(f1_score(y_true_idx, y_pred, average=average, zero_division=0))

        else:
            try:
                c: int = int(y_proba.shape[1])
                if c == 2:
                    val = float(roc_auc_score(y_true_idx, y_proba[:, 1]))
                else:
                    val = float(
                        roc_auc_score(
                            y_true_idx,
                            y_proba,
                            multi_class="ovr",
                            average=average,
                        )
                    )
            except ValueError:
                val = 0.0

        return QualityResult(metric_name=m, metric_value=val)



    @staticmethod
    def evaluate_Q(
        ctx: TabPFNContext,
        metric: str,
        average: str,
        *,
        split: str = "val",
    ) -> Tuple[float, float]:
        """
        Evaluates the current tabpfn context and measures the process time
        """
        t0 = time.perf_counter()
        q: QualityResult = PrunerUtils.compute_quality(ctx, metric=metric, average=average, split=split)
        dt = time.perf_counter() - t0
        return float(q.metric_value), float(dt)
    
    @staticmethod
    def evaluate_and_snapshot(
        ctx: "TabPFNContext",
        metric: str,
        average: str,
        also_test: bool = True,
    ) -> ModelSnapshot:
        """
        Evaluates the current tabpfn context and returns a snapshot of the current state and snap
        """

        backbone = PrunerUtils.find_backbone_in_classifier(ctx.clf)

        use_cuda = (str(ctx.device).lower() == "cuda") and torch.cuda.is_available()

        def _val_call():
            return PrunerUtils.compute_quality(ctx, metric=metric, average=average, split="val")

        vram_before: Optional[int] = None
        if use_cuda:
            torch.cuda.synchronize()
            vram_before = int(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        q_val, ram_before, ram_peak = PrunerUtils.measure_step_ram_bytes(_val_call)
        dt_val = time.perf_counter() - t0

        vram_peak: Optional[int] = None
        if use_cuda:
            torch.cuda.synchronize()
            vram_peak = int(torch.cuda.max_memory_allocated())

        q_test_val: Optional[float] = None
        dt_test_val: Optional[float] = None

        if also_test:
            t1 = time.perf_counter()
            q_test = PrunerUtils.compute_quality(ctx, metric=metric, average=average, split="test")
            dt_test = time.perf_counter() - t1
            q_test_val = q_test.metric_value
            dt_test_val = dt_test

        return ModelSnapshot(
            weights_abs=PrunerUtils.get_current_weights_abs(backbone),
            weights_prunable=PrunerUtils.get_current_weights_prunable(backbone),
            structs_abs=PrunerUtils.get_current_structures_abs(backbone),
            structs_prunable=PrunerUtils.get_current_structures_prunable(backbone),
            weights_active_abs=PrunerUtils.get_current_weights_active_abs(backbone),
            structs_active_abs=PrunerUtils.get_current_structures_active_abs(backbone),
            Q_val=q_val.metric_value,
            t_infer_val=dt_val,
            Q_test=q_test_val,
            t_infer_test=dt_test_val,
            ram_val_before_bytes=ram_before,
            ram_val_peak_bytes=ram_peak,
            vram_alloc_val_before_bytes=vram_before,
            vram_alloc_val_peak_bytes=vram_peak,
        )


    @staticmethod
    def find_backbone_in_classifier(clf: TabPFNClassifier) -> nn.Module:
        """
        Returns the backbone of the TabPFN
        """
        m = getattr(clf, "model_", None)
        if isinstance(m, nn.Module):
            return m

        for attr in dir(clf):
            m = getattr(clf, attr, None)
            if isinstance(m, nn.Module):
                return m

        raise RuntimeError("Kein PyTorch-Backbone im Klassifikator gefunden.")

    @staticmethod
    def snapshot_state_dict(module: nn.Module) -> dict:
        """
        Creates a deep copy of the current state of the TabPFN
        """
        return copy.deepcopy(module.state_dict())
    
    @staticmethod
    def _linear_modules(backbone: nn.Module, *, prunable_only: bool) -> list[nn.Linear]:
        """
        Collects all linear modules or only the prunable linear modules from the backbone.
        """
        mods: list[nn.Linear] = []
        for name, m in backbone.named_modules():
            if not isinstance(m, nn.Linear):
                continue
            if prunable_only:
                if not (name.startswith("transformer_encoder.layers.") and ".mlp." in name):
                    continue
            if hasattr(m, "weight") and isinstance(m.weight, torch.Tensor):
                mods.append(m)
        return mods

    @staticmethod
    def _count_active_outputs(m: nn.Linear) -> int:
        """
        Counts how many output units of a linear layer are still active
        """
        W = m.weight
        mask = getattr(m, "weight_mask", None)

        if mask is not None:
            M = mask
        else:
            M = (W != 0)

        row_active = (M.view(W.size(0), -1).sum(dim=1) > 0)

        b = getattr(m, "bias", None)
        if isinstance(b, torch.Tensor):
            row_active = row_active | (b != 0)

        return int(row_active.sum().item())

    @staticmethod
    def get_current_weights_abs(backbone: nn.Module) -> int:
        """
        Returns the total number of model parameters in the backbone
        """
        total = 0
        for p in backbone.parameters():
            if p is None:
                continue
            total += p.numel()
        return int(total)
    
    @staticmethod
    def get_current_weights_active_abs(backbone: nn.Module) -> int:
        """
        Returns the number of currently non-zero parameters in the backbone
        """
        total = 0
        with torch.no_grad():
            for p in backbone.parameters():
                if p is None:
                    continue
                total += int((p != 0).sum().item())
        return int(total)
    
    @staticmethod
    def get_current_weights_prunable(backbone: nn.Module) -> int:
        """
        Returns the number of currently non-zero prunable weights in the backbone
        """
        total = 0
        with torch.no_grad():
            for m in PrunerUtils._linear_modules(backbone, prunable_only=True):
                total += int((m.weight != 0).sum().item())
        return int(total)
    
    @staticmethod
    def get_current_structures_abs(backbone: nn.Module) -> int:
        """
        Returns the total number of prunable output structures in the backbone
        """
        total = 0
        for m in PrunerUtils._linear_modules(backbone, prunable_only=True):
            total += int(m.weight.size(0))
        return int(total)
    
    @staticmethod
    def get_current_structures_prunable(backbone: nn.Module) -> int:
        """
        Returns the number of currently active prunable output structures in the backbone
        """
        total = 0
        with torch.no_grad():
            for m in PrunerUtils._linear_modules(backbone, prunable_only=True):
                total += PrunerUtils._count_active_outputs(m)
        return int(total)
    
    @staticmethod
    def get_current_structures_active_abs(backbone: nn.Module) -> int:
        """
        Returns the number of currently active output structures across all linear modules
        """
        total = 0
        with torch.no_grad():
            for m in PrunerUtils._linear_modules(backbone, prunable_only=False):
                total += PrunerUtils._count_active_outputs(m)
        return int(total)

    @staticmethod
    def collect_prunable_params(backbone: nn.Module) -> List[Tuple[nn.Module, str]]:
        """
        Collects all prunable linear weight parameters from the backbone
        """
        params: List[Tuple[nn.Module, str]] = []

        for name, module in backbone.named_modules():
            if not isinstance(module, nn.Linear):
                continue

            if not (name.startswith("transformer_encoder.layers.") and ".mlp." in name):
                continue

            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.dim() > 1:
                params.append((module, "weight"))

        return params