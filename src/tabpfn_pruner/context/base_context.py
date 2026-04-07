from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Set, Tuple, TypeVar, Union

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error, roc_auc_score

from constants import ClassificationMetric, DatasetType, QTAverage, RegressionMetric, SplitName
from dataset import Dataset
from pruner.passthrough_bock import BasePassthroughBlock

T = TypeVar("T")

@dataclass
class PrunableView:
    """
    Base class for a fixed prunable view during one explorer/root iteration.
    """
    pass

@dataclass
class WeightView(PrunableView):
    params_to_prune: List[Tuple[nn.Module, str]]
    numels_per_param: List[int]
    active_indices: torch.Tensor


@dataclass
class StructView(PrunableView):
    active_structs: List[Tuple[nn.Linear, int]]


@dataclass
class TransformerBlockView:
    container: Union[nn.Sequential, nn.ModuleList]
    path: str
    block_indices: List[int]

@dataclass
class QualityResult:
    metric_name: str
    metric_value: float


@dataclass
class ModelSnapshot:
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

    def print(self, *, log_label: str) -> None:
        print(
            f"{log_label} SNAP | "
            f"weights_active_abs={int(self.weights_active_abs)} | "
            f"structs_active_abs={int(self.structs_active_abs)} | "
            f"weights_prunable={int(self.weights_prunable)} | "
            f"structs_prunable={int(self.structs_prunable)}"
        )


@dataclass
class BaseContext(ABC):
    model: Any

    dataset: Dataset
    metric: str
    
    X_context: pd.DataFrame
    y_context: np.ndarray

    X_val: pd.DataFrame
    y_val: np.ndarray

    X_test: pd.DataFrame
    y_test: np.ndarray

    target_used: str
    device: str

    average: str = QTAverage.MACRO

    @property
    @abstractmethod
    def context_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def fit(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict_for_quality(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def find_backbone(self) -> nn.Module:
        raise NotImplementedError

    @abstractmethod
    def snapshot_state_dict(self) -> dict:
        raise NotImplementedError

    @abstractmethod
    def get_current_weights_abs(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_weights_prunable(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_structures_abs(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_structures_prunable(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_weights_active_abs(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_structures_active_abs(self) -> int:
        raise NotImplementedError
    
    @abstractmethod
    def get_active_weights(self, *, seed: Optional[int] = None) -> WeightView:
        raise NotImplementedError

    @abstractmethod
    def get_active_structs(self, *, seed: Optional[int] = None) -> StructView:
        raise NotImplementedError

    @abstractmethod
    def get_transformer_blocks(self) -> TransformerBlockView:
        raise NotImplementedError
    
    @abstractmethod
    def get_passthrough_block(self) -> BasePassthroughBlock:
        raise NotImplementedError
    
    @abstractmethod
    def print_model_overview(self, max_lines: int = 400) -> None:
        raise NotImplementedError

    @abstractmethod
    def print_all_linear_modules(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def print_prunable_overview(self) -> None:
        raise NotImplementedError


    def compute_quality(
        self,
        split: str = SplitName.VAL,
    ) -> QualityResult:
        m = self.metric.lower()

        if self.dataset.dataset_type == DatasetType.CLASSIFICATION:
            if m not in ClassificationMetric.ALL:
                raise ValueError(
                    f"Unbekannte Klassifikationsmetrik: {m}. "
                    f"Erlaubt: {sorted(ClassificationMetric.ALL)}"
                )
        elif self.dataset.dataset_type == DatasetType.REGRESSION:
            if m not in RegressionMetric.ALL:
                raise ValueError(
                    f"Unbekannte Regressionsmetrik: {m}. "
                    f"Erlaubt: {sorted(RegressionMetric.ALL)}"
                )
        else:
            raise ValueError(f"Unbekannter dataset_type: {self.dataset.dataset_type}")

        split_l = str(split).strip().lower()
        if split_l == SplitName.VAL:
            X_eval = self.X_val
            y_true = self.y_val
        elif split_l == SplitName.TEST:
            X_eval = self.X_test
            y_true = self.y_test
        else:
            raise ValueError(f"split muss {SplitName.VAL!r} oder {SplitName.TEST!r} sein.")

        if self.dataset.dataset_type == DatasetType.REGRESSION:
            y_pred = np.asarray(self.predict_for_quality(X_eval)).reshape(-1)

            if m == RegressionMetric.MSE:
                val = float(mean_squared_error(y_true, y_pred))
            elif m == RegressionMetric.RMSE:
                val = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            elif m == RegressionMetric.MAE:
                val = float(mean_absolute_error(y_true, y_pred))
            else:
                raise ValueError(f"Nicht unterstützte Regressionsmetrik: {m}")

            return QualityResult(metric_name=m, metric_value=val)

        y_proba = self.predict_for_quality(X_eval)
        y_pred = np.argmax(y_proba, axis=1)

        classes = getattr(self.model, "classes_", None)

        if classes is not None:
            class_to_idx = {label: idx for idx, label in enumerate(classes)}
            if y_true.dtype.kind in ("U", "S", "O"):
                y_true_idx = np.array([class_to_idx[val] for val in y_true], dtype=int)
            else:
                y_true_idx = np.array([class_to_idx.get(val, val) for val in y_true], dtype=int)
        else:
            y_true_idx = y_true

        if m == ClassificationMetric.ACCURACY:
            val = float(accuracy_score(y_true_idx, y_pred))

        elif m == ClassificationMetric.F1:
            val = float(f1_score(y_true_idx, y_pred, average=self.average, zero_division=0))

        elif m == ClassificationMetric.AUC:
            try:
                c = int(y_proba.shape[1])
                if c == 2:
                    val = float(roc_auc_score(y_true_idx, y_proba[:, 1]))
                else:
                    val = float(
                        roc_auc_score(
                            y_true_idx,
                            y_proba,
                            multi_class="ovr",
                            average=self.average,
                        )
                    )
            except ValueError:
                val = 0.0

        elif m == ClassificationMetric.LOG_LOSS:
            try:
                val = float(log_loss(y_true_idx, y_proba))
            except ValueError:
                val = float("inf")

        else:
            raise ValueError(f"Nicht unterstützte Klassifikationsmetrik: {m}")

        return QualityResult(metric_name=m, metric_value=val)
    
    def is_higher_better(self) -> bool:
        metric = self.metric.lower()

        if metric in {
            ClassificationMetric.ACCURACY,
            ClassificationMetric.F1,
            ClassificationMetric.AUC,
        }:
            return True

        if metric in {
            ClassificationMetric.LOG_LOSS,
            RegressionMetric.MSE,
            RegressionMetric.RMSE,
            RegressionMetric.MAE,
        }:
            return False

        raise ValueError(f"Unknown metric: {metric}")
    
    def is_better(self, new_q: float, old_q: float) -> bool:
        metric = self.metric.lower()

        if metric in {
            ClassificationMetric.ACCURACY,
            ClassificationMetric.F1,
            ClassificationMetric.AUC,
        }:
            return new_q > old_q

        elif metric in {
            ClassificationMetric.LOG_LOSS,
            RegressionMetric.MSE,
            RegressionMetric.RMSE,
            RegressionMetric.MAE,
        }:
            return new_q < old_q

        else:
            raise ValueError(f"Unknown metric: {metric}")
    
    def satisfy_qt(self, q_value: float, qt_abs: float) -> bool:
        m = self.metric.lower()

        if m in {
            ClassificationMetric.ACCURACY,
            ClassificationMetric.F1,
            ClassificationMetric.AUC,
        }:
            return float(q_value) >= float(qt_abs)

        if m in {
            ClassificationMetric.LOG_LOSS,
            RegressionMetric.MSE,
            RegressionMetric.RMSE,
            RegressionMetric.MAE,
        }:
            return float(q_value) <= float(qt_abs)

        raise ValueError(f"Unbekannte Metrik: {m}")

    def evaluate_Q(self, *, split: str = SplitName.VAL) -> Tuple[float, float]:
        t0 = time.perf_counter()
        q = self.compute_quality(split=split)
        dt = time.perf_counter() - t0
        return float(q.metric_value), float(dt)

    @staticmethod
    def _measure_step_ram_bytes(
        fn: Callable[[], T],
        *,
        sample_interval_s: float = 0.005,
    ) -> Tuple[T, int, int]:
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

    def evaluate_and_snapshot(
        self,
        also_test: bool = True,
    ) -> ModelSnapshot:
        use_cuda = (str(self.device).lower() == "cuda") and torch.cuda.is_available()

        def _val_call() -> QualityResult:
            return self.compute_quality(split=SplitName.VAL)

        vram_before: Optional[int] = None
        if use_cuda:
            torch.cuda.synchronize()
            vram_before = int(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        q_val, ram_before, ram_peak = self._measure_step_ram_bytes(_val_call)
        dt_val = time.perf_counter() - t0

        vram_peak: Optional[int] = None
        if use_cuda:
            torch.cuda.synchronize()
            vram_peak = int(torch.cuda.max_memory_allocated())

        q_test_val: Optional[float] = None
        dt_test_val: Optional[float] = None

        if also_test:
            t1 = time.perf_counter()
            q_test = self.compute_quality(split=SplitName.TEST)
            dt_test = time.perf_counter() - t1
            q_test_val = q_test.metric_value
            dt_test_val = dt_test

        return ModelSnapshot(
            weights_abs=self.get_current_weights_abs(),
            weights_prunable=self.get_current_weights_prunable(),
            structs_abs=self.get_current_structures_abs(),
            structs_prunable=self.get_current_structures_prunable(),
            weights_active_abs=self.get_current_weights_active_abs(),
            structs_active_abs=self.get_current_structures_active_abs(),
            Q_val=q_val.metric_value,
            t_infer_val=dt_val,
            Q_test=q_test_val,
            t_infer_test=dt_test_val,
            ram_val_before_bytes=ram_before,
            ram_val_peak_bytes=ram_peak,
            vram_alloc_val_before_bytes=vram_before,
            vram_alloc_val_peak_bytes=vram_peak,
        )