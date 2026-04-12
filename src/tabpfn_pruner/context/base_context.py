from __future__ import annotations

import copy
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple, TypeVar, Union

import numpy as np
import pandas as pd
import psutil
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error, roc_auc_score

from constants import ClassificationMetric, DatasetType, QTAverage, RegressionMetric, SplitName
from context.fold import Fold, OuterFold, OuterFoldRuntime
from dataset import Dataset
from pruner.passthrough_bock import BasePassthroughBlock

T = TypeVar("T")

@dataclass
class ContextState:
    outer_fold_runtimes: List[OuterFoldRuntime]
    pruning_state: Optional[ActivePruningState]


@dataclass
class ActiveMLPState:
    path: str
    mask: torch.Tensor


@dataclass
class ActiveTransformerBlockState:
    path: str
    removed: bool = False
    mlps: List[ActiveMLPState] = field(default_factory=list)

@dataclass
class ActivePruningState:
    blocks: List[ActiveTransformerBlockState] = field(default_factory=list)

    def print(self) -> None:
        print("[DEBUG] ActivePruningState")

        if not self.blocks:
            print("  (empty)")
            return

        for b in self.blocks:
            print(
                f"  block={b.path} | removed={b.removed} | mlps={len(b.mlps)}"
            )

            for mlp in b.mlps:
                mask = mlp.mask
                if mask is None:
                    print(f"    mlp={mlp.path} | mask=None")
                    continue

                total = mask.numel()
                active = int((mask != 0).sum().item())
                pruned = total - active

                print(
                    f"    mlp={mlp.path} | shape={tuple(mask.shape)} | "
                    f"active={active} | pruned={pruned}"
                )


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
    duration_time: float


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
    bytes_raw: Optional[int] = None 
    bytes_sparsity: Optional[int] = None 
    bytes_raw_zip: Optional[int] = None 
    bytes_sparsity_zip: Optional[int] = None 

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
    dataset: Dataset
    metric: str
    target_used: str
    device: str
    outer_fold_runtimes: List[OuterFoldRuntime]

    average: str = QTAverage.MACRO
    active_outer_fold_idx: int = 0
    base_state: Optional[ContextState] = field(default=None, init=False, repr=False)
    working_state: Optional[ContextState] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        initial_pruning_state = self.capture_current_pruning_state(model=self.outer_fold_runtimes[self.active_outer_fold_idx].outer_model)

        self.base_state = ContextState(
            outer_fold_runtimes=copy.deepcopy(self.outer_fold_runtimes),
            pruning_state=copy.deepcopy(initial_pruning_state),
        )
        self.working_state = ContextState(
            outer_fold_runtimes=copy.deepcopy(self.outer_fold_runtimes),
            pruning_state=copy.deepcopy(initial_pruning_state),
        )

    @property
    def active_working_outer_fold_runtime(self) -> OuterFoldRuntime:
        if self.working_state is None:
            raise RuntimeError("working_state is not initialized.")
        return self.working_state.outer_fold_runtimes[self.active_outer_fold_idx]

    @property
    def active_base_outer_fold_runtime(self) -> OuterFoldRuntime:
        if self.base_state is None:
            raise RuntimeError("base_state is not initialized.")
        return self.base_state.outer_fold_runtimes[self.active_outer_fold_idx]

    @property
    def current_pruning_state(self) -> Optional[ActivePruningState]:
        if self.working_state is None:
            return None
        return self.working_state.pruning_state

    @current_pruning_state.setter
    def current_pruning_state(self, value: Optional[ActivePruningState]) -> None:
        if self.working_state is None:
            raise RuntimeError("working_state is not initialized.")
        self.working_state.pruning_state = value

    @property
    @abstractmethod
    def context_name(self) -> str:
        raise NotImplementedError
    
    @property
    def model(self) -> Any:
        return self.active_working_outer_fold_runtime.outer_model

    @abstractmethod
    def predict_for_quality(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def find_backbone(self, model: Optional[Any] = None) -> nn.Module:
        raise NotImplementedError
    
    @abstractmethod
    def capture_current_pruning_state(self, model: Optional[Any] = None) -> ActivePruningState:
        raise NotImplementedError

    @abstractmethod
    def run_fast_pruning(
        self,
        pruning_state: Optional[ActivePruningState] = None,
        model: Optional[Any] = None,
    ) -> None:
        raise NotImplementedError
    
    @abstractmethod
    def has_initialized_backbone(self, model: Optional[Any] = None) -> bool:
        raise NotImplementedError

    @abstractmethod
    def snapshot_state_dict(self, model: Optional[Any] = None) -> dict:
        raise NotImplementedError

    @abstractmethod
    def get_current_weights_abs(self, model: Optional[Any] = None) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_weights_prunable(self, model: Optional[Any] = None) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_structures_abs(self, model: Optional[Any] = None) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_structures_prunable(self, model: Optional[Any] = None) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_weights_active_abs(self, model: Optional[Any] = None) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_structures_active_abs(self, model: Optional[Any] = None) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_active_weights(self, *, seed: Optional[int] = None, model: Optional[Any] = None) -> WeightView:
        raise NotImplementedError

    @abstractmethod
    def get_active_structs(self, *, seed: Optional[int] = None, model: Optional[Any] = None) -> StructView:
        raise NotImplementedError

    @abstractmethod
    def get_transformer_blocks(self, model: Optional[Any] = None) -> TransformerBlockView:
        raise NotImplementedError

    @abstractmethod
    def get_passthrough_block(self, template: Optional[nn.Module] = None) -> BasePassthroughBlock:
        raise NotImplementedError

    @abstractmethod
    def print_model_overview(self, max_lines: int = 400, model: Optional[Any] = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def print_all_linear_modules(self, model: Optional[Any] = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def print_prunable_overview(self, model: Optional[Any] = None) -> None:
        raise NotImplementedError
    
    def reset_working_to_base(self) -> None:
        if self.base_state is None:
            raise RuntimeError("base_state is not initialized.")

        self.working_state = ContextState(
            outer_fold_runtimes=copy.deepcopy(self.base_state.outer_fold_runtimes),
            pruning_state=copy.deepcopy(self.base_state.pruning_state),
        )

    def restore_working_state(self, state: ContextState) -> None:
        if state is None:
            raise ValueError("state must not be None")

        self.working_state = ContextState(
            outer_fold_runtimes=copy.deepcopy(state.outer_fold_runtimes),
            pruning_state=copy.deepcopy(state.pruning_state),
        )

    def capture_working_state(self) -> ContextState:
        if self.working_state is None:
            raise RuntimeError("working_state is not initialized.")

        return ContextState(
            outer_fold_runtimes=copy.deepcopy(self.working_state.outer_fold_runtimes),
            pruning_state=copy.deepcopy(self.working_state.pruning_state),
        )

    def commit(self) -> None:
        if self.working_state is None:
            raise RuntimeError("working_state is not initialized.")

        self.base_state = ContextState(
            outer_fold_runtimes=copy.deepcopy(self.working_state.outer_fold_runtimes),
            pruning_state=copy.deepcopy(self.working_state.pruning_state),
        )

    def _measure_snapshot_for_current_working_state(
        self,
        *,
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

        q_val, ram_before, ram_peak = self._measure_step_ram_bytes(_val_call)

        vram_peak: Optional[int] = None
        if use_cuda:
            torch.cuda.synchronize()
            vram_peak = int(torch.cuda.max_memory_allocated())

        q_test_val: Optional[float] = None
        dt_test_val: Optional[float] = None

        if also_test:
            q_test = self.compute_quality(split=SplitName.TEST)
            q_test_val = q_test.metric_value
            dt_test_val = q_test.duration_time

        return ModelSnapshot(
            weights_abs=self.get_current_weights_abs(),
            weights_prunable=self.get_current_weights_prunable(),
            structs_abs=self.get_current_structures_abs(),
            structs_prunable=self.get_current_structures_prunable(),
            weights_active_abs=self.get_current_weights_active_abs(),
            structs_active_abs=self.get_current_structures_active_abs(),
            Q_val=q_val.metric_value,
            t_infer_val=q_val.duration_time,
            Q_test=q_test_val,
            t_infer_test=dt_test_val,
            ram_val_before_bytes=ram_before,
            ram_val_peak_bytes=ram_peak,
            vram_alloc_val_before_bytes=vram_before,
            vram_alloc_val_peak_bytes=vram_peak,
        )

    def prune(
        self,
        apply_pruning: Callable[[Any], None],
        *,
        also_test: bool = True,
    ) -> ModelSnapshot:
        if self.working_state is None:
            raise RuntimeError("working_state is not initialized.")

        previous_working = self.capture_working_state()

        try:
            for runtime in self.active_working_outer_fold_runtime.inner_runtimes:
                apply_pruning(runtime.model)

            apply_pruning(self.active_working_outer_fold_runtime.outer_model)

            self.current_pruning_state = self.capture_current_pruning_state(model=self.model)

            snapshot = self._measure_snapshot_for_current_working_state(
                also_test=also_test,
            )
            return snapshot

        except Exception:
            self.restore_working_state(previous_working)
            raise

    def compute_quality(
        self,
        split: str = SplitName.VAL,
    ) -> QualityResult:
        split_l = str(split).strip().lower()

        if split_l == SplitName.VAL:
            quality_results: List[QualityResult] = []
            total_inner = len(self.active_working_outer_fold_runtime.inner_runtimes)

            for idx, active_inner_fold_runtime in enumerate(
                self.active_working_outer_fold_runtime.inner_runtimes,
                start=1,
            ):
                result = self.compute_quality_on_fold_runtime(
                    active_inner_fold_runtime.inner_fold.valid_fold,
                    active_inner_fold_runtime.model,
                )
                quality_results.append(result)

                print(
                    f"[EVAL][VAL] outer={self.active_outer_fold_idx} | "
                    f"inner={idx}/{total_inner} | "
                    f"{result.metric_name.upper()}={result.metric_value:.6f} | "
                    f"t={result.duration_time:.4f}s"
                )

            if not quality_results:
                raise ValueError("No inner folds available.")

            mean_quality = float(np.mean([r.metric_value for r in quality_results]))
            mean_duration = float(np.mean([r.duration_time for r in quality_results]))

            if total_inner > 1:
                print(
                    f"[EVAL][VAL] outer={self.active_outer_fold_idx} | "
                    f"Mean {quality_results[0].metric_name.upper()}={mean_quality:.6f} | "
                    f"Mean t={mean_duration:.4f}s | "
                    f"weights prunable: {self.get_current_weights_prunable()}"
                )

            return QualityResult(
                metric_name=quality_results[0].metric_name,
                metric_value=mean_quality,
                duration_time=mean_duration,
            )

        if split_l == SplitName.TEST:
            return self.compute_quality_on_fold_runtime(
                self.active_working_outer_fold_runtime.outer_fold.test_fold,
                self.active_working_outer_fold_runtime.outer_model,
            )

        raise ValueError(f"split muss {SplitName.VAL!r} oder {SplitName.TEST!r} sein.")

    def predict_all_inner_val_outputs(self) -> List[np.ndarray]:
        outputs: List[np.ndarray] = []
        total_inner = len(self.active_working_outer_fold_runtime.inner_runtimes)

        for idx, inner_fold_runtime in enumerate(
            self.active_working_outer_fold_runtime.inner_runtimes,
            start=1,
        ):
            print(f"[PRED][VAL] outer={self.active_outer_fold_idx} | inner={idx}/{total_inner}")
            y_out = self.predict_for_quality(
                inner_fold_runtime.model,
                inner_fold_runtime.inner_fold.valid_fold.X,
            )
            outputs.append(np.asarray(y_out, dtype=float))

        return outputs

    def compute_quality_on_fold_runtime(
        self,
        fold: Fold,
        model: Any,
    ) -> QualityResult:
        m = self.metric.lower()
        X_eval = fold.X
        y_true = fold.y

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

        if self.dataset.dataset_type == DatasetType.REGRESSION:
            t0 = time.perf_counter()
            y_pred = np.asarray(self.predict_for_quality(model, X_eval)).reshape(-1)
            dt = time.perf_counter() - t0

            if m == RegressionMetric.MSE:
                val = float(mean_squared_error(y_true, y_pred))
            elif m == RegressionMetric.RMSE:
                val = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            elif m == RegressionMetric.MAE:
                val = float(mean_absolute_error(y_true, y_pred))
            else:
                raise ValueError(f"Nicht unterstützte Regressionsmetrik: {m}")

            return QualityResult(metric_name=m, metric_value=val, duration_time=dt)

        t0 = time.perf_counter()
        y_proba = self.predict_for_quality(model, X_eval)
        dt = time.perf_counter() - t0
        y_pred = np.argmax(y_proba, axis=1)

        classes = getattr(model, "classes_", None)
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

        return QualityResult(metric_name=m, metric_value=val, duration_time=dt)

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
        if self.is_higher_better():
            return new_q > old_q
        return new_q < old_q

    def satisfy_qt(self, q_value: float, qt_abs: float) -> bool:
        if self.is_higher_better():
            return float(q_value) >= float(qt_abs)
        return float(q_value) <= float(qt_abs)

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