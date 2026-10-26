from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import numpy as np
import pandas as pd
from constants import ClassificationMetric, DatasetType, QTAverage, RegressionMetric, SplitName
from context.fold import Fold, OuterFoldRuntime
from dataset import Dataset
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error, roc_auc_score


@dataclass
class QualityResult:
    metric_name: str
    metric_value: float
    duration_time: float

@dataclass
class ModelSnapshot:
    weights_abs: Optional[int]
    weights_prunable: Optional[int]
    structs_abs: Optional[int]
    structs_prunable: Optional[int]
    weights_active_abs: Optional[int]
    structs_active_abs: Optional[int]
    Q_val: Optional[float]
    t_infer_val: Optional[float]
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
        """Print a one-line summary of weight and structure counts for this snapshot."""
        print(
            f"{log_label} SNAP | "
            f"weights_active_abs={self.weights_active_abs} | "
            f"structs_active_abs={self.structs_active_abs} | "
            f"weights_prunable={self.weights_prunable} | "
            f"structs_prunable={self.structs_prunable}"
        )


@dataclass
class ModelContext(ABC):
    """Model evaluation and fold access without pruning requirements."""

    dataset: Dataset
    metric: str
    target_used: str
    device: str
    outer_fold_runtimes: List[OuterFoldRuntime]
    average: str = QTAverage.MACRO
    active_outer_fold_idx: int = 0

    @property
    def active_outer_fold_runtime(self) -> OuterFoldRuntime:
        return self.outer_fold_runtimes[self.active_outer_fold_idx]

    @property
    @abstractmethod
    def context_name(self) -> str:
        """Return a human-readable identifier string for this context subclass."""
        raise NotImplementedError

    @property
    def model(self) -> Any:
        """Return the outer model for the currently active outer fold."""
        return self.active_outer_fold_runtime.outer_model

    @abstractmethod
    def predict_for_quality(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        """Run inference on X with the given model and return the raw prediction array used for quality evaluation."""
        raise NotImplementedError

    def compute_quality(
        self,
        split: str = SplitName.VAL,
        *,
        evaluate_fold: Optional[Callable[[Fold, Any], QualityResult]] = None,
    ) -> QualityResult:
        """Evaluate folds, allowing pruning contexts to wrap each individual prediction."""
        if evaluate_fold is None:
            evaluate_fold = self.compute_quality_on_fold_runtime
        split_l = str(split).strip().lower()
        active_outer = self.active_outer_fold_runtime
        if split_l == SplitName.VAL:
            quality_results: List[QualityResult] = []
            total_inner = len(active_outer.inner_runtimes)

            for idx, inner_runtime in enumerate(
                active_outer.inner_runtimes,
                start=1,
            ):
                result = evaluate_fold(
                    inner_runtime.inner_fold.valid_fold,
                    inner_runtime.model,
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
                    f"Mean t={mean_duration:.4f}s"
                )

            return QualityResult(
                metric_name=quality_results[0].metric_name,
                metric_value=mean_quality,
                duration_time=mean_duration,
            )

        if split_l == SplitName.TEST:
            return evaluate_fold(
                active_outer.outer_fold.test_fold,
                active_outer.outer_model,
            )

        raise ValueError(f"split must be {SplitName.VAL!r} or {SplitName.TEST!r}.")

    def compute_quality_on_fold_runtime(
        self,
        fold: Fold,
        model: Any,
    ) -> QualityResult:
        """Compute the configured quality metric for a single fold using the given model and return a QualityResult."""
        m = self.metric.lower()
        X_eval = fold.X
        y_true = fold.y

        if self.dataset.dataset_type == DatasetType.CLASSIFICATION:
            if m not in ClassificationMetric.ALL:
                raise ValueError(
                    f"Unknown classification metric: {m}. "
                    f"Allowed: {sorted(ClassificationMetric.ALL)}"
                )
        elif self.dataset.dataset_type == DatasetType.REGRESSION:
            if m not in RegressionMetric.ALL:
                raise ValueError(
                    f"Unknown regression metric: {m}. "
                    f"Allowed: {sorted(RegressionMetric.ALL)}"
                )
        else:
            raise ValueError(f"Unknown dataset_type: {self.dataset.dataset_type}")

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
                raise ValueError(f"Unsupported regression metric: {m}")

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
            raise ValueError(f"Unsupported classification metric: {m}")

        return QualityResult(metric_name=m, metric_value=val, duration_time=dt)

    def is_higher_better(self) -> bool:
        """Return True if a higher metric value is better, False if lower is better."""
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
        """Return True if new_q represents an improvement over old_q according to the configured metric direction."""
        if self.is_higher_better():
            return new_q > old_q
        return new_q < old_q

    def satisfy_qt(self, q_value: float, qt_abs: float) -> bool:
        """Return True if q_value meets or surpasses the quality threshold qt_abs in the correct direction."""
        if self.is_higher_better():
            return float(q_value) >= float(qt_abs)
        return float(q_value) <= float(qt_abs)


    def measure_baseline_snapshot(self) -> ModelSnapshot:
        """Evaluate the test split once; pruning statistics are unavailable."""
        outer = self.active_outer_fold_runtime
        quality = self.compute_quality_on_fold_runtime(outer.outer_fold.test_fold, outer.outer_model)
        return ModelSnapshot(
            weights_abs=None,
            weights_prunable=None,
            structs_abs=None,
            structs_prunable=None,
            weights_active_abs=None,
            structs_active_abs=None,
            Q_val=None,
            t_infer_val=None,
            Q_test=quality.metric_value,
            t_infer_test=quality.duration_time,
        )
