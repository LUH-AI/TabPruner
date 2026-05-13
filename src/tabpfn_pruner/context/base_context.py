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
    pruning_state: List[Optional[ActivePruningState]]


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
        """Print a debug summary of all transformer blocks and their MLP mask statistics."""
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
    params_to_prune: List[str]
    numels_per_param: List[int]
    active_indices: torch.Tensor


@dataclass
class StructView(PrunableView):
    active_structs: List[Tuple[str, int]]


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
        """Print a one-line summary of weight and structure counts for this snapshot."""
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
    working_state: Optional[ActivePruningState] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize the base state by deep-copying fold runtimes and capturing initial pruning states."""
        outer_fold_runtimes_copy = copy.deepcopy(self.outer_fold_runtimes)

        pruning_states: List[Optional[ActivePruningState]] = []

        for outer_runtime in outer_fold_runtimes_copy:
            initial_pruning_state = self.capture_current_pruning_state(
                model=outer_runtime.outer_model
            )
            pruning_states.append(copy.deepcopy(initial_pruning_state))

        self.base_state = ContextState(
            outer_fold_runtimes=outer_fold_runtimes_copy,
            pruning_state=pruning_states,
        )

        self.working_state = copy.deepcopy(self.active_outer_pruning_state)

    @property
    def active_outer_fold_runtime(self) -> OuterFoldRuntime:
        """Return the OuterFoldRuntime corresponding to the currently active outer fold index."""
        if self.base_state is None:
            raise RuntimeError("base_state is not initialized.")
        return self.base_state.outer_fold_runtimes[self.active_outer_fold_idx]

    @property
    def active_outer_pruning_state(self) -> ActivePruningState:
        """Return the committed pruning state for the currently active outer fold."""
        if self.base_state is None:
            raise RuntimeError("base_state is not initialized.")

        state = self.base_state.pruning_state[self.active_outer_fold_idx]
        if state is None:
            raise RuntimeError("active outer pruning state is not initialized.")

        return state

    @property
    def current_pruning_state(self) -> Optional[ActivePruningState]:
        """Return the in-progress working pruning state."""
        return self.working_state

    @current_pruning_state.setter
    def current_pruning_state(self, value: Optional[ActivePruningState]) -> None:
        """Set the in-progress working pruning state to the given value."""
        self.working_state = value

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

    @abstractmethod
    def find_backbone(self, model: Optional[Any] = None) -> nn.Module:
        """Locate and return the backbone nn.Module within the given model."""
        raise NotImplementedError

    @abstractmethod
    def capture_current_pruning_state(self, model: Optional[Any] = None) -> ActivePruningState:
        """Inspect the given model and return an ActivePruningState reflecting its current pruning configuration."""
        raise NotImplementedError

    @abstractmethod
    def run_fast_pruning(
        self,
        pruning_state: Optional[ActivePruningState] = None,
        model: Optional[Any] = None,
    ) -> None:
        """Apply the given pruning state to the model in-place without materializing a backup."""
        raise NotImplementedError

    @abstractmethod
    def backup_materialization(
        self,
        pruning_state: Optional[ActivePruningState],
        model: Optional[Any] = None,
    ) -> Any:
        """Save and return the model's current materialization state so it can be restored later."""
        raise NotImplementedError

    @abstractmethod
    def restore_materialization(
        self,
        backup: Any,
        model: Optional[Any] = None,
    ) -> None:
        """Restore the model's materialization to a previously captured backup state."""
        raise NotImplementedError

    @abstractmethod
    def has_initialized_backbone(self, model: Optional[Any] = None) -> bool:
        """Return True if the model's backbone has already been initialized for pruning."""
        raise NotImplementedError

    @abstractmethod
    def snapshot_state_dict(self, model: Optional[Any] = None) -> dict:
        """Return a serializable state dict capturing all pruning-relevant parameters of the model."""
        raise NotImplementedError

    @abstractmethod
    def get_current_weights_abs(self, model: Optional[Any] = None) -> int:
        """Return the total absolute number of weight parameters in the model."""
        raise NotImplementedError

    @abstractmethod
    def get_current_weights_prunable(self, model: Optional[Any] = None) -> int:
        """Return the total number of weight parameters that are eligible for pruning."""
        raise NotImplementedError

    @abstractmethod
    def get_current_structures_abs(self, model: Optional[Any] = None) -> int:
        """Return the total absolute number of structural units (e.g. neurons, heads) in the model."""
        raise NotImplementedError

    @abstractmethod
    def get_current_structures_prunable(self, model: Optional[Any] = None) -> int:
        """Return the total number of structural units that are eligible for pruning."""
        raise NotImplementedError

    @abstractmethod
    def get_current_weights_active_abs(self, model: Optional[Any] = None) -> int:
        """Return the number of weight parameters that are currently active (not pruned)."""
        raise NotImplementedError

    @abstractmethod
    def get_current_structures_active_abs(self, model: Optional[Any] = None) -> int:
        """Return the number of structural units that are currently active (not pruned)."""
        raise NotImplementedError

    @abstractmethod
    def get_active_weights(self, *, seed: Optional[int] = None, model: Optional[Any] = None) -> WeightView:
        """Return a WeightView describing the currently active (non-pruned) weight parameters."""
        raise NotImplementedError

    @abstractmethod
    def get_active_structs(self, *, seed: Optional[int] = None, model: Optional[Any] = None) -> StructView:
        """Return a StructView describing the currently active (non-pruned) structural units."""
        raise NotImplementedError

    @abstractmethod
    def get_transformer_blocks(self, model: Optional[Any] = None) -> TransformerBlockView:
        """Return a TransformerBlockView enumerating the transformer blocks available for pruning."""
        raise NotImplementedError

    @abstractmethod
    def get_passthrough_block(self, template: Optional[nn.Module] = None) -> BasePassthroughBlock:
        """Construct and return a passthrough block that replaces a pruned transformer block with an identity operation."""
        raise NotImplementedError

    @abstractmethod
    def print_model_overview(self, max_lines: int = 400, model: Optional[Any] = None) -> None:
        """Print a structured overview of the model architecture up to max_lines lines."""
        raise NotImplementedError

    @abstractmethod
    def print_all_linear_modules(self, model: Optional[Any] = None) -> None:
        """Print the names and shapes of all linear modules found in the model."""
        raise NotImplementedError

    @abstractmethod
    def print_prunable_overview(self, model: Optional[Any] = None) -> None:
        """Print a summary of all prunable parameters and structures in the model."""
        raise NotImplementedError

    def _iter_eval_models(self) -> List[Any]:
        """Return a list of all inner models plus the outer model for the active outer fold."""
        active_outer = self.active_outer_fold_runtime
        models: List[Any] = [inner_runtime.model for inner_runtime in active_outer.inner_runtimes]
        models.append(active_outer.outer_model)
        return models

    def _get_pruning_state_for_eval(
        self,
        *,
        use_working_state: bool,
    ) -> Optional[ActivePruningState]:
        """Return either the current working state or the committed base state depending on use_working_state."""
        if use_working_state:
            if self.working_state is None:
                raise RuntimeError("working_state is not initialized.")
            return self.working_state

        if self.base_state is None:
            raise RuntimeError("base_state is not initialized.")
        return self.active_outer_pruning_state

    def _materialize_pruning_state_temporarily(
        self,
        *,
        pruning_state: Optional[ActivePruningState],
        models: List[Any],
    ) -> List[Tuple[Any, Any]]:
        """Backup each model's current state and then apply the pruning state to all models, returning the backups."""
        backups: List[Tuple[Any, Any]] = []

        for model in models:
            backup = self.backup_materialization(
                pruning_state=pruning_state,
                model=model,
            )
            backups.append((model, backup))

        for model in models:
            self.run_fast_pruning(
                pruning_state=pruning_state,
                model=model,
            )

        return backups

    def _restore_materialized_models(
        self,
        backups: List[Tuple[Any, Any]],
    ) -> None:
        """Restore each model in backups to its previously saved materialization state."""
        for model, backup in backups:
            self.restore_materialization(
                backup=backup,
                model=model,
            )

    def reset_working_to_base(self) -> None:
        """Reset the working pruning state to a deep copy of the committed base state for the active outer fold."""
        if self.base_state is None:
            raise RuntimeError("base_state is not initialized.")

        self.working_state = copy.deepcopy(self.active_outer_pruning_state)


    def restore_working_state(self, state: ActivePruningState) -> None:
        """Replace the current working pruning state with a deep copy of the provided state."""
        if state is None:
            raise ValueError("state must not be None")

        self.working_state = copy.deepcopy(state)


    def capture_working_state(self) -> ActivePruningState:
        """Return a deep copy of the current working pruning state."""
        if self.working_state is None:
            raise RuntimeError("working_state is not initialized.")

        out = copy.deepcopy(self.working_state)

        return out

    def commit(self) -> None:
        """Persist the current working pruning state as the committed base state and apply it to all fold models."""
        if self.base_state is None:
            raise RuntimeError("base_state is not initialized.")
        if self.working_state is None:
            raise RuntimeError("working_state is not initialized.")

        self.base_state.pruning_state[self.active_outer_fold_idx] = copy.deepcopy(self.working_state)

        active_outer = self.base_state.outer_fold_runtimes[self.active_outer_fold_idx]
        active_pruning_state = self.active_outer_pruning_state

        for inner_runtime in active_outer.inner_runtimes:
            self.run_fast_pruning(
                pruning_state=active_pruning_state,
                model=inner_runtime.model,
            )

        self.run_fast_pruning(
            pruning_state=active_pruning_state,
            model=active_outer.outer_model,
        )

    def _measure_snapshot_for_current_working_state(
        self,
        *,
        also_test: bool = True,
    ) -> ModelSnapshot:
        """Evaluate quality and resource usage for the current working state and return a populated ModelSnapshot."""
        use_cuda = (str(self.device).lower() == "cuda") and torch.cuda.is_available()

        def _val_call() -> QualityResult:
            return self.compute_quality(
                split=SplitName.VAL,
                use_working_state=True,
            )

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
            q_test = self.compute_quality(
                split=SplitName.TEST,
                use_working_state=True,
            )
            q_test_val = q_test.metric_value
            dt_test_val = q_test.duration_time

        return ModelSnapshot(
            weights_abs=self.get_current_weights_abs(model=self.model),
            structs_abs=self.get_current_structures_abs(model=self.model),
            weights_prunable=self.get_current_weights_prunable(),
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
        apply_pruning: Callable[[ActivePruningState], None],
        *,
        also_test: bool = True,
    ) -> ModelSnapshot:
        """Apply a pruning callback to the working state and return a snapshot, rolling back on failure."""
        if self.working_state is None:
            raise RuntimeError("working_state is not initialized.")

        previous_working = self.capture_working_state()

        try:
            apply_pruning(self.working_state)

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
        *,
        use_working_state: bool = True,
    ) -> QualityResult:
        """Evaluate the model quality on the specified split and return a QualityResult with metric and timing."""
        split_l = str(split).strip().lower()
        pruning_state = self._get_pruning_state_for_eval(use_working_state=use_working_state)
        active_outer = self.active_outer_fold_runtime
        models = self._iter_eval_models()
        backups = self._materialize_pruning_state_temporarily(
            pruning_state=pruning_state,
            models=models,
        )

        try:
            if split_l == SplitName.VAL:
                quality_results: List[QualityResult] = []
                total_inner = len(active_outer.inner_runtimes)

                for idx, inner_runtime in enumerate(
                    active_outer.inner_runtimes,
                    start=1,
                ):
                    result = self.compute_quality_on_fold_runtime(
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
                        f"Mean t={mean_duration:.4f}s | "
                        f"weights prunable: {self.get_current_weights_prunable(model=active_outer.outer_model)}"
                    )

                return QualityResult(
                    metric_name=quality_results[0].metric_name,
                    metric_value=mean_quality,
                    duration_time=mean_duration,
                )

            if split_l == SplitName.TEST:
                return self.compute_quality_on_fold_runtime(
                    active_outer.outer_fold.test_fold,
                    active_outer.outer_model,
                )

            raise ValueError(f"split must be {SplitName.VAL!r} or {SplitName.TEST!r}.")

        finally:
            self._restore_materialized_models(backups)

    def predict_all_inner_val_outputs(
        self,
        *,
        use_working_state: bool = True,
    ) -> List[np.ndarray]:
        """Return raw prediction arrays from each inner fold's validation set using the current pruning state."""
        pruning_state = self._get_pruning_state_for_eval(use_working_state=use_working_state)
        active_outer = self.active_outer_fold_runtime
        models = [inner_runtime.model for inner_runtime in active_outer.inner_runtimes]
        backups = self._materialize_pruning_state_temporarily(
            pruning_state=pruning_state,
            models=models,
        )

        try:
            outputs: List[np.ndarray] = []
            total_inner = len(active_outer.inner_runtimes)

            for idx, inner_runtime in enumerate(
                active_outer.inner_runtimes,
                start=1,
            ):
                print(f"[PRED][VAL] outer={self.active_outer_fold_idx} | inner={idx}/{total_inner}")
                y_out = self.predict_for_quality(
                    inner_runtime.model,
                    inner_runtime.inner_fold.valid_fold.X,
                )
                outputs.append(np.asarray(y_out, dtype=float))

            return outputs

        finally:
            self._restore_materialized_models(backups)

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

    @staticmethod
    def _measure_step_ram_bytes(
        fn: Callable[[], T],
        *,
        sample_interval_s: float = 0.005,
    ) -> Tuple[T, int, int]:
        """Execute fn while sampling RSS memory in a background thread and return (result, rss_before, rss_peak)."""
        proc = psutil.Process(os.getpid())
        rss_before = int(proc.memory_info().rss)
        peak = rss_before
        done = False

        def sampler() -> None:
            """Continuously sample the process RSS and update the peak value until signalled to stop."""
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