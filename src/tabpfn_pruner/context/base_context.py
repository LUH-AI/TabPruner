from __future__ import annotations

import copy
import os
import threading
import time
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple, TypeVar, Union

import numpy as np
import psutil
import torch
import torch.nn as nn
from constants import SplitName
from context.fold import Fold, OuterFoldRuntime
from context.model_context import ModelContext, ModelSnapshot, QualityResult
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
class BaseContext(ModelContext):
    """Extend common model evaluation with pruning state and operations."""

    base_state: Optional[ContextState] = field(default=None, init=False, repr=False)
    working_state: Optional[ActivePruningState] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize the base state by deep-copying fold runtimes and capturing initial pruning states."""
        outer_fold_runtimes_copy = copy.deepcopy(self.outer_fold_runtimes)
        # Keep the isolated working runtimes, but do not also retain the originals.
        # Historical models are owned by the pipeline's independent snapshots.
        self.outer_fold_runtimes = outer_fold_runtimes_copy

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

        try:
            for model in models:
                self.run_fast_pruning(
                    pruning_state=pruning_state,
                    model=model,
                )
        except Exception:
            self._restore_materialized_models(backups)
            raise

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
        """Evaluate quality with the requested pruning state temporarily applied."""
        pruning_state = self._get_pruning_state_for_eval(use_working_state=use_working_state)

        def evaluate_fold(fold: Fold, model: Any) -> QualityResult:
            backups = self._materialize_pruning_state_temporarily(
                pruning_state=pruning_state,
                models=[model],
            )
            try:
                return self.compute_quality_on_fold_runtime(fold, model)
            finally:
                self._restore_materialized_models(backups)

        return super().compute_quality(split, evaluate_fold=evaluate_fold)

    def measure_baseline_snapshot(self) -> ModelSnapshot:
        """Add available pruning statistics to the common baseline evaluation."""
        snapshot = super().measure_baseline_snapshot()
        snapshot.weights_abs = self.get_current_weights_abs()
        snapshot.weights_prunable = self.get_current_weights_prunable()
        snapshot.structs_abs = self.get_current_structures_abs()
        snapshot.structs_prunable = self.get_current_structures_prunable()
        snapshot.weights_active_abs = self.get_current_weights_active_abs()
        snapshot.structs_active_abs = self.get_current_structures_active_abs()
        return snapshot

    def predict_all_inner_val_outputs(
        self,
        *,
        use_working_state: bool = True,
    ) -> List[np.ndarray]:
        """Return raw prediction arrays from each inner fold's validation set using the current pruning state."""
        pruning_state = self._get_pruning_state_for_eval(use_working_state=use_working_state)
        active_outer = self.active_outer_fold_runtime
        outputs: List[np.ndarray] = []
        total_inner = len(active_outer.inner_runtimes)

        for idx, inner_runtime in enumerate(active_outer.inner_runtimes, start=1):
            backups = self._materialize_pruning_state_temporarily(
                pruning_state=pruning_state,
                models=[inner_runtime.model],
            )
            try:
                print(f"[PRED][VAL] outer={self.active_outer_fold_idx} | inner={idx}/{total_inner}")
                y_out = self.predict_for_quality(
                    inner_runtime.model,
                    inner_runtime.inner_fold.valid_fold.X,
                )
                outputs.append(np.asarray(y_out, dtype=float))
            finally:
                self._restore_materialized_models(backups)

        return outputs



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
