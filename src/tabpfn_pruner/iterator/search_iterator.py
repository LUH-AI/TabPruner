from __future__ import annotations

import copy
from typing import List, Optional

import numpy as np

from constants import DatasetType
from context.base_context import ActivePruningState, BaseContext
from iterator.base_iterator import BaseIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner.pruner_state import PrunerIntervalState, PrunerState
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_step import PrunerStep


class SearchIterator(BaseIterator):
    def __init__(
        self,
        *,
        qt_abs: float,
        baseline_output: List[np.ndarray],
        pruner_state_manager: PrunerStateManager,
        pruner_factory_registry: PrunerFactoryRegistry,
        candidates: List[str],
        max_iterations: Optional[int] = None,
    ) -> None:
        """Initialise the search iterator with baseline predictions, candidate pruner shortnames, and an optional step limit."""
        super().__init__(
            qt_abs=qt_abs,
            pruner_state_manager=pruner_state_manager,
            pruner_factory_registry=pruner_factory_registry,
        )

        self.baseline_output: List[np.ndarray] = baseline_output
        self.candidates: List[str] = candidates
        self.max_iterations: Optional[int] = max_iterations

    def next(self, ctx: BaseContext) -> Optional[BasePruner]:
        """Dispatch to the classification or regression search strategy based on the dataset type."""
        if self.done:
            return None

        if self.max_iterations is not None and self.step_index >= self.max_iterations:
            self.done = True
            return None

        dataset_type = ctx.dataset.dataset_type

        if dataset_type == DatasetType.CLASSIFICATION:
            return self.next_classification(ctx)

        if dataset_type == DatasetType.REGRESSION:
            return self.next_regression(ctx)

        raise ValueError(f"Unknown dataset type: {dataset_type}")

    def next_classification(self, ctx: BaseContext) -> Optional[BasePruner]:
        """Select the candidate pruner with the lowest KL divergence from the baseline and commit it to the context."""
        ctx.reset_working_to_base()
        base_weights_active_abs = int(ctx.get_current_weights_active_abs(model=ctx.model))

        best_pruner: Optional[BasePruner] = None
        best_working_state: Optional[ActivePruningState] = None
        best_kl: Optional[float] = None
        best_nz: Optional[int] = None
        best_q: Optional[float] = None

        def set_best(pruner: BasePruner, kl: float, nz: int, q: float) -> None:
            """Update the best-candidate tracking variables with the given pruner and its metrics."""
            nonlocal best_pruner, best_working_state, best_kl, best_nz, best_q
            best_pruner = pruner
            best_working_state = ctx.capture_working_state()
            best_kl = kl
            best_nz = nz
            best_q = q

        for short in self.candidates:
            ctx.reset_working_to_base()

            pruner: BasePruner = self._factory.create(short)
            state: PrunerState = self.pruner_state_manager.get_state(pruner.shortname)

            if isinstance(state, PrunerIntervalState) and state.done:
                self.done = True
                return None

            pruner.pruner_state = state
            pruner.run()

            if pruner.last_snapshot is None:
                continue

            snap = pruner.last_snapshot
            cand_nz = int(snap.weights_active_abs)
            cand_q = float(snap.Q_val)

            if not ctx.satisfy_qt(cand_q, self.qt_abs):
                continue

            if cand_nz >= base_weights_active_abs:
                continue

            cand_kl = self.kl_to_base(ctx)

            if best_pruner is None:
                set_best(pruner=pruner, kl=cand_kl, nz=cand_nz, q=cand_q)
                continue

            eps = 1e-9
            if cand_kl < best_kl - eps:
                set_best(pruner=pruner, kl=cand_kl, nz=cand_nz, q=cand_q)
            elif abs(cand_kl - best_kl) <= eps:
                if cand_nz < best_nz:
                    set_best(pruner=pruner, kl=cand_kl, nz=cand_nz, q=cand_q)
                elif cand_nz == best_nz and ctx.is_better(cand_q, float(best_q)):
                    set_best(pruner=pruner, kl=cand_kl, nz=cand_nz, q=cand_q)

        if best_pruner is None or best_working_state is None:
            ctx.reset_working_to_base()
            self.done = True
            return None

        ctx.restore_working_state(best_working_state)
        ctx.commit()

        best_pruner.last_model = copy.deepcopy(ctx.model)
        best_pruner.last_pruning_state = copy.deepcopy(ctx.current_pruning_state)

        self.step_index += 1
        self.last_step = PrunerStep(
            step_index=self.step_index,
            shortname=best_pruner.shortname,
        )

        print(
            f"[SEARCH] chose {best_pruner.shortname} | "
            f"KL={best_kl:.6f} | weights_abs={best_nz} | Q_val={best_q:.4f}"
        )

        if self.max_iterations is not None and self.step_index >= self.max_iterations:
            self.done = True

        return best_pruner

    def next_regression(self, ctx: BaseContext) -> Optional[BasePruner]:
        """Select the candidate pruner with the best quality metric for regression and commit it to the context."""
        ctx.reset_working_to_base()
        base_weights_active_abs = int(ctx.get_current_weights_active_abs(model=ctx.model))

        best_pruner: Optional[BasePruner] = None
        best_working_state: Optional[ActivePruningState] = None
        best_nz: Optional[int] = None
        best_q: Optional[float] = None

        def set_best(pruner: BasePruner, nz: int, q: float) -> None:
            """Update the best-candidate tracking variables with the given pruner and its metrics."""
            nonlocal best_pruner, best_working_state, best_nz, best_q
            best_pruner = pruner
            best_working_state = ctx.capture_working_state()
            best_nz = nz
            best_q = q

        for short in self.candidates:
            ctx.reset_working_to_base()

            pruner: BasePruner = self._factory.create(short)
            state: PrunerState = self.pruner_state_manager.get_state(pruner.shortname)

            if isinstance(state, PrunerIntervalState) and state.done:
                self.done = True
                return None

            pruner.pruner_state = state
            pruner.run()

            if pruner.last_snapshot is None:
                continue

            snap = pruner.last_snapshot
            cand_nz = int(snap.weights_active_abs)
            cand_q = float(snap.Q_val)

            if not ctx.satisfy_qt(cand_q, self.qt_abs):
                continue

            if cand_nz >= base_weights_active_abs:
                continue

            if best_pruner is None:
                set_best(pruner=pruner, nz=cand_nz, q=cand_q)
                continue

            eps = 1e-9
            if ctx.is_better(cand_q, float(best_q)) and abs(cand_q - float(best_q)) > eps:
                set_best(pruner=pruner, nz=cand_nz, q=cand_q)
            elif abs(cand_q - float(best_q)) <= eps and cand_nz < best_nz:
                set_best(pruner=pruner, nz=cand_nz, q=cand_q)

        if best_pruner is None or best_working_state is None:
            ctx.reset_working_to_base()
            self.done = True
            return None

        ctx.restore_working_state(best_working_state)
        ctx.commit()

        best_pruner.last_model = copy.deepcopy(ctx.model)
        best_pruner.last_pruning_state = copy.deepcopy(ctx.current_pruning_state)

        self.step_index += 1
        self.last_step = PrunerStep(step_index=self.step_index, shortname=best_pruner.shortname)

        print(
            f"[SEARCH] chose {best_pruner.shortname} | "
            f"Q_val={best_q:.6f} | weights_abs={best_nz}"
        )

        if self.max_iterations is not None and self.step_index >= self.max_iterations:
            self.done = True

        return best_pruner

    def kl_to_base(
        self,
        ctx: BaseContext,
        eps: float = 1e-12,
    ) -> float:
        """Compute the mean per-sample KL divergence between the baseline outputs and the current working-state predictions."""
        kl_values: List[float] = []

        new_outputs = ctx.predict_all_inner_val_outputs(use_working_state=True)

        for y_proba_new, base_fold_output in zip(new_outputs, self.baseline_output):
            p = np.clip(base_fold_output, eps, 1.0)
            q = np.clip(np.asarray(y_proba_new, dtype=float), eps, 1.0)

            kl_per_sample = np.sum(p * np.log(p / q), axis=1)
            kl_values.append(float(np.mean(kl_per_sample)))

        return float(np.mean(kl_values))