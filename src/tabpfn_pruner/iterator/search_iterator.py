from __future__ import annotations

from typing import List, Optional

import numpy as np

from constants import DatasetType
from context.base_context import BaseContext, ContextState
from iterator.base_iterator import BaseIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_factory_registry import PrunerFactoryRegistry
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
        """
        Search iterator is used to find the best current pruner for the current state.
        A list of possible pruners is given and tried in every iteration.
        """
        super().__init__(
            qt_abs=qt_abs,
            pruner_state_manager=pruner_state_manager,
            pruner_factory_registry=pruner_factory_registry,
        )

        self.baseline_output: List[np.ndarray] = baseline_output
        self.candidates: List[str] = candidates
        self.max_iterations: Optional[int] = max_iterations

    def next(self, ctx: BaseContext) -> Optional[BasePruner]:
        """
        Start the next iteration.
        """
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
        """
        Start the next iteration for classification.
        """
        ctx.reset_working_to_base()
        base_weights_active_abs = int(ctx.get_current_weights_active_abs())

        best_pruner: Optional[BasePruner] = None
        best_working_state: Optional[ContextState] = None
        best_kl: Optional[float] = None
        best_nz: Optional[int] = None
        best_q: Optional[float] = None

        def set_best(pruner: BasePruner, kl: float, nz: int, q: float) -> None:
            nonlocal best_pruner, best_working_state, best_kl, best_nz, best_q
            best_pruner = pruner
            best_working_state = ctx.capture_working_state()
            best_kl = kl
            best_nz = nz
            best_q = q

        for short in self.candidates:
            ctx.reset_working_to_base()

            pruner: BasePruner = self._factory.create(short)
            state = self.pruner_state_manager.get_state(pruner.shortname)

            if hasattr(state, "done") and state.done:
                self.done = True
                return None

            pruner.pruner_state = state

            if pruner.last_snapshot is None or pruner.last_model is None:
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
        """
        Start the next iteration for regression.
        """
        ctx.reset_working_to_base()
        base_weights_active_abs = int(ctx.get_current_weights_active_abs())

        best_pruner: Optional[BasePruner] = None
        best_working_state: Optional[ContextState] = None
        best_nz: Optional[int] = None
        best_q: Optional[float] = None

        def set_best(pruner: BasePruner, nz: int, q: float) -> None:
            nonlocal best_pruner, best_working_state, best_nz, best_q
            best_pruner = pruner
            best_working_state = ctx.capture_working_state()
            best_nz = nz
            best_q = q

        for short in self.candidates:
            ctx.reset_working_to_base()

            pruner: BasePruner = self._factory.create(short)
            pruner.pruner_state = self.pruner_state_manager.get_state(pruner.shortname)
            pruner.run()

            if pruner.last_snapshot is None or pruner.last_model is None:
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
        kl_values: List[float] = []

        for inner_runtime, base_fold_output in zip(
            ctx.active_working_outer_fold_runtime.inner_runtimes,
            self.baseline_output,
        ):
            y_proba_new = np.asarray(
                ctx.predict_for_quality(inner_runtime.model, inner_runtime.inner_fold.valid_fold.X),
                dtype=float,
            )

            p = np.clip(base_fold_output, eps, 1.0)
            q = np.clip(y_proba_new, eps, 1.0)

            kl_per_sample = np.sum(p * np.log(p / q), axis=1)
            kl_values.append(float(np.mean(kl_per_sample)))

        return float(np.mean(kl_values))