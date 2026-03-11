from __future__ import annotations

from typing import List, Optional

import numpy as np

from iterator.base_iterator import BaseIterator
from pruner.base_pruner import BasePruner
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_step import PrunerStep
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner_utils import PrunerUtils, TabPFNContext

class SearchIterator(BaseIterator):
    def __init__(
        self,
        *,
        qt_abs: float,
        metric: str,
        average: str,
        pruner_state_manager: PrunerStateManager,
        pruner_factory_registry: PrunerFactoryRegistry,
        candidates: List[str],
        max_iterations: Optional[int] = None
    ) -> None:
        """
        Search iterator is used to find the best current pruner for the current state
        A list of possible is given an tried in every iteration
        """
        super().__init__(
            qt_abs=qt_abs,
            metric=metric,
            average=average,
            pruner_state_manager=pruner_state_manager,
            pruner_factory_registry=pruner_factory_registry
        )

        self.candidates = candidates
        self.max_iterations = max_iterations

        self.base_val_proba = None
        self.base_kl_ready = False

    
    def ensure_base_kl(self, ctx: TabPFNContext) -> None:
        """
        ensures the kl divergence for base
        """
        if self.base_kl_ready:
            return;

        y_proba: np.ndarray = ctx.clf.predict_proba(ctx.X_val)
        self.base_val_proba = np.asarray(y_proba, dtype=float)

        self.base_kl_ready = True


    def next(self, ctx: TabPFNContext) -> Optional[BasePruner]:
        """
        Start the next iteration
        """
        if self.done:
            return None
        
        self.ensure_base_kl(ctx)

        if self.max_iterations is not None and self.step_index >= self.max_iterations:
            self.done = True
            return None

        base_state = PrunerUtils.snapshot_state_dict(PrunerUtils.find_backbone_in_classifier(ctx.clf))
        base_weights_active_abs = PrunerUtils.get_current_weights_active_abs(PrunerUtils.find_backbone_in_classifier(ctx.clf))

        best_pruner: Optional[BasePruner] = None
        best_kl: Optional[float] = None
        best_nz: Optional[int] = None
        best_q: Optional[float] = None

        def set_best_state(pruner: BasePruner, kl: Optional[float], nz: int, q: float) -> None:
            nonlocal best_pruner, best_kl, best_nz, best_q
            best_pruner = pruner
            best_kl = kl
            best_nz = nz
            best_q = q

        for short in self.candidates:
            pruner: BasePruner = self._factory.create(short)

            self._set_state(ctx, base_state)
            state = self.pruner_state_manager.get_state(pruner.shortname)
            pruner.pruner_state = state
            pruner.run()

            # Pruning didnt work out, so skip
            if pruner.last_state is None or pruner.last_snapshot is None:
                continue

            # Pruner not good enough, so skip
            if pruner.last_snapshot.Q_val < self.qt_abs:
                continue

            # Nothing was pruned, so skip
            if pruner.last_snapshot.weights_active_abs >= base_weights_active_abs:
                continue

            cand_kl: Optional[float] = None
            self._set_state(ctx, pruner.last_state)
            cand_kl = self.kl_to_base(ctx, base_proba=self.base_val_proba)
            self._set_state(ctx, base_state)
                    

            # Set first candidate
            if best_pruner is None:
                set_best_state(pruner, cand_kl, pruner.last_snapshot.weights_active_abs, pruner.last_snapshot.Q_val)
                continue

            eps = 1e-9
            # New Candidate is by eps better, so take new candidate
            if cand_kl < best_kl - eps:
                set_best_state(pruner, cand_kl, pruner.last_snapshot.weights_active_abs, pruner.last_snapshot.Q_val)
            # KL is within eps? So decide by other criteria 
            elif abs(cand_kl - best_kl) <= eps:
                # New candidate pruned more weights? so take new candidate
                if pruner.last_snapshot.weights_active_abs < best_nz:
                    set_best_state(pruner, cand_kl, pruner.last_snapshot.weights_active_abs, pruner.last_snapshot.Q_val)
                # New candidate got better quality? So take new candidate
                elif pruner.last_snapshot.weights_active_abs == best_nz and pruner.last_snapshot.Q_val > best_q:
                    set_best_state(pruner, cand_kl, pruner.last_snapshot.weights_active_abs, pruner.last_snapshot.Q_val)


        if best_pruner is None or best_pruner.last_state is None:
            self._set_state(ctx, base_state)
            self.done = True
            return None

        self._set_state(ctx, best_pruner.last_state)

        self.step_index += 1
        self.last_step = PrunerStep(step_index=self.step_index, shortname=best_pruner.shortname)

        if best_kl is not None:
            print(f"[SEARCH] chose {best_pruner.shortname} | KL={best_kl:.6f} | weights_abs={best_nz} | Q_val={best_q:.4f}")
        else:
            print(f"[SEARCH] chose {best_pruner.shortname} | KL=n/a | weights_abs={best_nz} | Q_val={best_q:.4f}")

        return best_pruner

    def kl_to_base(
        self,
        ctx: TabPFNContext,
        base_proba: np.ndarray,
        eps: float = 1e-12,
    ) -> float:
        """
        get the difference of the kl base to the kl of candidate
        """
        
        y_proba: np.ndarray = ctx.clf.predict_proba(ctx.X_val)
        y_proba_new: np.ndarray = np.asarray(y_proba, dtype=float)

        p = np.clip(base_proba, eps, 1.0)
        q = np.clip(y_proba_new, eps, 1.0)

        kl_per_sample = np.sum(p * np.log(p / q), axis=1)

        return float(np.mean(kl_per_sample))
