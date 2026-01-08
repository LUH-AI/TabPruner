from __future__ import annotations

from typing import Optional, Sequence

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
        candidates: Sequence[str],
        prepruner: Optional[str] = None,
        max_iterations: Optional[int] = None,
        reset_kl_after_prepruner: bool = False,
    ) -> None:
        super().__init__(
            qt_abs=qt_abs,
            metric=metric,
            average=average,
            pruner_state_manager=pruner_state_manager,
            pruner_factory_registry=pruner_factory_registry
        )

        self.candidates = [str(x).upper() for x in candidates]
        self.prepruner = str(prepruner).upper() if prepruner else None
        self.max_iterations = max_iterations
        self.reset_kl_after_prepruner = bool(reset_kl_after_prepruner)

        self._did_pre = False
        self._iters_done = 0

        self.base_val_proba = None
        self._kl_base_ready = False

    def _ensure_kl_base(self, ctx: TabPFNContext) -> None:
        if self._kl_base_ready:
            return
        try:
            self.base_val_proba = PrunerUtils.compute_val_proba(ctx)
        except Exception as exc:
            print(f"[SEARCH/KL] base_val_proba nicht verfügbar: {exc}")
            self.base_val_proba = None
        self._kl_base_ready = True

    def on_prepruner_finished(self, ctx: TabPFNContext) -> None:
        if not self.reset_kl_after_prepruner:
            return
        self._kl_base_ready = False
        self._ensure_kl_base(ctx)

    def _run_candidate(self, pruner: BasePruner) -> None:
        state = self.pruner_state_manager.get_state(pruner.shortname)
        pruner.pruner_state = state
        pruner.run()

    def next(self, ctx: TabPFNContext) -> Optional[BasePruner]:
        if self.done:
            return None

        self._ensure_kl_base(ctx)

        if (not self._did_pre) and self.prepruner:
            self._did_pre = True
            p = self._factory.create(str(self.prepruner).strip().upper())

            self._run_candidate(p)
            self.on_prepruner_finished(ctx)

            idx = self._next_step_index()
            self.last_step = PrunerStep(step_index=idx, shortname=p.shortname)
            return p

        if self.max_iterations is not None and self._iters_done >= self.max_iterations:
            self.done = True
            return None

        base_state = PrunerUtils.snapshot_state_dict(PrunerUtils.find_backbone_in_classifier(ctx.clf))
        base_nz = int(PrunerUtils.get_current_weights_active_abs(PrunerUtils.find_backbone_in_classifier(ctx.clf)))

        best_pruner: Optional[BasePruner] = None
        best_state: Optional[dict] = None
        best_kl: Optional[float] = None
        best_nz: Optional[int] = None
        best_q: Optional[float] = None

        for short in self.candidates:
            pruner: BasePruner = self._factory.create(str(short).strip().upper())

            self._restore_state(ctx, base_state)
            self._run_candidate(pruner)

            if pruner.last_state is None or pruner.last_snapshot is None:
                continue

            if float(pruner.last_snapshot.Q_val) < self.qt_abs:
                continue

            cand_nz = pruner.last_snapshot.weights_active_abs
            cand_q = float(pruner.last_snapshot.Q_val)

            if cand_nz >= base_nz:
                continue

            cand_kl: Optional[float] = None
            if self.base_val_proba is not None:
                try:
                    self._restore_state(ctx, pruner.last_state)
                    cand_kl = float(PrunerUtils.kl_to_base(ctx, base_proba=self.base_val_proba, eps=1e-12))
                except Exception as exc:
                    print(f"[SEARCH/KL]: KL nicht berechnet für {short}: {exc}")
                    cand_kl = None
                finally:
                    self._restore_state(ctx, base_state)

            if best_pruner is None:
                best_pruner, best_state, best_kl, best_nz, best_q = (
                    pruner,
                    pruner.last_state,
                    cand_kl,
                    cand_nz,
                    cand_q,
                )
                continue

            eps = 1e-9
            if cand_kl is not None and best_kl is not None:
                if cand_kl < best_kl - eps:
                    best_pruner, best_state, best_kl, best_nz, best_q = (
                        pruner,
                        pruner.last_state,
                        cand_kl,
                        cand_nz,
                        cand_q,
                    )
                elif abs(cand_kl - best_kl) <= eps:
                    if cand_nz < int(best_nz):
                        best_pruner, best_state, best_kl, best_nz, best_q = (
                            pruner,
                            pruner.last_state,
                            cand_kl,
                            cand_nz,
                            cand_q,
                        )
                    elif cand_nz == int(best_nz) and cand_q > float(best_q):
                        best_pruner, best_state, best_kl, best_nz, best_q = (
                            pruner,
                            pruner.last_state,
                            cand_kl,
                            cand_nz,
                            cand_q,
                        )
                continue

            if cand_nz < int(best_nz):
                best_pruner, best_state, best_kl, best_nz, best_q = (
                    pruner,
                    pruner.last_state,
                    cand_kl,
                    cand_nz,
                    cand_q,
                )
            elif cand_nz == int(best_nz) and cand_q > float(best_q):
                best_pruner, best_state, best_kl, best_nz, best_q = (
                    pruner,
                    pruner.last_state,
                    cand_kl,
                    cand_nz,
                    cand_q,
                )

        if best_pruner is None or best_state is None:
            self._restore_state(ctx, base_state)
            self.done = True
            return None

        self._restore_state(ctx, best_state)
        self._iters_done += 1

        idx = self._next_step_index()
        self.last_step = PrunerStep(step_index=idx, shortname=best_pruner.shortname)

        if best_kl is not None:
            print(f"[SEARCH] chose {best_pruner.shortname} | KL={best_kl:.6f} | weights_abs={best_nz} | Q_val={best_q:.4f}")
        else:
            print(f"[SEARCH] chose {best_pruner.shortname} | KL=n/a | weights_abs={best_nz} | Q_val={best_q:.4f}")

        return best_pruner
