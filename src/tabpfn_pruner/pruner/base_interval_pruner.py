from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Optional, Sequence, Tuple

import torch

from pruner.base_pruner import BasePruner
from pruner.explorer import Explorer, Interval
from pruner.pruner_state import PrunerIntervalState
from pruner.pruner_step import IntervalPrunerStep, PrunerStep
from pruner_utils import PrunerUtils, TabPFNContext


class BaseIntervalPruner(BasePruner, ABC):
    """
    The base class for interval pruners
    """
    def __init__(
        self,
        name: str,
        shortname: str,
        log_label: str,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
    ) -> None:
        super().__init__(
            name=name,
            shortname=shortname,
            log_label=log_label,
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
        )

        self.explorer: Optional["Explorer"] = None

        self.run_seed: Optional[int] = None

        self._base_state: Optional[dict] = None
        self._active_ctx: Any = None

    @abstractmethod
    def _collect_active(self, backbone: Any) -> Any:
        """
        Get the current active context
        """
        raise NotImplementedError

    @abstractmethod
    def _num_active(self, active_ctx: Any) -> int:
        """
        Get is number of active (non-zero) parameters
        """
        raise NotImplementedError

    @abstractmethod
    def _apply_candidate(self, active_ctx: Any, candidate_mask: torch.Tensor) -> None:
        """
        Applie pruning
        """
        raise NotImplementedError

    def _restore_base_state(self) -> None:
        """
        Reset to base state measured before the current pruner (Not the global baseline)
        """
        assert self._backbone is not None and self._base_state is not None
        self._backbone.load_state_dict(self._base_state)

    def get_pruner_step(self, step_index: int) -> IntervalPrunerStep:
        """
        Return the current pruner step for reproducability. Used for runner json
        """
        self.accepted_intervals: List[Tuple[float, float]] = [(it.start_pct, it.end_pct) for it in list(self.explorer.iter_accepted_intervals())]
        return IntervalPrunerStep(
            shortname=self.shortname,
            intervals=self.accepted_intervals,
            seed=self.run_seed,
            step_index=step_index
        )
        

    @staticmethod
    def _parse_interval_strings(interval_strings: Sequence[str]) -> List[Tuple[float, float]]:
        """
        Convert a list of intervals as string to tupel[float,float] that can be handled as intervals
        """
        parsed: List[Tuple[float, float]] = []
        for s in interval_strings:
            s = s.strip()
            if s.startswith("[") and s.endswith("]"):
                s = s[1:-1]
            parts = s.split(",")
            if len(parts) != 2:
                continue
            try:
                start = float(parts[0])
                end = float(parts[1])
            except ValueError:
                continue
            if end <= start:
                continue
            parsed.append((start, end))
        return parsed

    @staticmethod
    def _interval_to_slice(num_active: int, start_pct: float, end_pct: float) -> Tuple[int, int]:
        """
        Slice an interval into subinterval 
        """
        k_start = int(num_active * (start_pct / 100.0))
        k_end = int(num_active * (end_pct / 100.0))
        k_start = max(0, min(num_active, k_start))
        k_end = max(0, min(num_active, k_end))
        return k_start, k_end

    def run(self) -> "BaseIntervalPruner":
        """
        Run the base interval pruner
        """

        state: PrunerIntervalState = self.pruner_state
        self.run_seed: int = torch.seed()
        self._backbone = PrunerUtils.find_backbone_in_classifier(self.ctx.clf)
        self._base_state = PrunerUtils.snapshot_state_dict(self._backbone)
        self._active_ctx = self._collect_active(self._backbone)
        num_active: int = self._num_active(self._active_ctx)
        best_last_mask: Optional[torch.Tensor] = None


        # Are there any active weights or structs?
        if num_active > 0:
            effective_top: int = min(state.current_num_intervals(), num_active)

            gen: torch.Generator = torch.Generator().manual_seed(self.run_seed)
            perm: torch.Tensor = torch.randperm(num_active, generator=gen)

            self.explorer = Explorer(
                pruner=self,
                start_pct=0.0,
                end_pct=100.0,
                num_intervals=effective_top,
                depth=0,
                depth_remaining=state.max_depth,
                intervals_remaining=state.min_intervals,
                perm=perm,
                num_active=num_active,
                initial_mask=None,
            )

            self.explorer.search()
            best_last_mask: torch.Tensor = self.explorer.last_mask

            state.on_after_pruner_run(
                top_level_success=self.explorer.top_level_success,
                log_prefix=self.shortname,
            )

        # Reset state and then apply best mask
        self._backbone.load_state_dict(self._base_state)
        if best_last_mask is not None:
            self._apply_candidate(self._active_ctx, best_last_mask)

        state_dict = PrunerUtils.snapshot_state_dict(self._backbone)
        snap = PrunerUtils.evaluate_and_snapshot(self.ctx, self.metric, self.average)
        self._set_last(state=state_dict, snapshot=snap)

        self.ctx = None
        self.metric = None
        self.average = None
        self.qt_abs = None
        self._backbone = None
        self._base_state = None
        self._active_ctx = None

        return self

    def run_from_runner(
        self,
        step: PrunerStep,
    ) -> "BaseIntervalPruner":
        """
        Run the pruning process from runner
        """
        if not isinstance(step, IntervalPrunerStep):
            raise TypeError(f"{self.shortname}: falscher Step-Typ: {type(step).__name__}")

        self.qt_abs = None

        seed = int(step.seed)
        self.run_seed = seed

        interval_strings = step.intervals

        clf = self.ctx.clf
        self._backbone = PrunerUtils.find_backbone_in_classifier(clf)
        self._base_state = PrunerUtils.snapshot_state_dict(self._backbone)

        base_snap = PrunerUtils.evaluate_and_snapshot(self.ctx, self.metric, self.average)
        print(
            f"[{self.shortname}-RAND-INT/REPLAY] "
            f"Q0_val={base_snap.Q_val:.4f} | t_val={base_snap.t_infer_val:.3f}s | weights_active_abs={base_snap.weights_active_abs}"
        )

        self._active_ctx = self._collect_active(self._backbone)
        num_active = int(self._num_active(self._active_ctx))

        if num_active <= 0:
            print(f"[{self.shortname}-RAND-INT/REPLAY] Keine aktiven Einheiten im Ausgangszustand.")
            self._backbone.load_state_dict(self._base_state)
            self._set_last(state=self._base_state, snapshot=base_snap)
            self.explorer = None

            self.ctx = None
            self.metric = None
            self.average = None
            self._backbone = None
            self._base_state = None
            self._active_ctx = None
            return self

        parsed = self._parse_interval_strings(interval_strings)
        if not parsed:
            print(f"[{self.shortname}-RAND-INT/REPLAY] Keine gültigen Intervalle angegeben.")
            self._backbone.load_state_dict(self._base_state)
            self._set_last(state=self._base_state, snapshot=base_snap)
            self.explorer = None

            self.ctx = None
            self.metric = None
            self.average = None
            self._backbone = None
            self._base_state = None
            self._active_ctx = None
            return self

        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(num_active, generator=gen)

        accepted_mask = torch.zeros(num_active, dtype=torch.bool)
        used_intervals: List[Tuple[float, float, int]] = []

        for (start_pct, end_pct) in parsed:
            k_start, k_end = self._interval_to_slice(num_active, start_pct, end_pct)
            if k_end <= k_start:
                continue

            idx_interval = perm[k_start:k_end]
            if idx_interval.numel() <= 0:
                continue

            newly_selected = idx_interval[~accepted_mask[idx_interval]]
            if newly_selected.numel() == 0:
                continue

            accepted_mask[newly_selected] = True
            used_intervals.append((start_pct, end_pct, int(newly_selected.numel())))

        if accepted_mask.sum().item() == 0:
            print(f"[{self.shortname}-RAND-INT/REPLAY] Intervalle ergeben keine Auswahl (empty-selection).")
            self._backbone.load_state_dict(self._base_state)
            self._set_last(state=self._base_state, snapshot=base_snap)

            self._build_replay_explorer(
                perm=perm,
                num_active=num_active,
                used_intervals=used_intervals,
                accepted_mask=accepted_mask,
            )

            self.ctx = None
            self.metric = None
            self.average = None
            self._backbone = None
            self._base_state = None
            self._active_ctx = None
            return self

        if used_intervals:
            print(f"[{self.shortname}-RAND-INT/REPLAY] Verwendete Intervalle:")
            for (s_pct, e_pct, cnt) in used_intervals:
                print(f"[{self.shortname}-RAND-INT/REPLAY]   [{s_pct:.1f}%,{e_pct:.1f}%] -> {cnt}")

        self._backbone.load_state_dict(self._base_state)
        self._apply_candidate(self._active_ctx, accepted_mask)

        state_dict = PrunerUtils.snapshot_state_dict(self._backbone)
        snap = PrunerUtils.evaluate_and_snapshot(self.ctx, self.metric, self.average)
        self._set_last(state=state_dict, snapshot=snap)

        self._build_replay_explorer(
            perm=perm,
            num_active=num_active,
            used_intervals=used_intervals,
            accepted_mask=accepted_mask
        )

        self.ctx = None
        self.metric = None
        self.average = None
        self._backbone = None
        self._base_state = None
        self._active_ctx = None

        return self

    def _build_replay_explorer(
        self,
        *,
        perm: torch.Tensor,
        num_active: int,
        used_intervals: List[Tuple[float, float, int]],
        accepted_mask: torch.Tensor,
    ) -> None:
        root = Explorer(
            pruner=self,
            start_pct=0.0,
            end_pct=100.0,
            num_intervals=len(used_intervals),
            depth=0,
            depth_remaining=0,
            intervals_remaining=0,
            perm=perm,
            num_active=num_active,
            initial_mask=None,
        )

        root.accepted_intervals = []
        for (s, e, _cnt) in used_intervals:
            it = Interval(start_pct=float(s), end_pct=float(e), Q_val=float("inf"), t_val=0.0, success=True)
            root.accepted_intervals.append(it)

        root.last_mask = accepted_mask.clone()
        root.current_mask = accepted_mask.clone()
        root.last_accepted_interval = root.accepted_intervals[-1] if root.accepted_intervals else None
        root.top_level_success = True
        root.had_multi_candidate = any(cnt > 1 for (_s, _e, cnt) in used_intervals)

        self.explorer = root
