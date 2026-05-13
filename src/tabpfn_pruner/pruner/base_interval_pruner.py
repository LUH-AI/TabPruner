from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

import torch

from context.base_context import ActivePruningState, BaseContext, PrunableView
from pruner.base_pruner import BasePruner
from pruner.explorer import Explorer, Interval
from pruner.pruner_state import PrunerIntervalState
from pruner.pruner_step import IntervalPrunerStep, PrunerStep


class BaseIntervalPruner(BasePruner, ABC):
    def __init__(
        self,
        name: str,
        shortname: str,
        ctx: BaseContext,
        qt_abs: float,
    ) -> None:
        """Initialize the interval pruner, delegating to BasePruner and setting the explorer and seed to None."""
        super().__init__(
            name=name,
            shortname=shortname,
            ctx=ctx,
            qt_abs=qt_abs,
        )

        self.explorer: Optional[Explorer] = None
        self.run_seed: Optional[int] = None

    @abstractmethod
    def set_prunable_view(self) -> PrunableView:
        raise NotImplementedError

    @abstractmethod
    def get_num_active(self, view: PrunableView) -> int:
        raise NotImplementedError

    @abstractmethod
    def apply_interval(
        self,
        state: ActivePruningState,
        view: PrunableView,
        interval: Interval,
    ) -> int:
        raise NotImplementedError

    def get_pruner_step(self, step_index: int) -> IntervalPrunerStep:
        """Build and return an IntervalPrunerStep capturing all accepted intervals from the last explorer run."""
        accepted_intervals: List[Tuple[float, float]] = []
        if self.explorer is not None:
            accepted_intervals = [
                (it.start_pct, it.end_pct)
                for it in list(self.explorer.iter_accepted_intervals())
            ]

        return IntervalPrunerStep(
            shortname=self.shortname,
            intervals=accepted_intervals,
            seed=self.run_seed,
            step_index=step_index,
        )

    @staticmethod
    def _parse_interval_strings(interval_strings: Sequence[str]) -> List[Tuple[float, float]]:
        """Parse a sequence of '[start,end]' or 'start,end' strings into a list of valid (start, end) float tuples."""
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

    def run(self) -> "BaseIntervalPruner":
        """Execute the interval search via an Explorer, update the pruner state, and store the final snapshot."""
        state: PrunerIntervalState = self.pruner_state
        self.run_seed = int(torch.seed())

        ref_view = self.set_prunable_view()
        num_active = int(self.get_num_active(ref_view))

        if num_active > 0:
            effective_top = min(state.current_num_intervals(), num_active)

            self.explorer = Explorer(
                pruner=self,
                start_pct=0.0,
                end_pct=100.0,
                num_intervals=effective_top,
                depth=0,
                depth_remaining=state.max_depth,
                intervals_remaining=state.min_intervals,
                num_active=num_active,
                seed=int(self.run_seed),
            )

            self.explorer.search()

            state.on_after_pruner_run(
                top_level_success=self.explorer.top_level_success,
                log_prefix=self.shortname,
            )

        final_snapshot = None
        if self.explorer is not None and self.explorer.last_accepted_interval is not None:
            final_snapshot = self.explorer.last_accepted_interval.snapshot
        else:
            final_snapshot = self.ctx._measure_snapshot_for_current_working_state()

        self._set_last(
            model=None,
            pruning_state=copy.deepcopy(self.ctx.current_pruning_state),
            snapshot=final_snapshot,
        )

        self.ctx = None
        self.qt_abs = None

        return self

    def run_from_runner(
        self,
        step: PrunerStep,
    ) -> "BaseIntervalPruner":
        """Replay a previously recorded set of intervals from a runner step without re-running the search."""
        if not isinstance(step, IntervalPrunerStep):
            raise TypeError(f"{self.shortname}: falscher Step-Typ: {type(step).__name__}")

        self.qt_abs = None
        self.run_seed = int(step.seed)

        parsed = self._parse_interval_strings(step.intervals)
        if not parsed:
            self._set_last(
                model=None,
                pruning_state=copy.deepcopy(self.ctx.current_pruning_state),
                snapshot=self.ctx._measure_snapshot_for_current_working_state(),
            )
            self.explorer = None
            return self

        used_intervals: List[Tuple[float, float, int]] = []
        ref_view = self.set_prunable_view()
        num_active = int(self.get_num_active(ref_view))

        last_snapshot = None

        for start_pct, end_pct in parsed:
            interval = Interval(start_pct=float(start_pct), end_pct=float(end_pct))
            working_before = self.ctx.capture_working_state()

            def apply_pruning(state: ActivePruningState, interval_obj: Interval = interval) -> None:
                view = self.set_prunable_view()
                self.apply_interval(state, view, interval_obj)

            snap = self.ctx.prune(
                apply_pruning=apply_pruning,
            )

            if snap is None:
                self.ctx.restore_working_state(working_before)
                continue

            last_snapshot = snap
            used_intervals.append((float(start_pct), float(end_pct), 1))

        if last_snapshot is None:
            last_snapshot = self.ctx._measure_snapshot_for_current_working_state()

        self._set_last(
            model=None,
            pruning_state=copy.deepcopy(self.ctx.current_pruning_state),
            snapshot=last_snapshot,
        )

        self._build_replay_explorer(
            num_active=num_active,
            used_intervals=used_intervals,
        )

        return self

    def _build_replay_explorer(
        self,
        *,
        num_active: int,
        used_intervals: List[Tuple[float, float, int]],
    ) -> None:
        """Construct a synthetic Explorer whose accepted_intervals mirror the replayed intervals for bookkeeping."""
        root = Explorer(
            pruner=self,
            start_pct=0.0,
            end_pct=100.0,
            num_intervals=max(1, len(used_intervals)),
            depth=0,
            depth_remaining=0,
            intervals_remaining=0,
            num_active=num_active,
            seed=int(self.run_seed) if self.run_seed is not None else 0,
        )

        root.accepted_intervals = []
        for s, e, _cnt in used_intervals:
            it = Interval(
                start_pct=float(s),
                end_pct=float(e),
                Q_val=float("inf"),
                t_val=0.0,
                success=True,
            )
            root.accepted_intervals.append(it)

        root.last_accepted_interval = root.accepted_intervals[-1] if root.accepted_intervals else None
        root.top_level_success = bool(root.accepted_intervals)
        root.had_multi_candidate = any(cnt > 1 for (_s, _e, cnt) in used_intervals)

        self.explorer = root