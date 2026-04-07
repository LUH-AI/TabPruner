from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Sequence, Tuple

import torch

from context.base_context import BaseContext, PrunableView
from pruner.base_pruner import BasePruner
from pruner.explorer import Explorer, Interval
from pruner.pruner_state import PrunerIntervalState
from pruner.pruner_step import IntervalPrunerStep, PrunerStep


class BaseIntervalPruner(BasePruner, ABC):
    """
    The base class for interval pruners.
    Stores the start state once and lets the explorer test intervals
    cumulatively on the current model state.
    """

    def __init__(
        self,
        name: str,
        shortname: str,
        ctx: BaseContext,
        qt_abs: float,
    ) -> None:
        super().__init__(
            name=name,
            shortname=shortname,
            ctx=ctx,
            qt_abs=qt_abs,
        )

        self.explorer: Optional[Explorer] = None
        self.run_seed: Optional[int] = None

        self._base_state: Optional[dict] = None
        self._prunable_view: Optional[PrunableView] = None

    @abstractmethod
    def set_prunable_view(self) -> None:
        raise NotImplementedError

    def clear_prunable_view(self) -> None:
        self._prunable_view = None

    @abstractmethod
    def get_num_active(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def apply_interval(self, interval: Interval) -> int:
        raise NotImplementedError

    @staticmethod
    def _snapshot_module_state(module: Any) -> dict:
        return copy.deepcopy(module.state_dict())

    def restore_base_state(self) -> None:
        assert self._backbone is not None and self._base_state is not None
        self._backbone.load_state_dict(self._base_state)

    def get_pruner_step(self, step_index: int) -> IntervalPrunerStep:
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
        state: PrunerIntervalState = self.pruner_state
        self.run_seed = int(torch.seed())

        self._backbone = self.ctx.find_backbone()
        self._base_state = self._snapshot_module_state(self._backbone)

        self.set_prunable_view()
        num_active = int(self.get_num_active())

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

        state_dict = self._snapshot_module_state(self._backbone)
        snap = self.ctx.evaluate_and_snapshot()
        self._set_last(state=state_dict, snapshot=snap)

        self.clear_prunable_view()
        self.ctx = None
        self.qt_abs = None
        self._backbone = None
        self._base_state = None

        return self

    def run_from_runner(
        self,
        step: PrunerStep,
    ) -> "BaseIntervalPruner":
        if not isinstance(step, IntervalPrunerStep):
            raise TypeError(f"{self.shortname}: falscher Step-Typ: {type(step).__name__}")

        self.qt_abs = None
        self.run_seed = int(step.seed)
        interval_strings = step.intervals

        self._backbone = self.ctx.find_backbone()
        self._base_state = self._snapshot_module_state(self._backbone)

        self.set_prunable_view()

        base_snap = self.ctx.evaluate_and_snapshot()
        print(
            f"[{self.shortname}-RAND-INT/REPLAY] "
            f"Q0_val={base_snap.Q_val:.4f} | "
            f"t_val={base_snap.t_infer_val:.3f}s | "
            f"weights_active_abs={base_snap.weights_active_abs}"
        )

        num_active = int(self.get_num_active())
        if num_active <= 0:
            print(f"[{self.shortname}-RAND-INT/REPLAY] Keine aktiven Einheiten im Ausgangszustand.")
            self._set_last(state=self._base_state, snapshot=base_snap)
            self.explorer = None

            self.clear_prunable_view()
            self.ctx = None
            self._backbone = None
            self._base_state = None
            return self

        parsed = self._parse_interval_strings(interval_strings)
        if not parsed:
            print(f"[{self.shortname}-RAND-INT/REPLAY] Keine gültigen Intervalle angegeben.")
            self._set_last(state=self._base_state, snapshot=base_snap)
            self.explorer = None

            self.clear_prunable_view()
            self.ctx = None
            self._backbone = None
            self._base_state = None
            return self

        used_intervals: List[Tuple[float, float, int]] = []

        for start_pct, end_pct in parsed:
            interval = Interval(start_pct=float(start_pct), end_pct=float(end_pct))
            selected = int(self.apply_interval(interval))
            if selected <= 0:
                continue
            used_intervals.append((float(start_pct), float(end_pct), selected))

        state_dict = self._snapshot_module_state(self._backbone)
        snap = self.ctx.evaluate_and_snapshot()
        self._set_last(state=state_dict, snapshot=snap)

        self._build_replay_explorer(
            num_active=num_active,
            used_intervals=used_intervals,
        )

        self.clear_prunable_view()
        self.ctx = None
        self._backbone = None
        self._base_state = None

        return self

    def _build_replay_explorer(
        self,
        *,
        num_active: int,
        used_intervals: List[Tuple[float, float, int]],
    ) -> None:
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