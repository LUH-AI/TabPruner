from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, List, Optional

from context.base_context import ActivePruningState, ModelSnapshot

if TYPE_CHECKING:
    from pruner.base_interval_pruner import BaseIntervalPruner


@dataclass
class Interval:
    start_pct: float
    end_pct: float
    Q_val: float = float("-inf")
    t_val: float = 0.0
    success: bool = False
    snapshot: Optional[ModelSnapshot] = None


class Explorer:
    def __init__(
        self,
        pruner: "BaseIntervalPruner",
        *,
        start_pct: float,
        end_pct: float,
        num_intervals: int,
        depth: int,
        depth_remaining: int,
        intervals_remaining: int,
        num_active: int,
        seed: int,
    ) -> None:
        """Initialize an Explorer node with its pruner reference, search range, budget counters, and empty result lists."""
        self.pruner = pruner

        self.start_pct = float(start_pct)
        self.end_pct = float(end_pct)
        self.num_intervals = int(num_intervals)

        self.depth = int(depth)
        self.depth_remaining = int(depth_remaining)
        self.intervals_remaining = int(intervals_remaining)

        self.num_active = int(num_active)
        self.seed = int(seed)

        self.children: List["Explorer"] = []
        self.intervals: List[Interval] = []
        self.accepted_intervals: List[Interval] = []

        self.last_accepted_interval: Optional[Interval] = None
        self.had_multi_candidate: bool = False
        self.top_level_success: bool = False

    def _make_intervals(self) -> List[Interval]:
        """Divide the [start_pct, end_pct] range into evenly-spaced Interval objects up to num_intervals wide."""
        effective = min(self.num_intervals, self.num_active)
        if effective <= 0:
            return []

        width = (self.end_pct - self.start_pct) / float(effective)
        if width <= 0.0:
            return []

        out: List[Interval] = []
        cur = self.start_pct
        eps = 1e-9

        while cur < self.end_pct - eps:
            cur_end = min(cur + width, self.end_pct)
            out.append(Interval(start_pct=float(cur), end_pct=float(cur_end)))
            cur = cur_end

        return out

    def _inherit_last_from_child(self, child: "Explorer") -> None:
        """Propagate the child's last accepted interval, top-level success flag, and multi-candidate flag to this node."""
        if child.last_accepted_interval is not None:
            self.last_accepted_interval = child.last_accepted_interval

        if child.top_level_success:
            self.top_level_success = True

        if child.had_multi_candidate:
            self.had_multi_candidate = True

    def iter_accepted_intervals(self) -> Iterable["Interval"]:
        """Yield all accepted intervals from this node and recursively from all child nodes."""
        yield from self.accepted_intervals
        for child in self.children:
            yield from child.iter_accepted_intervals()

    def search(self) -> None:
        """Evaluate each interval in this node and recursively refine unsuccessful ones in child explorers."""
        if self.intervals_remaining <= 0:
            return

        self.intervals = self._make_intervals()
        if not self.intervals:
            return

        print(
            f"[{self.pruner.shortname}] Explorer depth={self.depth} "
            f"range=[{self.start_pct:.3f}%,{self.end_pct:.3f}%] "
            f"intervals={len(self.intervals)} | "
            f"remaining_intervals={self.intervals_remaining} | "
            f"depth_remaining={self.depth_remaining}"
        )

        for interval in self.intervals:
            if self.intervals_remaining <= 0:
                return

            working_before = self.pruner.ctx.capture_working_state()

            def apply_pruning(state: ActivePruningState, interval_obj: Interval = interval) -> None:
                view = self.pruner.set_prunable_view()
                newly_selected = int(self.pruner.apply_interval(state, view, interval_obj))
                if newly_selected > 1:
                    self.had_multi_candidate = True

            snap = self.pruner.ctx.prune(
                apply_pruning=apply_pruning,
            )

            interval.snapshot = snap
            interval.Q_val = float(snap.Q_val)
            interval.t_val = float(snap.t_infer_val)
            interval.success = self.pruner.ctx.satisfy_qt(interval.Q_val, self.pruner.qt_abs)

            print(
                f"[{self.pruner.shortname}] [{interval.start_pct:.1f}%,{interval.end_pct:.1f}%] "
                f"Q_val={interval.Q_val:.4f} | t={interval.t_val:.3f}s | success={interval.success}"
            )

            if interval.success:
                self.accepted_intervals.append(interval)
                self.last_accepted_interval = interval

                if self.depth == 0:
                    self.top_level_success = True

                self.intervals_remaining -= 1
            else:
                self.pruner.ctx.restore_working_state(working_before)

        if self.depth_remaining <= 0:
            return

        refine_candidates = [it for it in self.intervals if not it.success]
        if not refine_candidates:
            return

        if self.pruner.ctx.is_higher_better():
            refine_candidates.sort(key=lambda x: (x.Q_val, -x.t_val), reverse=True)
        else:
            refine_candidates.sort(key=lambda x: (x.Q_val, x.t_val), reverse=False)

        for refine_it in refine_candidates:
            if self.intervals_remaining <= 0:
                return

            k_start = int(self.num_active * (refine_it.start_pct / 100.0))
            k_end = int(self.num_active * (refine_it.end_pct / 100.0))
            n_child = max(0, k_end - k_start)
            if n_child <= 1:
                continue

            child_intervals = min(10, n_child)

            child = Explorer(
                pruner=self.pruner,
                start_pct=refine_it.start_pct,
                end_pct=refine_it.end_pct,
                num_intervals=child_intervals,
                depth=self.depth + 1,
                depth_remaining=self.depth_remaining - 1,
                intervals_remaining=self.intervals_remaining,
                num_active=self.num_active,
                seed=self.seed,
            )
            self.children.append(child)

            child.search()

            self.intervals_remaining = child.intervals_remaining
            self._inherit_last_from_child(child)

            if self.intervals_remaining <= 0:
                return