from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, List, Optional

import torch

from pruner_utils import PrunerUtils

if TYPE_CHECKING:
    from pruner.base_interval_pruner import BaseIntervalPruner


@dataclass
class Interval:
    start_pct: float
    end_pct: float
    Q_val: float = float("-inf")
    t_val: float = 0.0
    success: bool = False


class Explorer:
    """
    The explorer can be used to applie pruning in an interval depth search
    """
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
        perm: torch.Tensor,
        num_active: int,
        initial_mask: Optional[torch.Tensor] = None,
    ) -> None:
        self.pruner = pruner

        self.start_pct = float(start_pct)
        self.end_pct = float(end_pct)
        self.num_intervals = int(num_intervals)

        self.depth = int(depth)

        self.depth_remaining = int(depth_remaining)

        self.intervals_remaining = int(intervals_remaining)

        self.perm = perm
        self.num_active = int(num_active)

        self.children: List["Explorer"] = []
        self.intervals: List[Interval] = []

        if initial_mask is None:
            self.current_mask = torch.zeros(self.num_active, dtype=torch.bool)
        else:
            self.current_mask = initial_mask.clone()

        self.accepted_intervals: List[Interval] = []

        self.last_accepted_interval: Optional[Interval] = None
        self.last_mask: Optional[torch.Tensor] = None

        self.had_multi_candidate: bool = False
        self.top_level_success: bool = False

    # Create the intervals
    def _make_intervals(self) -> List[Interval]:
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

    # Get the weights inside the interval
    def _interval_indices(self, it: Interval) -> torch.Tensor:
        k_start: int = int(self.num_active * (it.start_pct / 100.0))
        k_end: int = int(self.num_active * (it.end_pct / 100.0))
        k_start: int = max(0, min(self.num_active, k_start))
        k_end: int = max(0, min(self.num_active, k_end))

        if k_end <= k_start:
            return torch.zeros(0, dtype=torch.long)

        return self.perm[k_start:k_end]

    def _inherit_last_from_child(self, child: "Explorer") -> None:
        """
        Inherits the last accepted interval and success flags from a child explorer
        """
        if child.last_accepted_interval is None or child.last_mask is None:
            return

        self.last_accepted_interval = child.last_accepted_interval
        self.last_mask = child.last_mask

        if child.top_level_success:
            self.top_level_success = True
        if child.had_multi_candidate:
            self.had_multi_candidate = True

    def iter_accepted_intervals(self) -> Iterable["Interval"]:
        """
        Iterates over all accepted intervals of this explorer and its children
        """
        yield from self.accepted_intervals
        for child in self.children:
            yield from child.iter_accepted_intervals()

    def search(self) -> None:
        """
        Searches for acceptable intervals by evaluating candidates and refining
        unsuccessful ranges recursively.
        """

        self.intervals = self._make_intervals()
        if not self.intervals:
            return

        base_items_header = int(self.current_mask.sum().item())

        print(
            f"{self.pruner.log_lable} Explorer depth={self.depth} "
            f"range=[{self.start_pct:.3f}%,{self.end_pct:.3f}%] "
            f"intervals={len(self.intervals)} | base_items={base_items_header} | "
            f"remaining_intervals={self.intervals_remaining} | depth_remaining={self.depth_remaining}"
        )

        for interval in self.intervals:
            idx = self._interval_indices(interval)

            base_items = int(self.current_mask.sum().item())

            if idx.numel() > 0:
                new_items = int((~self.current_mask[idx]).sum().item())
            else:
                new_items = 0

            total_items = base_items + new_items

            if new_items <= 0:
                interval.Q_val = float("-inf")
                interval.t_val = 0.0
                interval.success = False
                continue

            if new_items > 1:
                self.had_multi_candidate = True

            candidate_mask = self.current_mask.clone()
            candidate_mask[idx] = True

            self.pruner._restore_base_state()
            self.pruner._apply_candidate(self.pruner._active_ctx, candidate_mask)

            interval.Q_val, interval.t_val = PrunerUtils.evaluate_Q(self.pruner.ctx, self.pruner.metric, self.pruner.average)

            interval.success = bool(interval.Q_val >= float(self.pruner.qt_abs))

            print(
                f"{self.pruner.log_lable} [{interval.start_pct:.1f}%,{interval.end_pct:.1f}%] "
                f"items={total_items} (new={new_items}, base={base_items}) | "
                f"Q_val={interval.Q_val:.4f} | t={interval.t_val:.3f}s | success={interval.success}"
            )

            if interval.success:
                self.current_mask = candidate_mask
                self.accepted_intervals.append(interval)

                self.last_accepted_interval = interval
                self.last_mask = candidate_mask

                if self.depth == 0:
                    self.top_level_success = True

                self.intervals_remaining -= 1

        if self.intervals_remaining <= 0:
            return

        if self.depth_remaining <= 0:
            return

        refine_candidates = [it for it in self.intervals if not it.success]
        if not refine_candidates:
            return

        refine_candidates.sort(key=lambda x: (x.Q_val, -x.t_val), reverse=True)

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
                perm=self.perm,
                num_active=self.num_active,
                initial_mask=self.current_mask,
            )
            self.children.append(child)

            child.search()

            self.intervals_remaining = child.intervals_remaining

            self._inherit_last_from_child(child)

            if self.intervals_remaining <= 0:
                return
