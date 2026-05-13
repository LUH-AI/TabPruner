from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class PrunerState:
    """
    Base class of possible other pruner states
    """
    shortname: str


@dataclass
class PrunerIntervalState(PrunerState):
    """
    Contains the needed information for the current and next interval pruner
    """
    min_intervals: int = 3
    max_depth: int = 2
    width_schedule: List[int] = field(default_factory=lambda: [10, 20, 50])
    attempts_per_width: int = 5

    idx: int = 0
    mult: int = 1
    attempts_left: int = 0
    max_intervals_limit: int = 100
    done: bool = False

    def __post_init__(self) -> None:
        """Validate and normalise all interval-state fields after dataclass initialisation."""
        self.min_intervals = int(self.min_intervals)
        self.max_depth = int(self.max_depth)

        self.width_schedule = [int(x) for x in (self.width_schedule or []) if int(x) > 0]
        if not self.width_schedule:
            self.width_schedule = [10, 20, 50]

        self.attempts_per_width = int(self.attempts_per_width)
        if self.attempts_per_width <= 0:
            self.attempts_per_width = 1

        if self.attempts_left <= 0:
            self.attempts_left = int(self.attempts_per_width)

    def current_num_intervals(self) -> int:
        """Return the current number of intervals, capped at max_intervals_limit."""
        val = int(self.width_schedule[self.idx]) * int(self.mult)
        return min(val, self.max_intervals_limit)

    def _advance_width(self) -> None:
        """Move to the next entry in the width schedule, wrapping with a multiplier increase and marking done if the limit is reached."""
        self.idx += 1
        if self.idx >= len(self.width_schedule):
            self.idx = 0
            self.mult *= 10

        if self.current_num_intervals() >= self.max_intervals_limit:
            self.done = True
            return

        self.attempts_left = int(self.attempts_per_width)

    def _decrement_attempt(self) -> None:
        """Consume one pruning attempt and advance the width schedule when all attempts for the current width are exhausted."""
        self.attempts_left -= 1
        if self.attempts_left <= 0:
            self._advance_width()

    def on_after_pruner_run(self, *, top_level_success: bool | None, log_prefix: str) -> None:
        """
        Call after pruner was applied to update the state
        """
        nint = self.current_num_intervals()

        if top_level_success is False:
            self._decrement_attempt()
            tls = "False"
            action = "decr/advance?"
        elif top_level_success is True:
            tls = "True "
            action = "keep"
        else:
            tls = "None "
            action = "keep"

        print(
            f"[{log_prefix}/WIDTH] {self.shortname} "
            f"top_level_success={tls} -> {action:<12} | "
            f"attempts_left={self.attempts_left:>2}/{self.attempts_per_width:<2} | "
            f"num_intervals={nint}"
        )
