from __future__ import annotations

from typing import Dict, List, Optional

from constants import PrunerName
from pruner.pruner_state import PrunerIntervalState, PrunerState


class PrunerStateManager:
    """
    Contains the current pruning state. 
    In every iterator step a new pruner is used, but has to continue from the previous pruner
    """
    def __init__(
        self,
        *,
        min_intervals: int = 3,
        max_depth: int = 2,
        max_intervals_limit: int = 100,
        width_schedule: Optional[List[int]] = None,
        attempts_per_width_by_shortname: Optional[dict[str, int]] = None,
    ) -> None:
        """Initialise the manager with shared schedule parameters and an empty state registry."""
        self._states: Dict[str, PrunerState] = {}

        self.min_intervals = min_intervals
        self.max_depth = max_depth

        self.max_intervals_limit = max_intervals_limit
        self.width_schedule = width_schedule
        self.attempts_per_width_by_shortname = {
            str(k).strip().upper(): int(v) for k, v in (attempts_per_width_by_shortname or {}).items()
        }

    @staticmethod
    def _key(shortname: str) -> str:
        """Normalise a pruner shortname to a stripped uppercase registry key."""
        return str(shortname).strip().upper()

    def get_init_state(self, shortname: str) -> PrunerState:
        """Create and return a fresh initial PrunerState for the given shortname using the manager's schedule parameters."""
        key = self._key(shortname)

        if key in (PrunerName.UP_INT, PrunerName.SP_INT):
            return PrunerIntervalState(
                shortname=key,
                min_intervals=self.min_intervals,
                max_depth=self.max_depth,
                width_schedule=list(self.width_schedule),
                max_intervals_limit=int(self.max_intervals_limit),
                attempts_per_width=int(self.attempts_per_width_by_shortname.get(key, 5)),
            )

        raise ValueError(f"No state defined for {key}")

    def get_state(self, shortname: str) -> PrunerState:
        """
        Get the pruner state by shortname
        """
        key = self._key(shortname)
        st = self._states.get(key)
        if st is None:
            st = self.get_init_state(key)
            self._states[key] = st
        return st

    def set_state(self, shortname: str, state: PrunerState) -> None:
        """
        Set the pruner state by shortname
        """
        self._states[self._key(shortname)] = state
