from __future__ import annotations

from typing import Dict, Optional, Sequence

from pruner.pruner_state import PrunerIntervalState, PrunerState


class PrunerStateManager:
    def __init__(
        self,
        *,
        min_intervals: int = 3,
        max_depth: int = 2,
        width_schedule: Optional[Sequence[int]] = None,
        attempts_per_width_by_shortname: Optional[dict[str, int]] = None,
    ) -> None:
        self._states: Dict[str, PrunerState] = {}

        self.min_intervals = int(min_intervals)
        self.max_depth = int(max_depth)

        self.width_schedule = [int(x) for x in (width_schedule or [10, 20, 50])]
        self.attempts_per_width_by_shortname = {
            str(k).strip().upper(): int(v) for k, v in (attempts_per_width_by_shortname or {}).items()
        }

    @staticmethod
    def _key(shortname: str) -> str:
        return str(shortname).strip().upper()

    def get_init_state(self, shortname: str) -> PrunerState:
        key = self._key(shortname)

        if key in ("UP", "SP"):
            return PrunerIntervalState(
                shortname=key,
                min_intervals=self.min_intervals,
                max_depth=self.max_depth,
                width_schedule=list(self.width_schedule),
                attempts_per_width=int(self.attempts_per_width_by_shortname.get(key, 5)),
            )

        return PrunerState(shortname=key)

    def get_state(self, shortname: str) -> PrunerState:
        key = self._key(shortname)
        st = self._states.get(key)
        if st is None:
            st = self.get_init_state(key)
            self._states[key] = st
        return st

    def set_state(self, shortname: str, state: PrunerState) -> None:
        self._states[self._key(shortname)] = state
