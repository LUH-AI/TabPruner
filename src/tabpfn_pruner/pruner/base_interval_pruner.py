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

        self._baseline_nonzero: Optional[int] = None
        self._baseline_total_params: Optional[int] = None
        self._baseline_weights_prunable: Optional[int] = None
        self._baseline_structs_prunable: Optional[int] = None

        self._base_state: Optional[dict] = None
        self._active_ctx: Any = None
        self._backbone: Any = None

    @abstractmethod
    def _collect_active(self, backbone: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def _num_active(self, active_ctx: Any) -> int:
        raise NotImplementedError

    @abstractmethod
    def _apply_candidate(self, backbone: Any, active_ctx: Any, candidate_mask: torch.Tensor) -> None:
        raise NotImplementedError

    @abstractmethod
    def _count_active_now(self, backbone: Any, active_ctx: Any) -> int:
        raise NotImplementedError

    def _restore_base_state(self) -> None:
        assert self._backbone is not None and self._base_state is not None
        self._backbone.load_state_dict(self._base_state)

    @property
    def accepted_intervals(self) -> List[Tuple[float, float]]:
        if self.explorer is None:
            return []
        return [(it.start_pct, it.end_pct) for it in self.explorer.get_accepted_intervals_flat()]

    @property
    def successful_intervals(self) -> List[Tuple[float, float]]:
        if self.explorer is None:
            return []
        arr = [it for it in self.explorer.intervals if getattr(it, "success", False)]
        return [(it.start_pct, it.end_pct) for it in arr]

    @property
    def pending_intervals_sorted(self) -> List[Tuple[float, float, float]]:
        if self.explorer is None:
            return []
        arr = [it for it in self.explorer.intervals if not getattr(it, "success", False)]
        arr.sort(key=lambda x: x.Q, reverse=True)
        return [(it.start_pct, it.end_pct, it.Q) for it in arr]

    @property
    def last_interval_width_pct(self) -> float:
        if self.explorer is None or self.explorer.last_accepted_interval is None:
            return 0.0
        it = self.explorer.last_accepted_interval
        return float(it.end_pct - it.start_pct)

    @property
    def top_level_success(self) -> bool:
        if self.explorer is None:
            return False
        return bool(self.explorer.top_level_success)

    @property
    def had_multi_candidate(self) -> bool:
        if self.explorer is None:
            return False
        return bool(self.explorer.had_multi_candidate)

    def pct_pruned_total(self) -> Optional[float]:
        if (
            self._baseline_total_params in (None, 0)
            or self._baseline_nonzero is None
            or self.last_snapshot is None
        ):
            return None
        return (
            100.0
            * float(self._baseline_nonzero - int(self.last_snapshot.weights_active_abs))
            / float(self._baseline_total_params)
        )

    def _format_intervals(self, intervals: List[Tuple[float, float]]) -> List[str]:
        return [f"[{format(start, '.15g')},{format(end, '.15g')}]" for (start, end) in intervals]

    def get_pruner_step(self, step_index: int) -> PrunerStep:
        if self.run_seed is None:
            raise RuntimeError(f"{self.shortname}: run_seed ist None - wurde run() bereits ausgeführt?")
        return IntervalPrunerStep(
            step_index=int(step_index),
            shortname=str(self.shortname),
            seed=int(self.run_seed),
            intervals=self._format_intervals(self.accepted_intervals),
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

    @staticmethod
    def _interval_to_slice(num_active: int, start_pct: float, end_pct: float) -> Tuple[int, int]:
        k_start = int(num_active * (start_pct / 100.0))
        k_end = int(num_active * (end_pct / 100.0))
        k_start = max(0, min(num_active, k_start))
        k_end = max(0, min(num_active, k_end))
        return k_start, k_end

    def run(self) -> "BaseIntervalPruner":
        state: PrunerIntervalState = self.pruner_state

        num_intervals = int(state.current_num_intervals())
        min_intervals = int(state.min_intervals)
        max_depth = int(state.max_depth)

        if num_intervals <= 0:
            raise ValueError("num_intervals muss > 0 sein.")

        seed = int(torch.seed())
        self.run_seed = seed
        self.explorer = None

        assert self.ctx is not None
        clf = self.ctx.clf
        self._backbone = PrunerUtils.find_backbone_in_classifier(clf)
        self._base_state = PrunerUtils.snapshot_state_dict(self._backbone)

        nonzero0 = PrunerUtils.count_nonzero_params(self._backbone)
        total_params = sum(p.numel() for p in self._backbone.parameters())
        self._baseline_nonzero = int(nonzero0)
        self._baseline_total_params = int(total_params)
        self._baseline_weights_prunable = int(PrunerUtils.get_current_weights_prunable(self._backbone))
        self._baseline_structs_prunable = int(PrunerUtils.get_current_structures_prunable(self._backbone))

        self._restore_base_state()

        self._active_ctx = self._collect_active(self._backbone)
        num_active = int(self._num_active(self._active_ctx))

        best_last_mask: Optional[torch.Tensor] = None
        root: Optional["Explorer"] = None

        if num_active > 0:
            effective_top = min(int(num_intervals), num_active)

            gen = torch.Generator().manual_seed(seed)
            perm = torch.randperm(num_active, generator=gen)

            root = Explorer(
                pruner=self,
                start_pct=0.0,
                end_pct=100.0,
                num_intervals=effective_top,
                depth=0,
                depth_remaining=int(max_depth),
                intervals_remaining=int(min_intervals),
                perm=perm,
                num_active=num_active,
                initial_mask=None,
            )

            root.search()
            best_last_mask = root.last_mask

            state.on_after_pruner_run(
                top_level_success=root.top_level_success,
                log_prefix=str(self.shortname),
            )

        self._restore_base_state()
        if best_last_mask is not None:
            self._apply_candidate(self._backbone, self._active_ctx, best_last_mask)

        self.explorer = root

        state_dict = PrunerUtils.snapshot_state_dict(self._backbone)
        assert self.metric is not None and self.average is not None and self.ctx is not None
        _, snap = PrunerUtils.evaluate_and_snapshot(
            self.ctx,
            backbone=self._backbone,
            metric=self.metric,
            average=self.average,
        )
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
        ctx: TabPFNContext,
        metric: str,
        average: str,
        step: PrunerStep,
    ) -> "BaseIntervalPruner":
        if not isinstance(step, IntervalPrunerStep):
            raise TypeError(f"{self.shortname}: falscher Step-Typ: {type(step).__name__}")

        self.ctx = ctx
        self.metric = metric
        self.average = average
        self.qt_abs = None

        seed = int(step.seed)
        self.run_seed = seed

        interval_strings = step.intervals
        num_intervals_hint = step.num_intervals_hint

        clf = ctx.clf
        self._backbone = PrunerUtils.find_backbone_in_classifier(clf)
        self._base_state = PrunerUtils.snapshot_state_dict(self._backbone)

        nonzero0 = PrunerUtils.count_nonzero_params(self._backbone)
        total_params = sum(p.numel() for p in self._backbone.parameters())
        self._baseline_nonzero = int(nonzero0)
        self._baseline_total_params = int(total_params)
        self._baseline_weights_prunable = int(PrunerUtils.get_current_weights_prunable(self._backbone))
        self._baseline_structs_prunable = int(PrunerUtils.get_current_structures_prunable(self._backbone))

        _, base_snap = PrunerUtils.evaluate_and_snapshot(
            ctx,
            backbone=self._backbone,
            metric=metric,
            average=average,
        )
        print(
            f"[{self.shortname}-RAND-INT/REPLAY] "
            f"Q0={base_snap.Q:.4f} | t={base_snap.t_infer:.3f}s | weights_active_abs={base_snap.weights_active_abs}"
        )

        self._active_ctx = self._collect_active(self._backbone)
        num_active = int(self._num_active(self._active_ctx))

        if num_active <= 0:
            print(f"[{self.shortname}-RAND-INT/REPLAY] Keine aktiven Einheiten im Ausgangszustand.")
            self._restore_base_state()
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
            self._restore_base_state()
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
            self._restore_base_state()
            self._set_last(state=self._base_state, snapshot=base_snap)

            self._build_replay_explorer(
                perm=perm,
                num_active=num_active,
                used_intervals=used_intervals,
                accepted_mask=accepted_mask,
                num_intervals_hint=num_intervals_hint,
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

        self._restore_base_state()
        self._apply_candidate(self._backbone, self._active_ctx, accepted_mask)

        state_dict = PrunerUtils.snapshot_state_dict(self._backbone)
        _, snap = PrunerUtils.evaluate_and_snapshot(
            ctx,
            backbone=self._backbone,
            metric=metric,
            average=average,
        )
        self._set_last(state=state_dict, snapshot=snap)

        self._build_replay_explorer(
            perm=perm,
            num_active=num_active,
            used_intervals=used_intervals,
            accepted_mask=accepted_mask,
            num_intervals_hint=num_intervals_hint,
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
        num_intervals_hint: Optional[int],
    ) -> None:
        root = Explorer(
            pruner=self,
            start_pct=0.0,
            end_pct=100.0,
            num_intervals=int(num_intervals_hint) if num_intervals_hint else max(1, len(used_intervals)),
            depth=0,
            depth_remaining=0,
            intervals_remaining=0,
            perm=perm,
            num_active=num_active,
            initial_mask=None,
        )

        root.accepted_intervals = []
        for (s, e, _cnt) in used_intervals:
            it = Interval(start_pct=float(s), end_pct=float(e), Q=float("inf"), t=0.0, success=True)
            root.accepted_intervals.append(it)

        root.last_mask = accepted_mask.clone()
        root.current_mask = accepted_mask.clone()
        root.last_accepted_interval = root.accepted_intervals[-1] if root.accepted_intervals else None
        root.top_level_success = True
        root.had_multi_candidate = any(cnt > 1 for (_s, _e, cnt) in used_intervals)

        self.explorer = root
