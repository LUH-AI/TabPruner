from __future__ import annotations
from typing import List, Sequence, Tuple, Optional, Dict, Any

import torch
import torch.nn as nn

from pruner_utils import PrunerUtils
from tabpfn_runtime import TabPFNContext


class StructuredPruner:
    def __init__(self, verbose: bool = True) -> None:
        self.verbose = verbose

        self.last_state: Optional[dict] = None
        self.last_Q: Optional[float] = None
        self.last_t: Optional[float] = None
        self.last_nonzero: Optional[int] = None
        self.last_label: Optional[str] = None

        self.history: List[Tuple[float, float, int]] = []

        self.total_structures_before: Optional[int] = None
        self.total_structures_after: Optional[int] = None
        self.pruned_structs: Optional[int] = None
        self.pct_pruned_structs: Optional[float] = None
        self.pct_pruned_total: Optional[float] = None

        self.best_seed: Optional[int] = None
        self.seeds_tried: List[int] = []
        self.interval_width_pct: Optional[float] = None
        self.num_seeds: Optional[int] = None
        self.accepted_intervals: List[Tuple[float, float]] = []
        self.seeds_from_outside: Optional[bool] = None

    def _reset_last_run(self) -> None:
        self.last_state = None
        self.last_Q = None
        self.last_t = None
        self.last_nonzero = None
        self.last_label = None

        self.history = []

        self.total_structures_before = None
        self.total_structures_after = None
        self.pruned_structs = None
        self.pct_pruned_structs = None
        self.pct_pruned_total = None

        self.best_seed = None
        self.seeds_tried = []
        self.interval_width_pct = None
        self.num_seeds = None
        self.accepted_intervals = []
        self.seeds_from_outside = None

    @staticmethod
    def _collect_structured_modules(backbone: nn.Module) -> List[nn.Linear]:
        modules: List[nn.Linear] = []
        for m in backbone.modules():
            if isinstance(m, nn.Linear) and hasattr(m, "weight"):
                modules.append(m)
        return modules

    @staticmethod
    def _remaining_active_outputs_for_module(m: nn.Module) -> int:
        W = m.weight
        mask = getattr(m, "weight_mask", None)
        if mask is not None:
            M = mask
        else:
            M = (W != 0).to(W.dtype)
        row_active = (M.view(W.size(0), -1).sum(dim=1) > 0)
        return int(row_active.sum().item())

    @staticmethod
    def _collect_active_structures(
        backbone: nn.Module,
    ) -> List[Tuple[nn.Linear, int]]:
        active_structs: List[Tuple[nn.Linear, int]] = []
        for m in backbone.modules():
            if not isinstance(m, nn.Linear):
                continue
            W = m.weight
            mask = getattr(m, "weight_mask", None)
            if mask is not None:
                M = mask
            else:
                M = (W != 0).to(W.dtype)
            row_active = (M.view(W.size(0), -1).sum(dim=1) > 0)
            idx = row_active.nonzero(as_tuple=False).view(-1)
            for i in idx.tolist():
                active_structs.append((m, int(i)))
        return active_structs

    @staticmethod
    def _zero_structures(
        structures: List[Tuple[nn.Linear, int]],
        indices: torch.Tensor,
    ) -> int:
        if indices.numel() == 0:
            return 0

        zeroed = 0
        with torch.no_grad():
            for idx in indices.tolist():
                m, row_idx = structures[idx]
                W = m.weight.data
                already_zero = bool((W[row_idx, :] == 0).all().item())
                W[row_idx, :] = 0.0
                if hasattr(m, "bias") and isinstance(m.bias, torch.Tensor):
                    if m.bias.data.numel() == W.size(0):
                        m.bias.data[row_idx] = 0.0
                if not already_zero:
                    zeroed += 1
        return zeroed

    def prune(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
        *,
        interval_width_pct: float,
        seeds: Optional[Sequence[int]] = None,
    ) -> None:
        self._reset_last_run()

        if interval_width_pct <= 0.0 or interval_width_pct > 100.0:
            raise ValueError(
                "interval_width_pct muss im Bereich (0, 100] liegen, "
                f"aktuell: {interval_width_pct}"
            )

        clf = ctx.clf
        backbone = PrunerUtils.find_backbone_in_classifier(clf)

        modules = self._collect_structured_modules(backbone)
        total_structs = 0
        for m in modules:
            total_structs += self._remaining_active_outputs_for_module(m)
        self.total_structures_before = total_structs

        base_state = PrunerUtils.snapshot_state_dict(backbone)
        Q0, t0 = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero0 = PrunerUtils.count_nonzero_params(backbone)

        history: List[Tuple[float, float, int]] = [(0.0, Q0, nonzero0)]

        if self.verbose:
            print(
                f"[SP-RAND] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | "
                f"t={t0:.3f}s | nonzero={nonzero0} | "
                f"active_structures={total_structs}"
            )

        if total_structs == 0:
            if self.verbose:
                print("[SP-RAND] Keine aktiven Strukturen im Ausgangszustand.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "SP-RAND(p≈0.00%, base)"

            self.history = history
            self.total_structures_after = 0
            self.pruned_structs = 0
            self.pct_pruned_structs = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = None
            self.seeds_tried = []
            self.interval_width_pct = float(interval_width_pct)
            self.num_seeds = 0
            self.accepted_intervals = []
            self.seeds_from_outside = seeds is not None
            return

        total_params_before: int = sum(p.numel() for p in backbone.parameters())

        best_state: dict = base_state
        best_Q: float = Q0
        best_t: float = t0
        best_pct: float = 0.0
        best_seed: Optional[int] = None
        best_nonzero: int = nonzero0

        if seeds is None or len(seeds) == 0:
            seeds_list: List[int] = [
                int(torch.randint(0, 2**31 - 1, (1,)).item())
                for _ in range(5)
            ]
            seeds_from_outside = False
        else:
            seeds_list = [int(s) for s in seeds]
            seeds_from_outside = True

        self.interval_width_pct = float(interval_width_pct)
        self.num_seeds = len(seeds_list)
        self.seeds_from_outside = seeds_from_outside

        num_intervals: int = max(1, int(round(100.0 / float(interval_width_pct))))

        any_seed_worked = False
        accepted_intervals_for_best_seed: List[Tuple[float, float]] = []
        seeds_tried: List[int] = []

        for seed in seeds_list:
            seeds_tried.append(seed)
            if self.verbose:
                print(f"[SP-RAND] Versuche Seed={seed}")

            backbone.load_state_dict(base_state)
            active_structs = self._collect_active_structures(backbone)
            N: int = len(active_structs)
            if N == 0:
                if self.verbose:
                    print("[SP-RAND] Keine aktiven Strukturen im Base-Status.")
                break

            gen = torch.Generator()
            gen.manual_seed(seed)
            perm = torch.randperm(N, generator=gen)

            accepted_mask = torch.zeros(N, dtype=torch.bool)
            accepted_intervals_for_seed: List[Tuple[float, float]] = []

            last_good_state_for_seed: dict = base_state
            last_good_Q_for_seed: float = Q0
            last_good_t_for_seed: float = t0
            last_good_pct_for_seed: float = 0.0
            last_good_nonzero_for_seed: int = nonzero0

            for interval_idx in range(1, num_intervals + 1):
                end_pct: float = float(interval_width_pct) * interval_idx
                if end_pct > 100.0:
                    end_pct = 100.0
                start_pct: float = max(0.0, end_pct - float(interval_width_pct))

                if end_pct <= 0.0 or start_pct >= 100.0:
                    continue

                k_start: int = int(N * (start_pct / 100.0))
                k_end: int = int(N * (end_pct / 100.0))
                k_start = max(0, min(N, k_start))
                k_end = max(0, min(N, k_end))

                if k_end <= k_start:
                    continue

                chosen_indices: torch.Tensor = perm[k_start:k_end]
                if chosen_indices.numel() <= 0:
                    continue

                candidate_mask = accepted_mask.clone()
                candidate_mask[chosen_indices] = True

                candidate_zero_indices: torch.Tensor = candidate_mask.nonzero(
                    as_tuple=False
                ).view(-1)
                k_structs: int = int(candidate_zero_indices.numel())
                if k_structs <= 0:
                    continue

                backbone.load_state_dict(base_state)
                _ = self._zero_structures(active_structs, candidate_zero_indices)

                Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
                nonzero = PrunerUtils.count_nonzero_params(backbone)
                history.append((end_pct, Qn, nonzero))

                if self.verbose:
                    modules_now = self._collect_structured_modules(backbone)
                    active_structs_now = 0
                    for m in modules_now:
                        active_structs_now += self._remaining_active_outputs_for_module(m)

                    print(
                        f"[SP-RAND] [{start_pct:.1f}%,{end_pct:.1f}%] "
                        f"{k_structs} structures | Q={Qn:.4f} | t={dt:.3f}s | "
                        f"active_structures={active_structs_now}"
                    )

                if Qn >= qt_abs:
                    accepted_mask = candidate_mask
                    accepted_intervals_for_seed.append(
                        (float(start_pct), float(end_pct))
                    )
                    last_good_state_for_seed = PrunerUtils.snapshot_state_dict(backbone)
                    last_good_Q_for_seed = Qn
                    last_good_t_for_seed = dt
                    last_good_pct_for_seed = end_pct
                    last_good_nonzero_for_seed = nonzero

            if accepted_mask.any():
                any_seed_worked = True

                best_state = last_good_state_for_seed
                best_Q = last_good_Q_for_seed
                best_t = last_good_t_for_seed
                best_pct = last_good_pct_for_seed
                best_seed = int(seed)
                best_nonzero = last_good_nonzero_for_seed
                accepted_intervals_for_best_seed = accepted_intervals_for_seed

                if self.verbose:
                    print(
                        f"[SP-RAND] Seed={seed} liefert finalen Kandidaten: "
                        f"max_interval_end={best_pct:.3f}%, Q={best_Q:.4f}, "
                        f"nonzero={best_nonzero}. "
                        f"Weitere Seeds werden nicht mehr getestet."
                    )
                break
            else:
                if self.verbose:
                    print(
                        f"[SP-RAND] Seed={seed} hat keine Intervalle mit Q >= QT_abs geliefert."
                    )

        backbone.load_state_dict(best_state)

        nonzero_final: int = PrunerUtils.count_nonzero_params(backbone)
        modules_final = self._collect_structured_modules(backbone)
        total_structs_after: int = 0
        for m in modules_final:
            total_structs_after += self._remaining_active_outputs_for_module(m)

        self.total_structures_after = total_structs_after

        pruned_structs: int = total_structs - total_structs_after
        self.pruned_structs = pruned_structs

        if total_structs > 0:
            pct_pruned_structs: float = 100.0 * pruned_structs / total_structs
        else:
            pct_pruned_structs = 0.0
        if total_params_before > 0:
            pct_pruned_total: float = 100.0 * (nonzero0 - nonzero_final) / total_params_before
        else:
            pct_pruned_total = 0.0

        self.pct_pruned_structs = pct_pruned_structs
        self.pct_pruned_total = pct_pruned_total

        if not any_seed_worked and self.verbose:
            print(
                "[SP-RAND] Kein Seed konnte irgendein Intervall-Set mit Q >= QT_abs erreichen. "
                "Basiszustand bleibt erhalten."
            )

        if self.verbose:
            print(
                f"[SP-RAND] Geprunte Strukturen={pruned_structs} von {total_structs} "
                f"({pct_pruned_structs:.2f}% der Strukturen; "
                f"{pct_pruned_total:.2f}% der Gesamt-Parameter nach Nonzero-Zählung)"
            )

        label = f"SP-RAND(p≈{best_pct:.2f}%, seed={best_seed})"

        self.last_state = best_state
        self.last_Q = best_Q
        self.last_t = best_t
        self.last_nonzero = nonzero_final
        self.last_label = label

        self.history = history
        self.best_seed = best_seed
        self.seeds_tried = [int(s) for s in seeds_tried]
        self.accepted_intervals = accepted_intervals_for_best_seed

    def to_runner_step_dict(self, step_index: int) -> Dict[str, Any]:
        intervals = [
            f"{int(start)}-{int(end)}"
            for (start, end) in self.accepted_intervals
        ]

        return {
            "step": step_index,
            "kind": "sp",
            "mode": "sp_rand",
            "seed": self.best_seed,
            "intervals": intervals,
        }
