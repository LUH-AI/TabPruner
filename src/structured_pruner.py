from __future__ import annotations
from typing import List, Tuple, Dict, Any, Optional

import torch
import torch.nn as nn

from pruner_utils import PrunerUtils
from tabpfn_runtime import TabPFNContext


class StructuredPruner:

    def __init__(
        self,
        interval_width_pct: float = 10.0,
        num_seeds: int = 5,
        verbose: bool = True,
    ) -> None:
        self.interval_width_pct = float(interval_width_pct)
        self.num_seeds = int(num_seeds)
        self.verbose = verbose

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
    ) -> Tuple[dict, float, float, int, str, Dict[str, Any]]:
        if self.interval_width_pct <= 0.0 or self.interval_width_pct > 100.0:
            raise ValueError(
                "interval_width_pct muss im Bereich (0, 100] liegen, "
                f"aktuell: {self.interval_width_pct}"
            )

        clf = ctx.clf
        backbone = PrunerUtils.find_backbone_in_classifier(clf)

        modules = self._collect_structured_modules(backbone)
        total_structs = 0
        for m in modules:
            total_structs += self._remaining_active_outputs_for_module(m)

        base_state = PrunerUtils.snapshot_state_dict(backbone)
        Q0, t0 = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero0 = PrunerUtils.count_nonzero_params(backbone)

        if self.verbose:
            print(
                f"[SP-RAND] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | "
                f"t={t0:.3f}s | nonzero={nonzero0} | "
                f"active_structures={total_structs}"
            )

        if total_structs == 0:
            label = "SP-RAND(p≈0.00%, base)"
            meta = {
                "n_label": 0.0,
                "history": [(0.0, Q0, nonzero0)],
                "total_structures_before": 0,
                "total_structures_after": 0,
                "best_seed": None,
            }
            return base_state, Q0, t0, nonzero0, label, meta

        total_params_before: int = sum(p.numel() for p in backbone.parameters())

        history: List[Tuple[float, float, int]] = [(0.0, Q0, nonzero0)]

        best_state: dict = base_state
        best_Q: float = Q0
        best_t: float = t0
        best_pct: float = 0.0
        best_seed: Optional[int] = None
        best_nonzero: int = nonzero0

        seeds: List[int] = [
            int(torch.randint(0, 2**31 - 1, (1,)).item())
            for _ in range(max(1, self.num_seeds))
        ]

        interval_width_pct: float = float(self.interval_width_pct)
        num_intervals: int = max(1, int(round(100.0 / interval_width_pct)))

        any_seed_worked = False

        for seed in seeds:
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

            seed_best_state: Optional[dict] = None
            seed_best_Q: float = float("-inf")
            seed_best_t: float = 0.0
            seed_best_pct: float = 0.0
            seed_best_nonzero: int = float("inf")

            for interval_idx in range(1, num_intervals + 1):
                end_pct: float = interval_width_pct * interval_idx
                if end_pct > 100.0:
                    end_pct = 100.0
                start_pct: float = max(0.0, end_pct - interval_width_pct)

                if end_pct <= 0.0 or start_pct >= 100.0:
                    continue

                k_start: int = int(N * (start_pct / 100.0))
                k_end: int = int(N * (end_pct / 100.0))
                k_start = max(0, min(N, k_start))
                k_end = max(0, min(N, k_end))

                if k_end <= k_start:
                    continue

                chosen_indices: torch.Tensor = perm[k_start:k_end]
                k_structs: int = int(chosen_indices.numel())
                if k_structs <= 0:
                    continue

                backbone.load_state_dict(base_state)

                zeroed = self._zero_structures(active_structs, chosen_indices)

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
                    better_for_seed = False
                    if Qn > seed_best_Q:
                        better_for_seed = True
                    elif Qn == seed_best_Q and nonzero < seed_best_nonzero:
                        better_for_seed = True

                    if better_for_seed:
                        seed_best_state = PrunerUtils.snapshot_state_dict(backbone)
                        seed_best_Q = Qn
                        seed_best_t = dt
                        seed_best_pct = end_pct
                        seed_best_nonzero = nonzero

            if seed_best_state is not None:
                any_seed_worked = True

                best_state = seed_best_state
                best_Q = seed_best_Q
                best_t = seed_best_t
                best_pct = seed_best_pct
                best_seed = seed
                best_nonzero = seed_best_nonzero

                if self.verbose:
                    print(
                        f"[SP-RAND] Seed={seed} liefert besten Kandidaten: "
                        f"p = {best_pct:.3f}%, Q={best_Q:.4f}, nonzero={best_nonzero}. "
                        f"Weitere Seeds werden nicht mehr getestet."
                    )
                break

        # finalen Zustand laden (kann Basiszustand sein, falls kein Seed funktioniert)
        backbone.load_state_dict(best_state)

        nonzero_final: int = PrunerUtils.count_nonzero_params(backbone)
        modules_final = self._collect_structured_modules(backbone)
        total_structs_after: int = 0
        for m in modules_final:
            total_structs_after += self._remaining_active_outputs_for_module(m)

        pruned_structs: int = total_structs - total_structs_after
        if total_structs > 0:
            pct_pruned_structs: float = 100.0 * pruned_structs / total_structs
        else:
            pct_pruned_structs = 0.0
        if total_params_before > 0:
            pct_pruned_total: float = 100.0 * (nonzero0 - nonzero_final) / total_params_before
        else:
            pct_pruned_total = 0.0

        if not any_seed_worked and self.verbose:
            print(
                "[SP-RAND] Kein Seed konnte irgendein Intervall mit Q >= QT_abs erreichen. "
                "Basiszustand bleibt erhalten."
            )

        if self.verbose:
            print(
                f"[SP-RAND] Geprunte Strukturen={pruned_structs} von {total_structs} "
                f"({pct_pruned_structs:.2f}% der Strukturen; "
                f"{pct_pruned_total:.2f}% der Gesamt-Parameter nach Nonzero-Zählung)"
            )

        label = f"SP-RAND(p≈{best_pct:.2f}%, seed={best_seed})"
        meta: Dict[str, Any] = {
            "n_label": float(best_pct),
            "history": history,
            "total_structures_before": total_structs,
            "total_structures_after": total_structs_after,
            "best_seed": best_seed,
            "seeds_tried": [int(s) for s in seeds],
        }

        return best_state, best_Q, best_t, nonzero_final, label, meta
