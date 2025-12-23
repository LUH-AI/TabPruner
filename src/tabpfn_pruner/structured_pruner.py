from __future__ import annotations
from typing import List, Sequence, Tuple, Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from pruner_utils import PrunerUtils, TabPFNContext


class StructuredPruner:
    def __init__(self) -> None:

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

        self.interval_width_start_pct: Optional[float] = None
        self.interval_width_final_pct: Optional[float] = None

        self.num_seeds: Optional[int] = None
        self.accepted_intervals: List[Tuple[float, float]] = []
        self.seeds_from_outside: Optional[bool] = None

        self.last_top_level_success: bool = False
        self.last_had_multi_candidate: bool = False

        self.attempts_remaining: Optional[int] = None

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

        self.interval_width_start_pct = None
        self.interval_width_final_pct = None

        self.num_seeds = None
        self.accepted_intervals = []
        self.seeds_from_outside = None
        self.last_top_level_success = False
        self.last_had_multi_candidate = False

    @staticmethod
    def _collect_structured_modules(backbone: nn.Module) -> List[nn.Linear]:
        modules: List[nn.Linear] = []

        for name, m in backbone.named_modules():
            if not isinstance(m, nn.Linear):
                continue

            if not (name.startswith("transformer_encoder.layers.") and ".mlp." in name):
                continue

            if hasattr(m, "weight"):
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

        for name, m in backbone.named_modules():
            if not isinstance(m, nn.Linear):
                continue

            if not (name.startswith("transformer_encoder.layers.") and ".mlp." in name):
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
    def sp_apply_pruning_by_row_indices(
        structures: List[Tuple[nn.Linear, int]],
        indices: torch.Tensor,
        *,
        bake: bool = True,
    ) -> int:
        if indices.numel() == 0:
            return 0

        removed = 0

        by_module: dict[nn.Linear, List[int]] = {}
        for idx in indices.tolist():
            m, row_idx = structures[idx]
            by_module.setdefault(m, []).append(int(row_idx))

        for m, rows in by_module.items():
            W: torch.Tensor = m.weight
            rows_t = torch.tensor(rows, device=W.device, dtype=torch.long)

            with torch.no_grad():
                already_zero = (W.detach()[rows_t, :] == 0).all(dim=1)
                removed += int((~already_zero).sum().item())

            mask = torch.ones_like(W, dtype=torch.float32)
            mask[rows_t, :] = 0.0

            prune.custom_from_mask(m, name="weight", mask=mask)

            if bake:
                prune.remove(m, "weight")

            if hasattr(m, "bias") and isinstance(m.bias, torch.Tensor) and m.bias.numel() == W.size(0):
                with torch.no_grad():
                    m.bias.data[rows_t] = 0.0

        return int(removed)
    
    def prune_random_intervals(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
        seeds: Sequence[int],
        num_intervals: int,
    ) -> None:

        min_intervals: int = 3
        max_depth: int = 2

        self._reset_last_run()
        self.last_had_multi_candidate = False

        if not seeds:
            raise ValueError("Structured-Random-Pruning erfordert eine nicht-leere Liste von Seeds.")

        if num_intervals <= 0:
            raise ValueError("num_intervals muss > 0 sein.")

        width_start_pct: float = 100.0 / float(num_intervals)
        self.interval_width_start_pct = float(width_start_pct)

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
        self.history.append((0.0, Q0, nonzero0))

        print(
            f"[SP-RAND-INT] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | "
            f"t={t0:.3f}s | nonzero={nonzero0} | "
            f"active_structures={total_structs}"
        )

        if total_structs == 0:
            print("[SP-RAND-INT] Keine aktiven Strukturen im Ausgangszustand.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "SP-RAND-INT(width≈0.0%, base)"

            self.total_structures_after = 0
            self.pruned_structs = 0
            self.pct_pruned_structs = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = None
            self.seeds_tried = []
            self.accepted_intervals = []
            return

        total_params_before: int = sum(p.numel() for p in backbone.parameters())

        best_state: dict = base_state
        best_Q: float = Q0
        best_t: float = t0
        best_pct: float = 0.0
        best_seed: Optional[int] = None
        best_nonzero: int = nonzero0
        best_width_pct: float = float(width_start_pct)

        any_seed_worked = False
        self.seeds_tried = [int(s) for s in seeds]
        accepted_intervals_for_best_seed: List[Tuple[float, float]] = []

        self.num_seeds = len(self.seeds_tried)
        self.seeds_from_outside = True

        top_level_any_success: bool = False

        for seed in seeds:
            seed = int(seed)

            backbone.load_state_dict(base_state)
            active_structs = self._collect_active_structures(backbone)
            num_active: int = len(active_structs)
            if num_active == 0:
                print("[SP-RAND-INT] Keine aktiven Strukturen im Base-Status.")
                continue

            effective_top_intervals = min(num_intervals, num_active)
            if effective_top_intervals <= 0:
                print("[SP-RAND-INT] Keine sinnvollen Top-Level-Intervalle möglich (0 Strukturen?).")
                continue

            top_width_pct = 100.0 / float(effective_top_intervals)
            self.interval_width_start_pct = float(top_width_pct)

            attempts_remaining = getattr(self, "attempts_remaining", None)
            if attempts_remaining is not None:
                print(
                    f"[SP-RAND-INT] Versuche Seed={seed} "
                    f"(Versuche übrig={int(attempts_remaining)} "
                    f"für Breite {top_width_pct:.3f}%)"
                )
            else:
                print(
                    f"[SP-RAND-INT] Versuche Seed={seed} "
                    f"(Breite {top_width_pct:.3f}%)"
                )

            backbone.load_state_dict(base_state)
            active_structs = self._collect_active_structures(backbone)
            num_active: int = len(active_structs)
            if num_active == 0:
                print("[SP-RAND-INT] Keine aktiven Strukturen im Base-Status.")
                continue

            gen = torch.Generator()
            gen.manual_seed(seed)
            perm = torch.randperm(num_active, generator=gen)

            accepted_global = torch.zeros(num_active, dtype=torch.bool)
            accepted_intervals_for_seed: List[Tuple[float, float]] = []

            effective_top_intervals = min(num_intervals, num_active)
            if effective_top_intervals <= 0:
                print("[SP-RAND-INT] Keine sinnvollen Top-Level-Intervalle möglich (0 Strukturen?).")
                continue

            top_width_pct = 100.0 / float(effective_top_intervals)
            self.interval_width_start_pct = float(top_width_pct)

            last_good_state_for_seed: dict = base_state
            last_good_Q_for_seed: float = Q0
            last_good_t_for_seed: float = t0
            last_good_pct_for_seed: float = 0.0
            last_good_nonzero_for_seed: int = nonzero0
            last_good_width_for_seed: float = float(top_width_pct)

            top_level_success_for_this_seed: bool = False

            def explore_range(
                start_pct: float,
                end_pct: float,
                width_pct: float,
                depth: int,
            ) -> None:
                nonlocal accepted_global
                nonlocal accepted_intervals_for_seed
                nonlocal last_good_state_for_seed
                nonlocal last_good_Q_for_seed
                nonlocal last_good_t_for_seed
                nonlocal last_good_pct_for_seed
                nonlocal last_good_nonzero_for_seed
                nonlocal last_good_width_for_seed
                nonlocal top_level_success_for_this_seed
                nonlocal top_level_any_success

                if width_pct <= 0.0:
                    return

                print(
                    f"[SP-RAND-INT] Tiefe={depth}, Bereich=[{start_pct:.3f}%,{end_pct:.3f}%], "
                    f"Breite={width_pct:.3f}%"
                )

                intervals_stats: List[Dict[str, float]] = []

                current_start = start_pct
                eps = 1e-9

                while current_start < end_pct - eps:
                    current_end = current_start + width_pct
                    if current_end > end_pct:
                        current_end = end_pct

                    k_start: int = int(num_active * (current_start / 100.0))
                    k_end: int = int(num_active * (current_end / 100.0))
                    k_start = max(0, min(num_active, k_start))
                    k_end = max(0, min(num_active, k_end))

                    if k_end <= k_start:
                        current_start = current_end
                        continue

                    chosen_indices = perm[k_start:k_end]
                    k_structs = int(chosen_indices.numel())
                    if k_structs <= 0:
                        current_start = current_end
                        continue

                    if k_structs > 1:
                        self.last_had_multi_candidate = True

                    candidate_mask_global = accepted_global.clone()
                    candidate_mask_global[chosen_indices] = True

                    candidate_zero_indices: torch.Tensor = candidate_mask_global.nonzero(
                        as_tuple=False
                    ).view(-1)
                    if candidate_zero_indices.numel() <= 0:
                        current_start = current_end
                        continue

                    backbone.load_state_dict(base_state)
                    _ = StructuredPruner.sp_apply_pruning_by_row_indices(
                        structures=active_structs,
                        indices=candidate_zero_indices,
                        bake=True,
                    )

                    Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
                    nonzero = PrunerUtils.count_nonzero_params(backbone)
                    self.history.append((current_end, Qn, nonzero))

                    modules_now = self._collect_structured_modules(backbone)
                    active_structs_now = 0
                    for m_now in modules_now:
                        active_structs_now += self._remaining_active_outputs_for_module(m_now)

                    cumulative_pruned_structs = total_structs - active_structs_now
                    if total_structs > 0:
                        cumulative_pruned_pct = 100.0 * cumulative_pruned_structs / total_structs
                    else:
                        cumulative_pruned_pct = 0.0

                    print(
                        f"[SP-RAND-INT] [{current_start:.1f}%,{current_end:.1f}%] "
                        f"{k_structs} structures | Q={Qn:.4f} | t={dt:.3f}s | "
                        f"active_structures={active_structs_now} | "
                        f"cumulative pruned={cumulative_pruned_structs} "
                        f"({cumulative_pruned_pct:.2f}% of active_structures_start)"
                    )

                    intervals_stats.append(
                        {
                            "start": float(current_start),
                            "end": float(current_end),
                            "Q": float(Qn),
                            "nonzero": float(nonzero),
                        }
                    )

                    if Qn >= qt_abs:
                        accepted_global = candidate_mask_global
                        accepted_intervals_for_seed.append(
                            (float(current_start), float(current_end))
                        )
                        last_good_state_for_seed = PrunerUtils.snapshot_state_dict(backbone)
                        last_good_Q_for_seed = Qn
                        last_good_t_for_seed = dt
                        last_good_pct_for_seed = current_end
                        last_good_nonzero_for_seed = nonzero
                        last_good_width_for_seed = width_pct

                        if depth == 0:
                            top_level_success_for_this_seed = True
                            top_level_any_success = True

                    current_start = current_end

                if depth >= max_depth:
                    return
                if not intervals_stats:
                    return
                if len(accepted_intervals_for_seed) >= min_intervals:
                    return

                candidates = [d for d in intervals_stats if d["Q"] < qt_abs]
                if not candidates:
                    return

                intervals_stats_sorted = sorted(
                    candidates, key=lambda d: d["Q"], reverse=True
                )

                for info in intervals_stats_sorted:
                    if len(accepted_intervals_for_seed) >= min_intervals:
                        break

                    child_start = info["start"]
                    child_end = info["end"]

                    k_start_child: int = int(num_active * (child_start / 100.0))
                    k_end_child: int = int(num_active * (child_end / 100.0))
                    k_start_child = max(0, min(num_active, k_start_child))
                    k_end_child = max(0, min(num_active, k_end_child))
                    n_struct_child: int = max(0, k_end_child - k_start_child)

                    if n_struct_child <= 1:
                        continue

                    max_subintervals = min(10, n_struct_child)
                    if max_subintervals <= 0:
                        continue

                    child_width = (child_end - child_start) / float(max_subintervals)
                    if child_width <= 0.0:
                        continue

                    explore_range(
                        start_pct=child_start,
                        end_pct=child_end,
                        width_pct=child_width,
                        depth=depth + 1,
                    )

            explore_range(
                start_pct=0.0,
                end_pct=100.0,
                width_pct=float(top_width_pct),
                depth=0,
            )

            if accepted_intervals_for_seed:
                any_seed_worked = True

                best_state = last_good_state_for_seed
                best_Q = last_good_Q_for_seed
                best_t = last_good_t_for_seed
                best_pct = last_good_pct_for_seed
                best_seed = seed
                best_nonzero = last_good_nonzero_for_seed
                best_width_pct = last_good_width_for_seed
                accepted_intervals_for_best_seed = accepted_intervals_for_seed

                print(
                    f"[SP-RAND-INT] Seed={seed} liefert finalen Kandidaten: "
                    f"max_interval_end={best_pct:.3f}%, Q={best_Q:.4f}, "
                    f"nonzero={best_nonzero}. "
                    f"Weitere Seeds werden nicht mehr getestet."
                )

                break
            else:
                print(
                    f"[SP-RAND-INT] Seed={seed} hat keine Intervalle mit Q >= QT_abs "
                    f"(auch nach Verfeinerung) geliefert."
                )

        backbone.load_state_dict(best_state)

        nonzero_final: int = PrunerUtils.count_nonzero_params(backbone)
        self.last_state = best_state
        self.last_Q = best_Q
        self.last_t = best_t
        self.last_nonzero = nonzero_final

        modules_final = self._collect_structured_modules(backbone)
        total_structs_after: int = 0
        for m in modules_final:
            total_structs_after += self._remaining_active_outputs_for_module(m)
        self.total_structures_after = total_structs_after

        pruned_structs: int = total_structs - total_structs_after
        self.pruned_structs = pruned_structs

        if total_structs > 0:
            self.pct_pruned_structs = 100.0 * pruned_structs / total_structs
        else:
            self.pct_pruned_structs = 0.0

        if total_params_before > 0:
            self.pct_pruned_total = 100.0 * (nonzero0 - nonzero_final) / total_params_before
        else:
            self.pct_pruned_total = 0.0

        if not any_seed_worked:
            print(
                "[SP-RAND-INT] Kein Seed konnte ein Intervall-Set mit Q >= QT_abs erreichen "
                "- auch nach rekursiver Verfeinerung. Basiszustand bleibt erhalten."
            )

        print(
            f"[SP-RAND-INT] Geprunte Strukturen={pruned_structs} von {total_structs} "
            f"({self.pct_pruned_structs:.2f}% der Strukturen; "
            f"{self.pct_pruned_total:.2f}% der Gesamt-Parameter nach Nonzero-Zählung)"
        )

        step_tag: str = f"SP-RAND-INT(width≈{best_width_pct:.3f}%, seed={best_seed})"
        self.last_label = step_tag
        self.interval_width_final_pct = float(best_width_pct)
        self.best_seed = best_seed
        self.accepted_intervals = accepted_intervals_for_best_seed if any_seed_worked else []

        self.last_top_level_success = bool(top_level_any_success)


    def apply_intervals_from_runner(
        self,
        ctx: TabPFNContext,
        metric: str,
        average: str,
        *,
        seed: int,
        interval_strings: Sequence[str],
    ) -> None:
        self._reset_last_run()
        self.last_had_multi_candidate = False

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
        self.history.append((0.0, Q0, nonzero0))

        print(
            f"[SP-RAND-INT/REPLAY] Q0={Q0:.4f} | "
            f"t={t0:.3f}s | nonzero={nonzero0} | "
            f"active_structures={total_structs}"
        )

        if total_structs == 0:
            print("[SP-RAND-INT/REPLAY] Keine aktiven Strukturen im Ausgangszustand.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "SP-RAND-INT/REPLAY(width≈0.0%, base)"

            self.total_structures_after = total_structs
            self.pruned_structs = 0
            self.pct_pruned_structs = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = None
            self.seeds_tried = []
            self.accepted_intervals = []
            self.last_top_level_success = False
            return

        parsed_intervals: List[Tuple[float, float]] = []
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
            parsed_intervals.append((start, end))

        if not parsed_intervals:
            print("[SP-RAND-INT/REPLAY] Keine gültigen Intervalle im Runner angegeben.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "SP-RAND-INT/REPLAY(no-intervals)"

            self.total_structures_after = total_structs
            self.pruned_structs = 0
            self.pct_pruned_structs = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = int(seed)
            self.seeds_tried = [int(seed)]
            self.accepted_intervals = []
            self.last_top_level_success = False
            return

        backbone.load_state_dict(base_state)
        active_structs = self._collect_active_structures(backbone)
        num_active: int = len(active_structs)
        if num_active == 0:
            print("[SP-RAND-INT/REPLAY] Keine aktiven Strukturen im Base-Status.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "SP-RAND-INT/REPLAY(no-active-structs)"

            self.total_structures_after = total_structs
            self.pruned_structs = 0
            self.pct_pruned_structs = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = int(seed)
            self.seeds_tried = [int(seed)]
            self.accepted_intervals = []
            self.last_top_level_success = False
            return

        gen = torch.Generator()
        gen.manual_seed(int(seed))
        perm = torch.randperm(num_active, generator=gen)

        accepted_global = torch.zeros(num_active, dtype=torch.bool)

        used_intervals: List[Tuple[float, float, int]] = []

        for (start_pct, end_pct) in parsed_intervals:
            k_start: int = int(num_active * (start_pct / 100.0))
            k_end: int = int(num_active * (end_pct / 100.0))
            k_start = max(0, min(num_active, k_start))
            k_end = max(0, min(num_active, k_end))

            if k_end <= k_start:
                continue

            idx_interval = perm[k_start:k_end]
            if idx_interval.numel() <= 0:
                continue

            newly_selected = idx_interval[~accepted_global[idx_interval]]
            if newly_selected.numel() == 0:
                continue

            accepted_global[newly_selected] = True
            used_intervals.append((start_pct, end_pct, int(newly_selected.numel())))

        zero_indices: torch.Tensor = accepted_global.nonzero(as_tuple=False).view(-1)
        if zero_indices.numel() == 0:
            print("[SP-RAND-INT/REPLAY] Intervalle ergeben keine zu prunenden Strukturen.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "SP-RAND-INT/REPLAY(empty-selection)"

            self.total_structures_after = total_structs
            self.pruned_structs = 0
            self.pct_pruned_structs = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = int(seed)
            self.seeds_tried = [int(seed)]
            self.accepted_intervals = parsed_intervals
            self.last_top_level_success = True
            return
        
        if used_intervals:
            print("[SP-RAND-INT/REPLAY] Verwendete Intervalle:")
            for (s_pct, e_pct, cnt) in used_intervals:
                print(
                    f"[SP-RAND-INT/REPLAY]   [{s_pct:.1f}%,{e_pct:.1f}%] "
                    f"-> {cnt} Strukturen"
                )

        backbone.load_state_dict(base_state)
        _ = self._zero_structures(active_structs, zero_indices)

        Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero = PrunerUtils.count_nonzero_params(backbone)
        last_pct = parsed_intervals[-1][1] if parsed_intervals else 0.0
        self.history.append((float(last_pct), Qn, nonzero))

        modules_final = self._collect_structured_modules(backbone)
        total_structs_after: int = 0
        for m in modules_final:
            total_structs_after += self._remaining_active_outputs_for_module(m)
        self.total_structures_after = total_structs_after

        pruned_structs: int = total_structs - total_structs_after
        self.pruned_structs = pruned_structs

        if total_structs > 0:
            self.pct_pruned_structs = 100.0 * pruned_structs / total_structs
        else:
            self.pct_pruned_structs = 0.0

        total_params_before: int = sum(p.numel() for p in backbone.parameters())
        if total_params_before > 0:
            self.pct_pruned_total = 100.0 * (nonzero0 - nonzero) / total_params_before
        else:
            self.pct_pruned_total = 0.0

        print(
            f"[SP-RAND-INT/REPLAY] Geprunte Strukturen={pruned_structs} von {total_structs} "
            f"({self.pct_pruned_structs:.2f}% der Strukturen; "
            f"{self.pct_pruned_total:.2f}% der Gesamt-Parameter nach Nonzero-Zählung)"
        )

        self.last_state = PrunerUtils.snapshot_state_dict(backbone)
        self.last_Q = Qn
        self.last_t = dt
        self.last_nonzero = nonzero

        self.last_label = f"SP-RAND-INT/REPLAY(seed={int(seed)})"
        self.best_seed = int(seed)
        self.seeds_tried = [int(seed)]
        self.accepted_intervals = [(s, e) for (s, e, _cnt) in used_intervals]
        self.interval_width_start_pct = None
        self.interval_width_final_pct = None
        self.last_top_level_success = True


    def to_runner_step_dict(self, step_index: int) -> Dict[str, Any]:
        interval_strings = [
            f"[{format(start, '.15g')},{format(end, '.15g')}]"
            for (start, end) in self.accepted_intervals
        ]

        return {
            "step": step_index,
            "kind": "sp",
            "mode": "sp_rand_intervals",
            "seed": self.best_seed,
            "intervals": interval_strings,
        }
