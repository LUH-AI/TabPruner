from __future__ import annotations

from typing import List, Tuple, Dict, Any, Optional, Sequence, TYPE_CHECKING

import torch
import torch.nn as nn

from pruner_utils import PrunerUtils
from tabpfn_runtime import TabPFNContext
from enums import UPMode

if TYPE_CHECKING:
    from tabpfn import TabPFNClassifier


class UnstructuredPruner:

    def __init__(self, verbose: bool = True) -> None:
        self.verbose: bool = verbose

        self.last_run_mode: Optional[UPMode] = None
        self.last_state: Optional[dict] = None
        self.last_Q: Optional[float] = None
        self.last_t: Optional[float] = None
        self.last_nonzero: Optional[int] = None
        self.last_label: Optional[str] = None

        self.history: List[Tuple[float, float, int]] = []
        self.prunable_before: Optional[int] = None
        self.prunable_after: Optional[int] = None
        self.pruned_prunable: Optional[int] = None
        self.pct_pruned_prunable: Optional[float] = None
        self.pct_pruned_total: Optional[float] = None

        self.step_pct: Optional[float] = None
        self.max_steps: Optional[int] = None
        self.effective_steps: Optional[int] = None

        self.best_seed: Optional[int] = None
        self.seeds_tried: List[int] = []
        self.candidate_pcts: List[float] = []
        self.best_pct: Optional[float] = None

        self.interval_width_start_pct: Optional[float] = None
        self.interval_width_final_pct: Optional[float] = None

        self.accepted_intervals: List[Tuple[float, float]] = []

    def _reset_last_run(self) -> None:
        self.last_run_mode = None
        self.last_state = None
        self.last_Q = None
        self.last_t = None
        self.last_nonzero = None
        self.last_label = None

        self.history = []
        self.prunable_before = None
        self.prunable_after = None
        self.pruned_prunable = None
        self.pct_pruned_prunable = None
        self.pct_pruned_total = None

        self.step_pct = None
        self.max_steps = None
        self.effective_steps = None

        self.best_seed = None
        self.seeds_tried = []
        self.candidate_pcts = []
        self.best_pct = None

        self.interval_width_start_pct = None
        self.interval_width_final_pct = None
        self.accepted_intervals = []

    def _last_mode_str(self) -> Optional[str]:
        if self.last_run_mode is None:
            return None
        if self.last_run_mode == UPMode.L1:
            return "l1"
        if self.last_run_mode == UPMode.RANDOM_FIXED:
            return "random_fixed"
        if self.last_run_mode == UPMode.RANDOM_INTERVALS:
            return "random_intervals"
        return None


    def to_runner_step_dict(self, step_index: int) -> Dict[str, Any]:
        mode = self._last_mode_str() or "unknown"

        seed: Optional[int] = self.best_seed
        intervals: List[str] = []

        if mode == "random_intervals":
            intervals = [
                f"{int(start)}-{int(end)}"
                for (start, end) in self.accepted_intervals
            ]
        elif mode == "random_fixed":
            if self.best_pct is not None:
                intervals = [f"0-{self.best_pct:.3f}"]
        elif mode == "l1":
            seed = None
            intervals = []

        return {
            "step": step_index,
            "kind": "up",
            "mode": mode,
            "seed": seed,
            "intervals": intervals,
        }

    def prune_l1(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
        *,
        step_pct: float,
        max_steps: int,
    ) -> None:
        self._reset_last_run()
        self.last_run_mode = UPMode.L1
        self.step_pct = float(step_pct)
        self.max_steps = int(max_steps)

        clf: "TabPFNClassifier" = ctx.clf
        backbone: nn.Module = PrunerUtils.find_backbone_in_classifier(clf)
        base_state: dict = PrunerUtils.snapshot_state_dict(backbone)

        total_params_before: int = sum(p.numel() for p in backbone.parameters())
        params_to_prune_init: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        prunable_before: int = PrunerUtils.remaining_active_weights(params_to_prune_init)
        self.prunable_before = prunable_before

        Q0, t0 = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero0: int = PrunerUtils.count_nonzero_params(backbone)
        self.history.append((0.0, Q0, nonzero0))

        if self.verbose:
            print(
                f"[UP-REL|L1] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | "
                f"t={t0:.3f}s | nonzero={nonzero0} | "
                f"prunable_nonzero={prunable_before}"
            )

        best_Q: float = Q0
        best_t: float = t0
        best_step_label: float = 0.0

        step_idx: int = 1
        last_good_state: dict = base_state

        while step_idx <= max_steps:
            params_to_prune: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
            remaining: int = PrunerUtils.remaining_active_weights(params_to_prune)
            if remaining <= 0:
                if self.verbose:
                    print("[UP-REL|L1] keine restlichen Gewichte mehr.")
                break

            frac: float = max(0.0, min(1.0, step_pct / 100.0))
            k: int = int(remaining * frac)
            if k <= 0:
                k = 1

            removed: int = PrunerUtils.get_weights_by_size(backbone, params_to_prune, k)
            if removed < 1:
                if self.verbose:
                    print(
                        f"[UP-REL|L1] Schritt {step_idx} "
                        f"({step_pct:.1f}% vom Rest): keine zusätzlichen Gewichte"
                    )
                break

            Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
            nonzero: int = PrunerUtils.count_nonzero_params(backbone)
            label_pct: float = step_idx * step_pct
            self.history.append((label_pct, Qn, nonzero))

            if self.verbose:
                print(
                    f"[UP-REL|L1] Schritt {step_idx} "
                    f"(+= {step_pct:.1f}% Rest) -> Q={Qn:.4f} | t={dt:.3f}s | nonzero={nonzero}"
                )

            if Qn >= qt_abs:
                best_Q = Qn
                best_t = dt
                best_step_label = label_pct
                last_good_state = PrunerUtils.snapshot_state_dict(backbone)
                step_idx += 1
                continue
            else:
                if self.verbose:
                    print(f"[UP-REL|L1] Überlauf bei Schritt {step_idx} -> Rollback")
                backbone.load_state_dict(last_good_state)
                break

        backbone.load_state_dict(last_good_state)

        nonzero_final: int = PrunerUtils.count_nonzero_params(backbone)
        self.last_state = last_good_state
        self.last_Q = best_Q
        self.last_t = best_t
        self.last_nonzero = nonzero_final

        params_to_prune_final: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        prunable_after: int = PrunerUtils.remaining_active_weights(params_to_prune_final)
        self.prunable_after = prunable_after

        pruned_prunable: int = prunable_before - prunable_after
        self.pruned_prunable = pruned_prunable

        if prunable_before > 0:
            self.pct_pruned_prunable = 100.0 * pruned_prunable / prunable_before
        else:
            self.pct_pruned_prunable = 0.0

        if total_params_before > 0:
            self.pct_pruned_total = 100.0 * pruned_prunable / total_params_before
        else:
            self.pct_pruned_total = 0.0

        if self.verbose:
            print(
                f"[UP-REL|L1] Zwischenstand: geprunte prunable-Parameter="
                f"{pruned_prunable} von {prunable_before} "
                f"({self.pct_pruned_prunable:.2f}% der prunebaren, "
                f"{self.pct_pruned_total:.2f}% aller Parameter)"
            )

        effective_steps = int(best_step_label / step_pct) if step_pct > 0 else 0
        self.effective_steps = effective_steps

        step_tag: str = (
            f"UP-L1({step_pct:.0f}% vom Rest ×≈{effective_steps:.0f})"
            if step_pct > 0
            else "UP-L1"
        )
        self.last_label = step_tag

        self.best_seed = None
        self.seeds_tried = []
        self.candidate_pcts = []
        self.best_pct = None
        self.interval_width_start_pct = None
        self.interval_width_final_pct = None
        self.accepted_intervals = []

    def prune_random_fixed(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
        seeds: Sequence[int],
        candidate_pcts: Sequence[float],
    ) -> None:
        self._reset_last_run()
        self.last_run_mode = UPMode.RANDOM_FIXED

        if not seeds:
            raise ValueError("Random-Pruning erfordert eine nicht-leere Liste von Seeds.")

        self.seeds_tried = [int(s) for s in seeds]
        self.candidate_pcts = [float(p) for p in candidate_pcts]

        clf = ctx.clf
        backbone: nn.Module = PrunerUtils.find_backbone_in_classifier(clf)
        base_state: dict = PrunerUtils.snapshot_state_dict(backbone)

        total_params_before: int = sum(p.numel() for p in backbone.parameters())
        params_to_prune_init: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        prunable_before: int = PrunerUtils.remaining_active_weights(params_to_prune_init)
        self.prunable_before = prunable_before

        Q0, t0 = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero0: int = PrunerUtils.count_nonzero_params(backbone)
        self.history.append((0.0, Q0, nonzero0))

        if self.verbose:
            print(
                f"[UP-RAND] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | "
                f"t={t0:.3f}s | nonzero={nonzero0} | "
                f"prunable_nonzero={prunable_before}"
            )

        best_state: dict = base_state
        best_Q: float = Q0
        best_t: float = t0
        best_pct: float = 0.0
        best_seed: Optional[int] = None
        best_nonzero: int = nonzero0

        any_seed_worked = False

        for seed in seeds:
            if any_seed_worked:
                break

            if self.verbose:
                print(f"[UP-RAND] Versuche Seed={seed}")

            seed_best_state: Optional[dict] = None
            seed_best_Q: float = float("-inf")
            seed_best_t: float = 0.0
            seed_best_pct: float = 0.0
            seed_best_nonzero: int = float("inf")

            for pct in candidate_pcts:
                backbone.load_state_dict(base_state)
                params_to_prune = PrunerUtils.collect_prunable_params(backbone)
                remaining: int = PrunerUtils.remaining_active_weights(params_to_prune)
                if remaining <= 0:
                    if self.verbose:
                        print("[UP-RAND] keine restlichen Gewichte mehr.")
                    break

                frac: float = max(0.0, min(1.0, pct / 100.0))
                k: int = int(remaining * frac)
                if k <= 0:
                    continue

                removed: int = PrunerUtils.get_weights_by_seed(
                    backbone, params_to_prune, k, int(seed)
                )
                if removed < 1:
                    continue

                Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
                nonzero: int = PrunerUtils.count_nonzero_params(backbone)
                self.history.append((float(pct), Qn, nonzero))

                if self.verbose:
                    prunable_now: int = PrunerUtils.remaining_active_weights(
                        PrunerUtils.collect_prunable_params(backbone)
                    )
                    print(
                        f"[UP-RAND] Seed={seed}, pct={pct:.3f}% "
                        f"-> Q={Qn:.4f} | t={dt:.3f}s | "
                        f"prunable nonzero={prunable_now} | absolute nonzero={nonzero}"
                    )

                if Qn >= qt_abs:
                    better_for_seed = False
                    if nonzero < seed_best_nonzero:
                        better_for_seed = True
                    elif nonzero == seed_best_nonzero and Qn > seed_best_Q:
                        better_for_seed = True

                    if better_for_seed:
                        seed_best_state = PrunerUtils.snapshot_state_dict(backbone)
                        seed_best_Q = Qn
                        seed_best_t = dt
                        seed_best_pct = float(pct)
                        seed_best_nonzero = nonzero

            if seed_best_state is not None:
                any_seed_worked = True

                best_state = seed_best_state
                best_Q = seed_best_Q
                best_t = seed_best_t
                best_pct = seed_best_pct
                best_seed = int(seed)
                best_nonzero = seed_best_nonzero

                if self.verbose:
                    print(
                        f"[UP-RAND] Seed={seed} liefert besten Kandidaten: "
                        f"pct={best_pct:.3f}%, Q={best_Q:.4f}, nonzero={best_nonzero}. "
                        f"Weitere Seeds werden nicht mehr getestet."
                    )
            else:
                if self.verbose:
                    print(
                        f"[UP-RAND] Seed={seed} hat keinen pct mit Q >= QT_abs gefunden."
                    )

        backbone.load_state_dict(best_state)

        nonzero_final: int = PrunerUtils.count_nonzero_params(backbone)
        self.last_state = best_state
        self.last_Q = best_Q
        self.last_t = best_t
        self.last_nonzero = nonzero_final

        params_to_prune_final: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        prunable_after: int = PrunerUtils.remaining_active_weights(params_to_prune_final)
        self.prunable_after = prunable_after

        pruned_prunable: int = prunable_before - prunable_after
        self.pruned_prunable = pruned_prunable

        if prunable_before > 0:
            self.pct_pruned_prunable = 100.0 * pruned_prunable / prunable_before
        else:
            self.pct_pruned_prunable = 0.0

        if total_params_before > 0:
            self.pct_pruned_total = 100.0 * pruned_prunable / total_params_before
        else:
            self.pct_pruned_total = 0.0

        if not any_seed_worked and self.verbose:
            print(
                "[UP-RAND] Kein Seed konnte irgendeinen pct mit Q >= QT_abs erreichen. "
                "Basiszustand bleibt erhalten."
            )

        if self.verbose:
            print(
                f"[UP-RAND] Zwischenstand: geprunte prunable-Parameter="
                f"{pruned_prunable} von {prunable_before} "
                f"({self.pct_pruned_prunable:.2f}% der prunebaren, "
                f"{self.pct_pruned_total:.2f}% aller Parameter)"
            )

        step_tag: str = f"UP-RAND(p≈{best_pct:.3f}%, seed={best_seed})"
        self.last_label = step_tag
        self.best_seed = best_seed
        self.best_pct = best_pct

        self.interval_width_start_pct = None
        self.interval_width_final_pct = None
        self.accepted_intervals = []

    def prune_random_intervals(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
        seeds: Sequence[int],
        step_pct: float,
    ) -> None:
        self._reset_last_run()
        self.last_run_mode = UPMode.RANDOM_INTERVALS
        self.interval_width_start_pct = float(step_pct)

        if not seeds:
            raise ValueError("Random-Pruning erfordert eine nicht-leere Liste von Seeds.")

        if step_pct <= 0.0 or step_pct > 100.0:
            raise ValueError("step_pct muss im Bereich (0, 100] liegen.")

        clf = ctx.clf
        backbone: nn.Module = PrunerUtils.find_backbone_in_classifier(clf)
        base_state: dict = PrunerUtils.snapshot_state_dict(backbone)

        total_params_before: int = sum(p.numel() for p in backbone.parameters())
        params_to_prune_init: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        prunable_before: int = PrunerUtils.remaining_active_weights(params_to_prune_init)
        self.prunable_before = prunable_before

        Q0, t0 = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero0: int = PrunerUtils.count_nonzero_params(backbone)
        self.history.append((0.0, Q0, nonzero0))

        if self.verbose:
            print(
                f"[UP-RAND-INT] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | "
                f"t={t0:.3f}s | nonzero={nonzero0} | "
                f"prunable_nonzero={prunable_before}"
            )

        best_state: dict = base_state
        best_Q: float = Q0
        best_t: float = t0
        best_pct: float = 0.0
        best_seed: Optional[int] = None
        best_nonzero: int = nonzero0

        any_seed_worked = False

        interval_width_pct: float = float(step_pct)
        width_halved: bool = False

        seed_idx: int = 0
        num_seeds: int = len(seeds)

        accepted_intervals_for_best_seed: List[Tuple[float, float]] = []
        self.seeds_tried = [int(s) for s in seeds]

        while seed_idx < num_seeds and not any_seed_worked:
            num_intervals: int = int(round(100.0 / interval_width_pct))
            if self.verbose:
                print(
                    f"[UP-RAND-INT] Starte Durchgang mit Intervalbreite "
                    f"{interval_width_pct:.3f}% "
                )

            seeds_used_this_width: int = 0

            while seed_idx < num_seeds and seeds_used_this_width < 5 and not any_seed_worked:
                seed = int(seeds[seed_idx])
                seed_idx += 1
                seeds_used_this_width += 1

                if self.verbose:
                    print(f"[UP-RAND-INT] Versuche Seed={seed}")

                backbone.load_state_dict(base_state)
                params_to_prune_base = PrunerUtils.collect_prunable_params(backbone)

                total_elems: int = 0
                numels_per_param: List[int] = []
                for module, name in params_to_prune_base:
                    weight: torch.Tensor = getattr(module, name)
                    n_elements: int = weight.numel()
                    numels_per_param.append(n_elements)
                    total_elems += n_elements

                if total_elems == 0:
                    if self.verbose:
                        print("[UP-RAND-INT] keine prunebaren Gewichte im Base-Status.")
                    break

                active_bool = torch.zeros(total_elems, dtype=torch.bool)
                offset = 0
                for (module, name), n_elements in zip(params_to_prune_base, numels_per_param):
                    weight = getattr(module, name).detach()
                    active_local: torch.Tensor = (weight != 0).view(-1).cpu()
                    active_bool[offset: offset + n_elements] = active_local
                    offset += n_elements

                active_indices: torch.Tensor = active_bool.nonzero(as_tuple=False).view(-1)
                num_active: int = int(active_indices.numel())
                if num_active == 0:
                    if self.verbose:
                        print("[UP-RAND-INT] keine aktiven prunebaren Gewichte im Base-Status.")
                    break

                gen = torch.Generator()
                gen.manual_seed(seed)
                perm = active_indices[torch.randperm(num_active, generator=gen)]

                accepted_global = torch.zeros(total_elems, dtype=torch.bool)
                accepted_intervals_for_seed: List[Tuple[float, float]] = []

                last_good_state_for_seed: dict = base_state
                last_good_Q_for_seed: float = Q0
                last_good_t_for_seed: float = t0
                last_good_pct_for_seed: float = 0.0
                last_good_nonzero_for_seed: int = nonzero0

                for interval_idx in range(1, num_intervals + 1):
                    end_pct: float = interval_width_pct * interval_idx
                    if end_pct > 100.0:
                        end_pct = 100.0
                    start_pct: float = max(0.0, end_pct - interval_width_pct)

                    if end_pct <= 0.0 or start_pct >= 100.0:
                        continue

                    k_start: int = int(num_active * (start_pct / 100.0))
                    k_end: int = int(num_active * (end_pct / 100.0))
                    k_start = max(0, min(num_active, k_start))
                    k_end = max(0, min(num_active, k_end))

                    if k_end <= k_start:
                        continue

                    chosen_global: torch.Tensor = perm[k_start:k_end]
                    k_interval: int = int(chosen_global.numel())
                    if k_interval <= 0:
                        continue

                    candidate_mask_global = accepted_global.clone()
                    candidate_mask_global[chosen_global] = True

                    backbone.load_state_dict(base_state)
                    offset = 0
                    with torch.no_grad():
                        for (module, name), n_elements in zip(params_to_prune_base, numels_per_param):
                            weight = getattr(module, name)
                            end = offset + n_elements

                            slice_mask: torch.Tensor = candidate_mask_global[offset:end]
                            if slice_mask.any():
                                idx_local: torch.Tensor = slice_mask.nonzero(as_tuple=False).view(-1)
                                weight_flat: torch.Tensor = weight.data.view(-1)
                                idx_local_device: torch.Tensor = idx_local.to(weight_flat.device)
                                weight_flat[idx_local_device] = 0.0

                            offset = end

                    Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
                    nonzero: int = PrunerUtils.count_nonzero_params(backbone)
                    self.history.append((end_pct, Qn, nonzero))

                    if self.verbose:
                        prunable_now: int = PrunerUtils.remaining_active_weights(
                            PrunerUtils.collect_prunable_params(backbone)
                        )
                        print(
                            f"[UP-RAND-INT] [{start_pct:.1f}%,{end_pct:.1f}%] "
                            f"{k_interval} weights | Q={Qn:.4f} | t={dt:.3f}s | "
                            f"remaining prunable nonzero={prunable_now}"
                        )

                    if Qn >= qt_abs:
                        accepted_global = candidate_mask_global
                        accepted_intervals_for_seed.append((float(start_pct), float(end_pct)))
                        last_good_state_for_seed = PrunerUtils.snapshot_state_dict(backbone)
                        last_good_Q_for_seed = Qn
                        last_good_t_for_seed = dt
                        last_good_pct_for_seed = end_pct
                        last_good_nonzero_for_seed = nonzero

                if accepted_global.any():
                    any_seed_worked = True

                    best_state = last_good_state_for_seed
                    best_Q = last_good_Q_for_seed
                    best_t = last_good_t_for_seed
                    best_pct = last_good_pct_for_seed
                    best_seed = seed
                    best_nonzero = last_good_nonzero_for_seed
                    accepted_intervals_for_best_seed = accepted_intervals_for_seed

                    if self.verbose:
                        print(
                            f"[UP-RAND-INT] Seed={seed} liefert finalen Kandidaten: "
                            f"max_interval_end={best_pct:.3f}%, Q={best_Q:.4f}, "
                            f"nonzero={best_nonzero}. "
                            f"Weitere Seeds werden nicht mehr getestet."
                        )
                else:
                    if self.verbose:
                        print(
                            f"[UP-RAND-INT] Seed={seed} hat keine Intervalle mit Q >= QT_abs geliefert."
                        )

            if any_seed_worked:
                break

            if width_halved or seed_idx >= num_seeds:
                break

            new_width = interval_width_pct * 0.5
            if new_width <= 0.0:
                break

            if self.verbose:
                print(
                    f"[UP-RAND-INT] Keine gültigen Seeds mit Intervalbreite "
                    f"{interval_width_pct:.3f}%. Halbiere auf {new_width:.3f}% "
                    f"und teste weitere Seeds (max. 5)."
                )

            interval_width_pct = new_width
            width_halved = True

        backbone.load_state_dict(best_state)

        nonzero_final: int = PrunerUtils.count_nonzero_params(backbone)
        self.last_state = best_state
        self.last_Q = best_Q
        self.last_t = best_t
        self.last_nonzero = nonzero_final

        params_to_prune_final: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        prunable_after: int = PrunerUtils.remaining_active_weights(params_to_prune_final)
        self.prunable_after = prunable_after

        pruned_prunable: int = prunable_before - prunable_after
        self.pruned_prunable = pruned_prunable

        if prunable_before > 0:
            self.pct_pruned_prunable = 100.0 * pruned_prunable / prunable_before
        else:
            self.pct_pruned_prunable = 0.0

        if total_params_before > 0:
            self.pct_pruned_total = 100.0 * pruned_prunable / total_params_before
        else:
            self.pct_pruned_total = 0.0

        if not any_seed_worked and self.verbose:
            print(
                "[UP-RAND-INT] Kein Seed konnte ein Intervall-Set mit Q >= QT_abs erreichen. "
                "Basiszustand bleibt erhalten."
            )

        if self.verbose:
            print(
                f"[UP-RAND-INT] Zwischenstand: geprunte prunable-Parameter="
                f"{pruned_prunable} von {prunable_before} "
                f"({self.pct_pruned_prunable:.2f}% der prunebaren, "
                f"{self.pct_pruned_total:.2f}% aller Parameter)"
            )

        step_tag: str = f"UP-RAND-INT(width≈{interval_width_pct:.3f}%, seed={best_seed})"
        self.last_label = step_tag
        self.interval_width_final_pct = float(interval_width_pct)
        self.best_seed = best_seed
        self.best_pct = best_pct
        self.accepted_intervals = accepted_intervals_for_best_seed
