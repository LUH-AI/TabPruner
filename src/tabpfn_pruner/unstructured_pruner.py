from __future__ import annotations

from typing import List, Tuple, Dict, Any, Optional, Sequence, TYPE_CHECKING

import torch
import torch.nn as nn

from pruner_utils import PrunerUtils, TabPFNContext
import torch.nn.utils.prune as prune
from enums import UPMode

if TYPE_CHECKING:
    from tabpfn import TabPFNClassifier


class UnstructuredPruner:

    def __init__(self) -> None:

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
        self.last_top_level_success: bool = False
        self.last_had_multi_candidate: bool = False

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
        self.last_top_level_success = False
        self.last_had_multi_candidate = False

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
        if self.last_run_mode == UPMode.L1_LAYER:
            return "l1_layer"
        if self.last_run_mode == UPMode.RANDOM_FIXED:
            return "random_fixed"
        if self.last_run_mode == UPMode.RANDOM_INTERVALS:
            return "random_intervals"
        return None

    def to_runner_step_dict(self, step_index: int) -> Dict[str, Any]:

        if self.last_run_mode is not None:
            mode_str = self.last_run_mode.value
        else:
            mode_str = None

        interval_strings: List[str] = []

        if self.last_run_mode == UPMode.RANDOM_INTERVALS:
            intervals = self.accepted_intervals
            interval_strings = [
                f"[{format(start, '.15g')},{format(end, '.15g')}]"
                for (start, end) in intervals
            ]

        return {
            "step": step_index,
            "kind": "up",
            "mode": mode_str,
            "seed": self.best_seed,
            "intervals": interval_strings,
        }

    @staticmethod    
    def up_apply_pruning_by_global_indices(
        params_to_prune: List[Tuple[nn.Module, str]],
        numels_per_param: List[int],
        global_indices: torch.Tensor,
        *,
        bake: bool = True,
    ) -> int:
        if global_indices.numel() == 0:
            return 0

        removed_total = 0
        offset = 0

        for (module, name), n in zip(params_to_prune, numels_per_param):
            w: torch.Tensor = getattr(module, name)
            end = offset + n

            sel = (global_indices >= offset) & (global_indices < end)
            if sel.any():
                idx_local = (global_indices[sel] - offset).to(device=w.device)

                mask = torch.ones_like(w, dtype=torch.float32).view(-1)
                mask[idx_local] = 0.0
                mask = mask.view_as(w)

                with torch.no_grad():
                    w_flat = w.detach().view(-1)
                    removed_total += int((w_flat[idx_local] != 0).sum().item())

                prune.custom_from_mask(module, name=name, mask=mask)

                if bake:
                    prune.remove(module, name)

            offset = end

        return int(removed_total)

    def prune_l1_per_layer(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
        *,
        step_pct: float,
        max_steps: int,
        bake_each_step: bool = True,
    ) -> None:
        self._reset_last_run()
        self.last_run_mode = UPMode.L1_LAYER
        self.step_pct = float(step_pct)
        self.max_steps = int(max_steps)

        clf = ctx.clf
        backbone = PrunerUtils.find_backbone_in_classifier(clf)
        base_state = PrunerUtils.snapshot_state_dict(backbone)

        total_params_before: int = sum(p.numel() for p in backbone.parameters())

        params_to_prune_init = PrunerUtils.collect_prunable_params(backbone)
        prunable_before = PrunerUtils.remaining_active_weights(params_to_prune_init)
        self.prunable_before = int(prunable_before)

        Q0, t0 = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero0 = PrunerUtils.count_nonzero_params(backbone)
        self.history.append((0.0, float(Q0), int(nonzero0)))

        print(
            f"[UP-L1-PER-LAYER] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | "
            f"t={t0:.3f}s | nonzero={nonzero0} | prunable_nonzero={prunable_before}"
        )

        best_Q: float = float(Q0)
        best_t: float = float(t0)
        best_step_label: float = 0.0
        last_good_state: dict = base_state

        def _apply_l1_step_per_layer(frac: float) -> int:
            removed_total = 0

            params = PrunerUtils.collect_prunable_params(backbone)
            if not params:
                return 0

            for module, name in params:
                w: torch.Tensor = getattr(module, name)
                if not isinstance(w, torch.Tensor) or w.numel() == 0:
                    continue

                w_det = w.detach()
                w_flat = w_det.view(-1)

                active_idx = (w_flat != 0).nonzero(as_tuple=False).view(-1)
                num_active = int(active_idx.numel())
                if num_active <= 0:
                    continue

                k = int(num_active * frac)
                if k <= 0:
                    k = 1
                if k > num_active:
                    k = num_active

                abs_active = w_flat[active_idx].abs()
                _, local_sel = torch.topk(abs_active, k=k, largest=False)
                prune_idx = active_idx[local_sel]

                mask = torch.ones_like(w_det, dtype=torch.float32).view(-1)
                mask[prune_idx] = 0.0
                mask = mask.view_as(w_det).to(device=w.device)

                before = int((w_flat[prune_idx] != 0).sum().item())
                removed_total += before

                prune.custom_from_mask(module, name=name, mask=mask)

                if bake_each_step:
                    prune.remove(module, name)

            return int(removed_total)

        step_idx = 1
        while step_idx <= max_steps:
            frac = max(0.0, min(1.0, step_pct / 100.0))

            removed = _apply_l1_step_per_layer(frac=frac)
            if removed < 1:
                print(
                    f"[UP-L1-PER-LAYER] Schritt {step_idx} "
                    f"(+= {step_pct:.1f}% pro Layer vom aktiven Rest): "
                    "keine zusätzlichen Gewichte entfernt"
                )
                break

            Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
            nonzero = PrunerUtils.count_nonzero_params(backbone)
            label_pct = step_idx * step_pct
            self.history.append((float(label_pct), float(Qn), int(nonzero)))

            print(
                f"[UP-L1-PER-LAYER] Schritt {step_idx} "
                f"(+= {step_pct:.1f}% pro Layer) -> "
                f"removed={removed} | Q={Qn:.4f} | t={dt:.3f}s | nonzero={nonzero}"
            )

            if Qn >= qt_abs:
                best_Q = float(Qn)
                best_t = float(dt)
                best_step_label = float(label_pct)
                last_good_state = PrunerUtils.snapshot_state_dict(backbone)
                step_idx += 1
                continue
            else:
                print(f"[UP-L1-PER-LAYER] Überlauf bei Schritt {step_idx} -> Rollback")
                backbone.load_state_dict(last_good_state)
                break

        backbone.load_state_dict(last_good_state)

        nonzero_final = PrunerUtils.count_nonzero_params(backbone)
        self.last_state = last_good_state
        self.last_Q = float(best_Q)
        self.last_t = float(best_t)
        self.last_nonzero = int(nonzero_final)

        params_to_prune_final = PrunerUtils.collect_prunable_params(backbone)
        prunable_after = PrunerUtils.remaining_active_weights(params_to_prune_final)
        self.prunable_after = int(prunable_after)

        pruned_prunable = int(prunable_before - prunable_after)
        self.pruned_prunable = int(pruned_prunable)

        if prunable_before > 0:
            self.pct_pruned_prunable = 100.0 * pruned_prunable / prunable_before
        else:
            self.pct_pruned_prunable = 0.0

        if total_params_before > 0:
            self.pct_pruned_total = 100.0 * pruned_prunable / total_params_before
        else:
            self.pct_pruned_total = 0.0

        effective_steps = int(best_step_label / step_pct) if step_pct > 0 else 0
        self.effective_steps = int(effective_steps)

        self.last_label = (
            f"UP-L1-PER-LAYER({step_pct:.0f}% pro Layer ×≈{effective_steps})"
            if step_pct > 0
            else "UP-L1-PER-LAYER"
        )

        print(
            f"[UP-L1-PER-LAYER] Zwischenstand: geprunte prunable-Parameter="
            f"{pruned_prunable} von {prunable_before} "
            f"({self.pct_pruned_prunable:.2f}% der prunebaren, "
            f"{self.pct_pruned_total:.2f}% aller Parameter)"
        )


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
                print("[UP-REL|L1] keine restlichen Gewichte mehr.")
                break

            frac: float = max(0.0, min(1.0, step_pct / 100.0))
            k: int = int(remaining * frac)
            if k <= 0:
                k = 1

            removed: int = PrunerUtils.get_weights_by_size(backbone, params_to_prune, k)
            if removed < 1:
                print(
                    f"[UP-REL|L1] Schritt {step_idx} "
                    f"({step_pct:.1f}% vom Rest): keine zusätzlichen Gewichte"
                )
                break

            Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
            nonzero: int = PrunerUtils.count_nonzero_params(backbone)
            label_pct: float = step_idx * step_pct
            self.history.append((label_pct, Qn, nonzero))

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

                print(
                    f"[UP-RAND] Seed={seed} liefert besten Kandidaten: "
                    f"pct={best_pct:.3f}%, Q={best_Q:.4f}, nonzero={best_nonzero}. "
                    f"Weitere Seeds werden nicht mehr getestet."
                )
            else:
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

        if not any_seed_worked:
            print(
                "[UP-RAND] Kein Seed konnte irgendeinen pct mit Q >= QT_abs erreichen. "
                "Basiszustand bleibt erhalten."
            )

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
        num_intervals: int,
    ) -> None:

        min_intervals: int = 3
        max_depth: int = 2

        self._reset_last_run()
        self.last_run_mode = UPMode.RANDOM_INTERVALS
        self.last_had_multi_candidate = False

        if not seeds:
            raise ValueError("Unstructured-Random-Intervals erfordert eine nicht-leere Liste von Seeds.")

        if num_intervals <= 0:
            raise ValueError("num_intervals muss > 0 sein.")

        clf = ctx.clf
        backbone = PrunerUtils.find_backbone_in_classifier(clf)

        params_to_prune = PrunerUtils.collect_prunable_params(backbone)
        total_prunable_before = PrunerUtils.remaining_active_weights(params_to_prune)

        base_state = PrunerUtils.snapshot_state_dict(backbone)
        Q0, t0 = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero0 = PrunerUtils.count_nonzero_params(backbone)
        self.history.append((0.0, Q0, nonzero0))

        print(
            f"[UP-RAND-INT] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | "
            f"t={t0:.3f}s | nonzero={nonzero0} | "
            f"prunable_nonzero={total_prunable_before}"
        )

        if total_prunable_before == 0:
            print("[UP-RAND-INT] Keine prunebaren Gewichte im Ausgangszustand.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "UP-RAND-INT(width≈0.0%, base)"

            self.total_prunable_before = 0
            self.total_prunable_after = 0
            self.pruned_prunable = 0
            self.pct_pruned_prunable = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = None
            self.seeds_tried = []
            self.accepted_intervals = []
            return

        total_elems: int = 0
        numels_per_param: List[int] = []
        for module, name in params_to_prune:
            w: torch.Tensor = getattr(module, name)
            n = w.numel()
            numels_per_param.append(n)
            total_elems += n

        if total_elems == 0:
            print("[UP-RAND-INT] Keine Parameter-Elemente in den prunebaren Gewichten.")
            backbone.load_state_dict(base_state)
            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "UP-RAND-INT(width≈0.0%, base)"
            self.total_prunable_before = total_prunable_before
            self.total_prunable_after = total_prunable_before
            self.pruned_prunable = 0
            self.pct_pruned_prunable = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = None
            self.seeds_tried = []
            self.accepted_intervals = []
            return

        active_global = torch.zeros(total_elems, dtype=torch.bool)
        offset = 0
        for (module, name), n_elements in zip(params_to_prune, numels_per_param):
            w: torch.Tensor = getattr(module, name).detach()
            active_local = (w != 0).view(-1).cpu()
            active_global[offset: offset + n_elements] = active_local
            offset += n_elements

        active_indices: torch.Tensor = active_global.nonzero(as_tuple=False).view(-1)
        num_active: int = int(active_indices.numel())

        if num_active == 0:
            print("[UP-RAND-INT] Keine aktiven (nonzero) prunebaren Gewichte vorhanden.")
            backbone.load_state_dict(base_state)
            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "UP-RAND-INT(width≈0.0%, base)"
            self.total_prunable_before = total_prunable_before
            self.total_prunable_after = 0
            self.pruned_prunable = total_prunable_before
            self.pct_pruned_prunable = 100.0
            self.pct_pruned_total = 0.0
            self.best_seed = None
            self.seeds_tried = []
            self.accepted_intervals = []
            return

        def zero_by_global_indices(global_indices: torch.Tensor) -> int:
            if global_indices.numel() == 0:
                return 0
            removed = 0
            with torch.no_grad():
                offset_inner = 0
                for (module, name), n_elements in zip(params_to_prune, numels_per_param):
                    w = getattr(module, name)
                    end_inner = offset_inner + n_elements

                    mask_local = (global_indices >= offset_inner) & (global_indices < end_inner)
                    if mask_local.any():
                        idx_local = global_indices[mask_local] - offset_inner
                        w_flat = w.data.view(-1)
                        idx_local_device = idx_local.to(w_flat.device)

                        before = (w_flat[idx_local_device] != 0).sum().item()
                        w_flat[idx_local_device] = 0.0
                        removed += int(before)

                    offset_inner = end_inner
            return removed

        total_params_before: int = sum(p.numel() for p in backbone.parameters())

        best_state: dict = base_state
        best_Q: float = Q0
        best_t: float = t0
        best_pct: float = 0.0
        best_seed: Optional[int] = None
        best_nonzero: int = nonzero0
        best_width_pct: float = 100.0

        any_seed_worked = False
        self.seeds_tried = [int(s) for s in seeds]
        accepted_intervals_for_best_seed: List[Tuple[float, float]] = []

        self.num_seeds = len(self.seeds_tried)
        self.seeds_from_outside = True

        top_level_any_success: bool = False

        for seed in seeds:
            seed = int(seed)

            backbone.load_state_dict(base_state)

            gen = torch.Generator()
            gen.manual_seed(seed)
            perm = torch.randperm(num_active, generator=gen)

            accepted_active_mask = torch.zeros(num_active, dtype=torch.bool)
            accepted_intervals_for_seed: List[Tuple[float, float]] = []

            effective_top_intervals = min(num_intervals, num_active)
            if effective_top_intervals <= 0:
                print("[UP-RAND-INT] Keine sinnvollen Top-Level-Intervalle möglich (0 Gewichte?).")
                continue

            top_width_pct = 100.0 / float(effective_top_intervals)
            self.interval_width_start_pct = float(top_width_pct)

            attempts_remaining = getattr(self, "attempts_remaining", None)
            if attempts_remaining is not None:
                print(
                    f"[UP-RAND-INT] Versuche Seed={seed} "
                    f"(Versuche übrig={int(attempts_remaining)} "
                    f"für Breite {top_width_pct:.3f}%)"
                )
            else:
                print(
                    f"[UP-RAND-INT] Versuche Seed={seed} "
                    f"(Breite {top_width_pct:.3f}%)"
                )

            backbone.load_state_dict(base_state)

            gen = torch.Generator()
            gen.manual_seed(seed)
            perm = torch.randperm(num_active, generator=gen)

            accepted_active_mask = torch.zeros(num_active, dtype=torch.bool)
            accepted_intervals_for_seed: List[Tuple[float, float]] = []

            effective_top_intervals = min(num_intervals, num_active)
            if effective_top_intervals <= 0:
                print("[UP-RAND-INT] Keine sinnvollen Top-Level-Intervalle möglich (0 Gewichte?).")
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
                nonlocal accepted_active_mask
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
                    f"[UP-RAND-INT] Tiefe={depth}, Bereich=[{start_pct:.3f}%,{end_pct:.3f}%], "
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

                    idx_in_active = perm[k_start:k_end]
                    k_weights = int(idx_in_active.numel())
                    if k_weights <= 0:
                        current_start = current_end
                        continue

                    if k_weights > 1:
                        self.last_had_multi_candidate = True

                    candidate_active_mask = accepted_active_mask.clone()
                    candidate_active_mask[idx_in_active] = True

                    candidate_active_indices = candidate_active_mask.nonzero(as_tuple=False).view(-1)
                    if candidate_active_indices.numel() <= 0:
                        current_start = current_end
                        continue

                    candidate_global_indices = active_indices[candidate_active_indices]

                    backbone.load_state_dict(base_state)
                    _ = zero_by_global_indices(candidate_global_indices)

                    Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
                    nonzero = PrunerUtils.count_nonzero_params(backbone)
                    self.history.append((current_end, Qn, nonzero))

                    remaining_prunable = PrunerUtils.remaining_active_weights(
                        PrunerUtils.collect_prunable_params(backbone)
                    )

                    cumulative_pruned = total_prunable_before - remaining_prunable
                    if total_prunable_before > 0:
                        cumulative_pct = 100.0 * cumulative_pruned / total_prunable_before
                    else:
                        cumulative_pct = 0.0

                    print(
                        f"[UP-RAND-INT] [{current_start:.1f}%,{current_end:.1f}%] "
                        f"{k_weights} weights | Q={Qn:.4f} | t={dt:.3f}s | "
                        f"remaining prunable nonzero={remaining_prunable} | "
                        f"cumulative pruned={cumulative_pruned} "
                        f"({cumulative_pct:.2f}% of prunable)"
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
                        accepted_active_mask = candidate_active_mask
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
                    n_weights_child: int = max(0, k_end_child - k_start_child)

                    if n_weights_child <= 1:
                        continue

                    max_subintervals = min(10, n_weights_child)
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
                    f"[UP-RAND-INT] Seed={seed} liefert finalen Kandidaten: "
                    f"max_interval_end={best_pct:.3f}%, Q={best_Q:.4f}, "
                    f"nonzero={best_nonzero}. "
                    f"Weitere Seeds werden nicht mehr getestet."
                )
                break
            else:
                print(
                    f"[UP-RAND-INT] Seed={seed} hat keine Intervalle mit Q >= QT_abs "
                    f"(auch nach Verfeinerung) geliefert."
                )

        backbone.load_state_dict(best_state)

        nonzero_final: int = PrunerUtils.count_nonzero_params(backbone)
        self.last_state = best_state
        self.last_Q = best_Q
        self.last_t = best_t
        self.last_nonzero = nonzero_final

        total_prunable_after = PrunerUtils.remaining_active_weights(
            PrunerUtils.collect_prunable_params(backbone)
        )
        self.total_prunable_before = total_prunable_before
        self.total_prunable_after = total_prunable_after
        self.pruned_prunable = total_prunable_before - total_prunable_after

        if total_prunable_before > 0:
            self.pct_pruned_prunable = 100.0 * self.pruned_prunable / total_prunable_before
        else:
            self.pct_pruned_prunable = 0.0

        if total_params_before > 0:
            self.pct_pruned_total = 100.0 * (nonzero0 - nonzero_final) / total_params_before
        else:
            self.pct_pruned_total = 0.0

        if not any_seed_worked:
            print(
                "[UP-RAND-INT] Kein Seed konnte ein Intervall-Set mit Q >= QT_abs erreichen "
                "- auch nach rekursiver Verfeinerung. Basiszustand bleibt erhalten."
            )

        print(
            f"[UP-RAND-INT] Zwischenstand: geprunte prunable-Parameter="
            f"{self.pruned_prunable} von {total_prunable_before} "
            f"({self.pct_pruned_prunable:.2f}% der prunebaren, "
            f"{self.pct_pruned_total:.2f}% aller Parameter)"
        )

        step_tag: str = f"UP-RAND-INT(width≈{best_width_pct:.3f}%, seed={best_seed})"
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
        self.last_run_mode = UPMode.RANDOM_INTERVALS
        self.last_had_multi_candidate = False

        clf = ctx.clf
        backbone = PrunerUtils.find_backbone_in_classifier(clf)

        params_to_prune = PrunerUtils.collect_prunable_params(backbone)
        total_prunable_before = PrunerUtils.remaining_active_weights(params_to_prune)

        base_state = PrunerUtils.snapshot_state_dict(backbone)
        Q0, t0 = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero0 = PrunerUtils.count_nonzero_params(backbone)
        self.history.append((0.0, Q0, nonzero0))

        print(
            f"[UP-RAND-INT/REPLAY] Q0={Q0:.4f} | "
            f"t={t0:.3f}s | nonzero={nonzero0} | "
            f"prunable_nonzero={total_prunable_before}"
        )

        if total_prunable_before == 0:
            print("[UP-RAND-INT/REPLAY] Keine prunebaren Gewichte im Ausgangszustand.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "UP-RAND-INT/REPLAY(width≈0.0%, base)"

            self.total_prunable_before = 0
            self.total_prunable_after = 0
            self.pruned_prunable = 0
            self.pct_pruned_prunable = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = None
            self.seeds_tried = []
            self.accepted_intervals = []
            self.last_top_level_success = False
            return

        total_elems: int = 0
        numels_per_param: List[int] = []
        for module, name in params_to_prune:
            w: torch.Tensor = getattr(module, name)
            n = w.numel()
            numels_per_param.append(n)
            total_elems += n

        if total_elems == 0:
            print("[UP-RAND-INT/REPLAY] Keine Parameter-Elemente in den prunebaren Gewichten.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "UP-RAND-INT/REPLAY(width≈0.0%, base)"
            self.total_prunable_before = total_prunable_before
            self.total_prunable_after = total_prunable_before
            self.pruned_prunable = 0
            self.pct_pruned_prunable = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = None
            self.seeds_tried = []
            self.accepted_intervals = []
            self.last_top_level_success = False
            return

        active_global = torch.zeros(total_elems, dtype=torch.bool)
        offset = 0
        for (module, name), n_elements in zip(params_to_prune, numels_per_param):
            w: torch.Tensor = getattr(module, name)
            flat = w.view(-1)
            mask = (flat != 0)
            active_global[offset : offset + n_elements][mask] = True
            offset += n_elements

        active_indices: torch.Tensor = active_global.nonzero(as_tuple=False).view(-1)
        num_active: int = int(active_indices.numel())

        if num_active == 0:
            print("[UP-RAND-INT/REPLAY] Keine aktiven (nonzero) prunebaren Gewichte vorhanden.")
            backbone.load_state_dict(base_state)
            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "UP-RAND-INT/REPLAY(width≈0.0%, base)"
            self.total_prunable_before = total_prunable_before
            self.total_prunable_after = 0
            self.pruned_prunable = total_prunable_before
            self.pct_pruned_prunable = 100.0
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
            print("[UP-RAND-INT/REPLAY] Keine gültigen Intervalle im Runner angegeben.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "UP-RAND-INT/REPLAY(no-intervals)"

            self.total_prunable_before = total_prunable_before
            self.total_prunable_after = total_prunable_before
            self.pruned_prunable = 0
            self.pct_pruned_prunable = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = int(seed)
            self.seeds_tried = [int(seed)]
            self.accepted_intervals = []
            self.last_top_level_success = False
            return

        gen = torch.Generator()
        gen.manual_seed(int(seed))
        perm = torch.randperm(num_active, generator=gen)

        accepted_mask = torch.zeros(num_active, dtype=torch.bool)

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

            newly_selected = idx_interval[~accepted_mask[idx_interval]]
            if newly_selected.numel() == 0:
                continue

            accepted_mask[newly_selected] = True
            used_intervals.append((start_pct, end_pct, int(newly_selected.numel())))

        active_sel = accepted_mask.nonzero(as_tuple=False).view(-1)
        if active_sel.numel() == 0:
            print("[UP-RAND-INT/REPLAY] Intervalle ergeben keine zu prunenden Gewichte.")
            backbone.load_state_dict(base_state)

            self.last_state = base_state
            self.last_Q = Q0
            self.last_t = t0
            self.last_nonzero = nonzero0
            self.last_label = "UP-RAND-INT/REPLAY(empty-selection)"

            self.total_prunable_before = total_prunable_before
            self.total_prunable_after = total_prunable_before
            self.pruned_prunable = 0
            self.pct_pruned_prunable = 0.0
            self.pct_pruned_total = 0.0
            self.best_seed = int(seed)
            self.seeds_tried = [int(seed)]
            self.accepted_intervals = parsed_intervals
            self.last_top_level_success = True
            return

        global_indices = active_indices[active_sel]

        if used_intervals:
            print("[UP-RAND-INT/REPLAY] Verwendete Intervalle:")
            for (s_pct, e_pct, cnt) in used_intervals:
                print(
                    f"[UP-RAND-INT/REPLAY]   [{s_pct:.1f}%,{e_pct:.1f}%] "
                    f"-> {cnt} Gewichte"
                )

        backbone.load_state_dict(base_state)
        _ = UnstructuredPruner.up_apply_pruning_by_global_indices(
            params_to_prune=params_to_prune,
            numels_per_param=numels_per_param,
            global_indices=global_indices,
            bake=True,
        )

        Qn, dt = PrunerUtils.evaluate_Q(ctx, metric, average)
        nonzero = PrunerUtils.count_nonzero_params(backbone)
        last_pct = parsed_intervals[-1][1] if parsed_intervals else 0.0
        self.history.append((float(last_pct), Qn, nonzero))

        total_params_before = sum(p.numel() for p in backbone.parameters())
        total_prunable_after = PrunerUtils.remaining_active_weights(
            PrunerUtils.collect_prunable_params(backbone)
        )

        self.total_prunable_before = total_prunable_before
        self.total_prunable_after = total_prunable_after
        self.pruned_prunable = total_prunable_before - total_prunable_after

        if total_prunable_before > 0:
            self.pct_pruned_prunable = 100.0 * self.pruned_prunable / total_prunable_before
        else:
            self.pct_pruned_prunable = 0.0

        if total_params_before > 0:
            self.pct_pruned_total = 100.0 * (nonzero0 - nonzero) / total_params_before
        else:
            self.pct_pruned_total = 0.0

        print(
            f"[UP-RAND-INT/REPLAY] Geprunte prunebare Parameter="
            f"{self.pruned_prunable} von {total_prunable_before} "
            f"({self.pct_pruned_prunable:.2f}% der prunebaren, "
            f"{self.pct_pruned_total:.2f}% aller Parameter)"
        )

        self.last_state = PrunerUtils.snapshot_state_dict(backbone)
        self.last_Q = Qn
        self.last_t = dt
        self.last_nonzero = nonzero
        self.last_label = f"UP-RAND-INT/REPLAY(seed={int(seed)})"

        self.best_seed = int(seed)
        self.seeds_tried = [int(seed)]
        self.accepted_intervals = [(s, e) for (s, e, _cnt) in used_intervals]
        self.interval_width_start_pct = None
        self.interval_width_final_pct = float(parsed_intervals[-1][1]) if parsed_intervals else None
        self.last_top_level_success = True
