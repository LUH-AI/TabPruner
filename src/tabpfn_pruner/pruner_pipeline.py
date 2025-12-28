from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Union

import torch
import torch.nn as nn

from cli_config import RunConfig, UpSpStep
from structured_pruner import StructuredPruner
from unstructured_pruner import UnstructuredPruner
from pruner_utils import PrunerUtils, TabPFNContext
from transformer_pruning import TransformerBlockPruner


PrunerStep = Union[UnstructuredPruner, StructuredPruner]


@dataclass
class PipelineResult:
    final_state: dict
    final_Q: float
    final_infer_time_s: float
    steps: List[PrunerStep]
    path: List[str]
    iterations: int
    checkpoints: List[Dict[str, Any]]
    cfg: RunConfig
    transformer_pruner: Optional[TransformerBlockPruner]


class PrunerPipeline:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg: RunConfig = cfg
        self.transformer_pruner: Optional[TransformerBlockPruner] = None
        self.last_result: Optional[PipelineResult] = None

        self.up_attempts_per_width: int = cfg.up_attempts_per_width
        self._up_current_num_intervals: Optional[int] = None
        self._up_attempts_remaining: Optional[int] = None

        self.sp_attempts_per_width: int = cfg.sp_attempts_per_width
        self._sp_current_num_intervals: Optional[int] = None
        self._sp_attempts_remaining: Optional[int] = None

        self.base_total_nonzero_overall: Optional[int] = None
        self.base_prunable_nonzero: Optional[int] = None

        self.stop_requested: bool = False
        self.base_val_proba = None

    def request_stop(self) -> None:
        self.stop_requested = True

    @staticmethod
    def _next_interval_value(current: Optional[int]) -> int:
        if current is None or current <= 0:
            return 10

        tmp = current
        exp = 0
        while tmp % 10 == 0 and tmp != 0:
            tmp //= 10
            exp += 1

        mantissa = tmp

        if mantissa == 1:
            return 2 * (10 ** exp)
        elif mantissa == 2:
            return 10 ** (exp + 1)
        else:
            return max(1, current * 2)

    @staticmethod
    def _generate_random_seeds(n: int = 5) -> List[int]:
        return [int(torch.randint(0, 2**31 - 1, (1,)).item()) for _ in range(n)]

    @staticmethod
    def _default_random_candidate_pcts() -> List[float]:
        return [
            5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
            55, 60, 65, 70, 75, 80, 85, 90,
        ]

    def run(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
    ) -> PipelineResult:
        use_tbp = "tbp" in self.cfg.pruners
        use_up = "up" in self.cfg.pruners
        use_sp = "sp" in self.cfg.pruners

        tb_pruner: Optional[TransformerBlockPruner] = None

        clf0: nn.Module = ctx.clf
        backbone0: nn.Module = PrunerUtils.find_backbone_in_classifier(clf0)
        self.base_total_nonzero_overall = PrunerUtils.count_nonzero_params(backbone0)

        if use_tbp:
            print("[PIPE] TransformerBlockPruning aktiviert (tbp in --pruner).")
            tb_pruner = TransformerBlockPruner()

            preselected_indices: Optional[List[int]] = None
            runner_tbp = self.cfg.pruned_transformer_blocks

            if self.cfg.has_explicit_pipeline and runner_tbp is not None:
                if isinstance(runner_tbp, dict):
                    removed = runner_tbp.get("removed_indices") or []
                else:
                    removed = runner_tbp.removed_indices or []

                if removed:
                    preselected_indices = [int(i) for i in removed]
                    print(
                        "[PIPE/TBP-RUNNER] Verwende vorgegebene Block-Indizes "
                        f"aus Runner-Konfiguration: {preselected_indices}"
                    )

            tb_pruner.run(
                ctx=ctx,
                qt_abs=qt_abs,
                metric=self.cfg.metric,
                average=self.cfg.qt_avg,
                preselected_indices=preselected_indices,
            )
            self.transformer_pruner = tb_pruner

            clf_after_tbp: nn.Module = ctx.clf
            backbone_after_tbp: nn.Module = PrunerUtils.find_backbone_in_classifier(clf_after_tbp)
            print("[PIPE] Prunebare MLP-Gewichte nach TransformerBlockPruning:")
            PrunerUtils.print_prunable_weights(backbone_after_tbp)
            print("=" * 60)

            prunable_after_tbp = PrunerUtils.collect_prunable_params(backbone_after_tbp)
            self.base_prunable_nonzero = PrunerUtils.remaining_active_weights(prunable_after_tbp)

        else:
            print("[PIPE] TransformerBlockPruning deaktiviert (tbp nicht in --pruner).")
            self.transformer_pruner = None

            prunable_now = PrunerUtils.collect_prunable_params(backbone0)
            self.base_prunable_nonzero = PrunerUtils.remaining_active_weights(prunable_now)

        if not self.cfg.has_explicit_pipeline and not use_up and not use_sp:
            print(
                "[PIPE] Keine UP/SP-Pipeline aktiv (weder up noch sp in --pruner). "
                "Es wird nur der aktuelle Zustand ohne weitere Schritte zurückgegeben."
            )

            clf: nn.Module = ctx.clf
            backbone: nn.Module = PrunerUtils.find_backbone_in_classifier(clf)
            current_Q, current_t = PrunerUtils.evaluate_Q(ctx, self.cfg.metric, self.cfg.qt_avg)
            current_nonzero: int = PrunerUtils.count_nonzero_params(backbone)

            path: List[str] = [
                f"BASE(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})"
            ]

            w_abs = PrunerUtils.get_current_weights_abs(backbone)
            w_pru = PrunerUtils.get_current_weights_prunable(backbone)
            s_abs = PrunerUtils.get_current_structures_abs(backbone)
            s_pru = PrunerUtils.get_current_structures_prunable(backbone)
            w_active_abs = PrunerUtils.get_current_weights_active_abs(backbone)
            s_active_abs = PrunerUtils.get_current_structures_active_abs(backbone)

            checkpoints: List[Dict[str, Any]] = [
                {
                    "label": "BASE",
                    "kind": "BASE",
                    "Q": current_Q,
                    "t_infer": current_t,
                    "nonzero": current_nonzero,

                    "weights_abs": w_abs,
                    "weights_prunable": w_pru,
                    "structs_abs": s_abs,
                    "structs_prunable": s_pru,
                    "weights_active_abs": w_active_abs,
                    "structs_active_abs": s_active_abs,

                    "state": PrunerUtils.snapshot_state_dict(backbone),
                    "n_label": 0.0,
                    "pruned_step": 0,
                    "pruned_total": 0,
                    "meta": {},
                }
            ]

            result = PipelineResult(
                final_state=PrunerUtils.snapshot_state_dict(backbone),
                final_Q=current_Q,
                final_infer_time_s=current_t,
                steps=[],
                path=path,
                iterations=0,
                checkpoints=checkpoints,
                cfg=self.cfg,
                transformer_pruner=tb_pruner,
            )
            self.last_result = result
            return result

        result = self._run_iterations(
            ctx=ctx,
            qt_abs=qt_abs,
            transformer_pruner=tb_pruner,
        )

        self.last_result = result
        return result
    

    def _on_sp_random_intervals_failure(self) -> None:
        if self._sp_attempts_remaining is None or self._sp_current_num_intervals is None:
            return

        self._sp_attempts_remaining -= 1

        print(
            f"[PIPE/SP] Versuch für RANDOM_INTERVALS gescheitert "
            f"(Tiefe 0 fand kein Intervall), "
            f"verbleibende Versuche für {self._sp_current_num_intervals} Intervalle: "
            f"{self._sp_attempts_remaining}"
        )

        if self._sp_attempts_remaining <= 0:
            self._sp_current_num_intervals = self._next_interval_value(self._sp_current_num_intervals)
            self._sp_attempts_remaining = self.sp_attempts_per_width
            print(
                f"[PIPE/SP] Alle Versuche aufgebraucht – "
                f"Intervallanzahl auf {self._sp_current_num_intervals} gesetzt "
                f"(feste Folge 10, 20, 100, 200, ...), "
                f"Versuche zurückgesetzt auf {self.sp_attempts_per_width}."
            )

    def _on_up_random_intervals_failure(self) -> None:
        if self._up_attempts_remaining is None or self._up_current_num_intervals is None:
            return

        self._up_attempts_remaining -= 1

        print(
            f"[PIPE/UP] Versuch für RANDOM_INTERVALS gescheitert "
            f"(Tiefe 0 fand kein Intervall), "
            f"verbleibende Versuche für {self._up_current_num_intervals} Intervalle: "
            f"{self._up_attempts_remaining}"
        )

        if self._up_attempts_remaining <= 0:
            self._up_current_num_intervals = self._next_interval_value(self._up_current_num_intervals)
            self._up_attempts_remaining = self.up_attempts_per_width
            print(
                f"[PIPE/UP] Alle Versuche aufgebraucht – "
                f"Intervallanzahl auf {self._up_current_num_intervals} gesetzt "
                f"(feste Folge 10, 20, 100, 200, ...), "
                f"Versuche zurückgesetzt auf {self.up_attempts_per_width}."
            )

    def _run_iterations(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        transformer_pruner: Optional[TransformerBlockPruner],
    ) -> PipelineResult:
        clf: nn.Module = ctx.clf
        backbone: nn.Module = PrunerUtils.find_backbone_in_classifier(clf)

        current_Q, current_t = PrunerUtils.evaluate_Q(ctx, self.cfg.metric, self.cfg.qt_avg)
        current_nonzero: int = PrunerUtils.count_nonzero_params(backbone)
        base_nonzero: int = current_nonzero

        try:
            self.base_val_proba = PrunerUtils.compute_val_proba(ctx)
        except Exception as exc:
            print(f"[PIPE/KL] Warnung: Konnte Basis-Vorhersagen nicht berechnen: {exc}")
            self.base_val_proba = None

        self._up_current_num_intervals = self.cfg.up_num_intervals
        self._up_attempts_remaining = self.up_attempts_per_width

        self._sp_current_num_intervals = self.cfg.sp_num_intervals
        self._sp_attempts_remaining = self.sp_attempts_per_width

        path: List[str] = [
            f"BASE(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})"
        ]
        steps: List[PrunerStep] = []

        base_meta: Dict[str, Any] = (
            {"from_runner": True} if self.cfg.has_explicit_pipeline else {}
        )

        base_w_abs = PrunerUtils.get_current_weights_abs(backbone)
        base_w_pru = PrunerUtils.get_current_weights_prunable(backbone)
        base_s_abs = PrunerUtils.get_current_structures_abs(backbone)
        base_s_pru = PrunerUtils.get_current_structures_prunable(backbone)
        base_w_active_abs = PrunerUtils.get_current_weights_active_abs(backbone)
        base_s_active_abs = PrunerUtils.get_current_structures_active_abs(backbone)

        checkpoints: List[Dict[str, Any]] = [
            {
                "label": "BASE",
                "kind": "BASE",
                "Q": current_Q,
                "t_infer": current_t,
                "nonzero": current_nonzero,

                "weights_abs": base_w_abs,
                "weights_prunable": base_w_pru,
                "structs_abs": base_s_abs,
                "structs_prunable": base_s_pru,
                "weights_active_abs": base_w_active_abs,
                "structs_active_abs": base_s_active_abs,

                "state": PrunerUtils.snapshot_state_dict(backbone),
                "n_label": 0.0,
                "pruned_step": 0,
                "pruned_total": 0,
                "meta": base_meta,
            }
        ]

        use_up = "up" in self.cfg.pruners
        use_sp = "sp" in self.cfg.pruners

        use_runner = self.cfg.has_explicit_pipeline
        max_iterations: Optional[int] = self.cfg.iterations

        pipeline_order = getattr(self.cfg, "pipeline_order", None)
        if pipeline_order is not None and len(pipeline_order) == 0:
            pipeline_order = None

        if (not use_runner) and pipeline_order:
            return self._run_iterations_fixed_order(
                ctx=ctx,
                qt_abs=qt_abs,
                transformer_pruner=transformer_pruner,
                order=pipeline_order,
            )

        iteration_idx: int = 1
        self.stop_requested = False

        while not self.stop_requested:
            if max_iterations is not None and iteration_idx > max_iterations:
                print(
                    f"[PIPE] Iterationslimit erreicht "
                    f"({max_iterations}) -> Pipeline beendet."
                )
                break

            print(f"\n[PIPE] Iteration {iteration_idx}")

            prev_nonzero_iter: int = current_nonzero

            step_cfg, pruner, outcome = self._get_next_step(
                iteration_idx=iteration_idx,
                ctx=ctx,
                backbone=backbone,
                qt_abs=qt_abs,
                base_nonzero=base_nonzero,
                prev_nonzero_iter=prev_nonzero_iter,
                use_up=use_up,
                use_sp=use_sp,
                use_runner=use_runner,
            )

            if step_cfg is None or pruner is None or outcome is None:
                print("[PIPE] Kein weiterer gültiger Schritt -> Pipeline beendet.")
                break

            current_Q = float(outcome["Q"])
            current_t = float(outcome["t"])
            current_nonzero = int(outcome["nonzero"])
            step_pruned = int(outcome["step_pruned"])
            total_pruned = int(outcome["total_pruned"])
            chosen_kind = outcome["kind"]
            label = outcome["label"]
            meta = outcome["meta"]

            steps.append(pruner)

            path.append(
                f"{label}(Q={current_Q:.4f}, t={current_t:.3f}s, "
                f"nonzero={current_nonzero}, "
                f"pruned_step={step_pruned}, pruned_total={total_pruned})"
            )

            w_abs = PrunerUtils.get_current_weights_abs(backbone)
            w_pru = PrunerUtils.get_current_weights_prunable(backbone)
            s_abs = PrunerUtils.get_current_structures_abs(backbone)
            s_pru = PrunerUtils.get_current_structures_prunable(backbone)
            w_active_abs = PrunerUtils.get_current_weights_active_abs(backbone)
            s_active_abs = PrunerUtils.get_current_structures_active_abs(backbone)

            checkpoints.append(
                {
                    "label": label,
                    "kind": chosen_kind,
                    "Q": current_Q,
                    "t_infer": current_t,
                    "nonzero": current_nonzero,

                    "weights_abs": w_abs,
                    "weights_prunable": w_pru,
                    "structs_abs": s_abs,
                    "structs_prunable": s_pru,
                    "weights_active_abs": w_active_abs,
                    "structs_active_abs": s_active_abs,

                    "state": PrunerUtils.snapshot_state_dict(backbone),
                    "n_label": 0.0,
                    "pruned_step": step_pruned,
                    "pruned_total": total_pruned,
                    "meta": meta,
                }
            )

            had_multi_candidate = bool(outcome.get("had_multi_candidate", True))
            if step_pruned == 0 and (not had_multi_candidate):
                print(
                    "[PIPE] Early-Stop: pruned_step=0 und nur Einzelkandidaten "
                    "(had_multi_candidate=False) -> Pipeline beendet."
                )
                break

            if not use_runner:
                if self.cfg.up_sp_pipeline is None:
                    self.cfg.up_sp_pipeline = []
                self.cfg.up_sp_pipeline.append(step_cfg)

            iteration_idx += 1

        final_state: dict = PrunerUtils.snapshot_state_dict(backbone)
        return PipelineResult(
            final_state=final_state,
            final_Q=current_Q,
            final_infer_time_s=current_t,
            steps=steps,
            path=path,
            iterations=len(steps),
            checkpoints=checkpoints,
            cfg=self.cfg,
            transformer_pruner=transformer_pruner,
        )


    def _run_iterations_fixed_order(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        transformer_pruner: Optional[TransformerBlockPruner],
        order: List[str],
    ) -> PipelineResult:
        clf: nn.Module = ctx.clf
        backbone: nn.Module = PrunerUtils.find_backbone_in_classifier(clf)

        current_Q, current_t = PrunerUtils.evaluate_Q(ctx, self.cfg.metric, self.cfg.qt_avg)
        current_nonzero: int = PrunerUtils.count_nonzero_params(backbone)
        base_nonzero: int = current_nonzero

        try:
            self.base_val_proba = PrunerUtils.compute_val_proba(ctx)
        except Exception as exc:
            print(f"[PIPE/KL] Warnung: Konnte Basis-Vorhersagen nicht berechnen: {exc}")
            self.base_val_proba = None

        self._up_current_num_intervals = self.cfg.up_num_intervals
        self._up_attempts_remaining = self.up_attempts_per_width
        self._sp_current_num_intervals = self.cfg.sp_num_intervals
        self._sp_attempts_remaining = self.sp_attempts_per_width

        path: List[str] = [
            f"BASE(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})"
        ]
        steps: List[PrunerStep] = []

        base_w_abs = PrunerUtils.get_current_weights_abs(backbone)
        base_w_pru = PrunerUtils.get_current_weights_prunable(backbone)
        base_s_abs = PrunerUtils.get_current_structures_abs(backbone)
        base_s_pru = PrunerUtils.get_current_structures_prunable(backbone)
        base_w_active_abs = PrunerUtils.get_current_weights_active_abs(backbone)
        base_s_active_abs = PrunerUtils.get_current_structures_active_abs(backbone)

        checkpoints: List[Dict[str, Any]] = [
            {
                "label": "BASE",
                "kind": "BASE",
                "Q": current_Q,
                "t_infer": current_t,
                "nonzero": current_nonzero,

                "weights_abs": base_w_abs,
                "weights_prunable": base_w_pru,
                "structs_abs": base_s_abs,
                "structs_prunable": base_s_pru,
                "weights_active_abs": base_w_active_abs,
                "structs_active_abs": base_s_active_abs,

                "state": PrunerUtils.snapshot_state_dict(backbone),
                "n_label": 0.0,
                "pruned_step": 0,
                "pruned_total": 0,
                "meta": {},
            }
        ]

        use_up = "up" in self.cfg.pruners
        use_sp = "sp" in self.cfg.pruners

        max_iterations: Optional[int] = self.cfg.iterations
        iteration_idx: int = 1
        self.stop_requested = False

        def append_outcome(step_cfg: UpSpStep, pruner: PrunerStep, outcome: Dict[str, Any]) -> None:
            nonlocal current_Q, current_t, current_nonzero, iteration_idx

            current_Q = float(outcome["Q"])
            current_t = float(outcome["t"])
            current_nonzero = int(outcome["nonzero"])
            step_pruned = int(outcome["step_pruned"])
            total_pruned = int(outcome["total_pruned"])

            steps.append(pruner)

            label = outcome["label"]
            chosen_kind = outcome["kind"]
            meta = outcome["meta"]

            path.append(
                f"{label}(Q={current_Q:.4f}, t={current_t:.3f}s, "
                f"nonzero={current_nonzero}, pruned_step={step_pruned}, pruned_total={total_pruned})"
            )

            w_abs = PrunerUtils.get_current_weights_abs(backbone)
            w_pru = PrunerUtils.get_current_weights_prunable(backbone)
            s_abs = PrunerUtils.get_current_structures_abs(backbone)
            s_pru = PrunerUtils.get_current_structures_prunable(backbone)
            w_active_abs = PrunerUtils.get_current_weights_active_abs(backbone)
            s_active_abs = PrunerUtils.get_current_structures_active_abs(backbone)

            checkpoints.append(
                {
                    "label": label,
                    "kind": chosen_kind,
                    "Q": current_Q,
                    "t_infer": current_t,
                    "nonzero": current_nonzero,

                    "weights_abs": w_abs,
                    "weights_prunable": w_pru,
                    "structs_abs": s_abs,
                    "structs_prunable": s_pru,
                    "weights_active_abs": w_active_abs,
                    "structs_active_abs": s_active_abs,

                    "state": PrunerUtils.snapshot_state_dict(backbone),
                    "n_label": 0.0,
                    "pruned_step": step_pruned,
                    "pruned_total": total_pruned,
                    "meta": meta,
                }
            )

            iteration_idx += 1

        def run_until_stable(kind: str) -> bool:
            nonlocal iteration_idx, current_nonzero

            changed_in_phase = False

            while not self.stop_requested:
                if max_iterations is not None and iteration_idx > max_iterations:
                    print(f"[PIPE] Iterationslimit erreicht ({max_iterations}) -> Pipeline beendet.")
                    self.stop_requested = True
                    return (not changed_in_phase)

                print(f"\n[PIPE] Iteration {iteration_idx} (fixed order: {kind.upper()})")

                prev_nonzero_iter = current_nonzero

                seeds = self._generate_random_seeds(n=max(1, int(self.cfg.up_num_seeds or 1)))
                seed_for_step = seeds[0] if seeds else 0

                step_cfg = UpSpStep(
                    step=iteration_idx,
                    kind=kind,
                    seed=seed_for_step,
                    intervals=[],
                )

                outcome = self._run_step(
                    ctx=ctx,
                    backbone=backbone,
                    qt_abs=qt_abs,
                    base_nonzero=base_nonzero,
                    prev_nonzero_iter=prev_nonzero_iter,
                    step_cfg=step_cfg,
                    from_runner=False,
                    apply_to_backbone=True,
                )

                if outcome is None:
                    print(f"[PIPE/FIXED] {kind.upper()} -> kein gültiger Schritt (None) -> Phase endet.")
                    return (not changed_in_phase)

                if kind == "up":
                    if not bool(outcome.get("top_level_success", True)):
                        self._on_up_random_intervals_failure()
                if kind == "sp":
                    if not bool(outcome.get("top_level_success", True)):
                        self._on_sp_random_intervals_failure()

                ok = bool(outcome.get("success", False))
                step_pruned = int(outcome["step_pruned"])
                pruner = outcome["pruner"]

                if (not ok) or step_pruned <= 0:
                    print(f"[PIPE/FIXED] {kind.upper()} stabil (ok={ok}, step_pruned={step_pruned}) -> Phase endet.")
                    return (not changed_in_phase)

                changed_in_phase = True
                append_outcome(step_cfg, pruner, outcome)

            return (not changed_in_phase)

        normalized = [str(x).strip().lower() for x in order if str(x).strip()]
        for entry in normalized:
            if entry not in ("sp", "up"):
                raise ValueError(f"[PIPE/FIXED] Unbekannter pipeline_order Eintrag: {entry}")

        last_phase_empty: Dict[str, bool] = {k: False for k in set(normalized)}

        cycle_idx = 1
        while not self.stop_requested:
            print(f"\n[PIPE/FIXED] === Durchlauf {cycle_idx}: {' -> '.join([x.upper() for x in normalized])} ===")

            for entry in normalized:
                if self.stop_requested:
                    break

                if entry == "sp":
                    if use_sp:
                        print("\n[PIPE/FIXED] Phase: SP prune bis stabil ...")
                        last_phase_empty["sp"] = run_until_stable("sp")
                        print(f"[PIPE/FIXED] Phase-Flag SP leer: {last_phase_empty['sp']}")
                    else:
                        print("[PIPE/FIXED] SP angefordert, aber 'sp' nicht in cfg.pruners -> übersprungen.")
                        last_phase_empty["sp"] = True

                elif entry == "up":
                    if use_up:
                        print("\n[PIPE/FIXED] Phase: UP prune bis stabil ...")
                        last_phase_empty["up"] = run_until_stable("up")
                        print(f"[PIPE/FIXED] Phase-Flag UP leer: {last_phase_empty['up']}")
                    else:
                        print("[PIPE/FIXED] UP angefordert, aber 'up' nicht in cfg.pruners -> übersprungen.")
                        last_phase_empty["up"] = True

            if all(last_phase_empty.get(k, True) for k in set(normalized)):
                print("[PIPE/FIXED] Alle Phasen im letzten Lauf leer -> nichts mehr möglich, Pipeline beendet.")
                break

            cycle_idx += 1

        final_state: dict = PrunerUtils.snapshot_state_dict(backbone)
        return PipelineResult(
            final_state=final_state,
            final_Q=float(current_Q),
            final_infer_time_s=float(current_t),
            steps=steps,
            path=path,
            iterations=len(steps),
            checkpoints=checkpoints,
            cfg=self.cfg,
            transformer_pruner=transformer_pruner,
        )


    def _get_next_step(
        self,
        iteration_idx: int,
        ctx: TabPFNContext,
        backbone: nn.Module,
        qt_abs: float,
        base_nonzero: int,
        prev_nonzero_iter: int,
        use_up: bool,
        use_sp: bool,
        use_runner: bool,
    ) -> tuple[
        Optional[UpSpStep],
        Optional[PrunerStep],
        Optional[Dict[str, Any]],
    ]:
        if use_runner:
            if not self.cfg.up_sp_pipeline or iteration_idx > len(self.cfg.up_sp_pipeline):
                print(
                    f"[PIPE/RUNNER] Kein weiterer Schritt in up_sp_pipeline "
                    f"für Iteration {iteration_idx} -> abbrechen"
                )
                return None, None, None

            step_cfg = self.cfg.up_sp_pipeline[iteration_idx - 1]

            if step_cfg.seed is None:
                print(
                    f"[PIPE/RUNNER] Schritt {step_cfg.step} "
                    f"(kind={step_cfg.kind}, ohne Seed -> übersprungen"
                )
                return None, None, None

            outcome = self._run_step(
                ctx=ctx,
                backbone=backbone,
                qt_abs=qt_abs,
                base_nonzero=base_nonzero,
                prev_nonzero_iter=prev_nonzero_iter,
                step_cfg=step_cfg,
                from_runner=True,
                apply_to_backbone=True,
            )

            if outcome is None:
                return None, None, None

            pruner = outcome["pruner"]
            return step_cfg, pruner, outcome

        else:
            step_cfg, pruner, outcome = self._search_best_step(
                iteration_idx=iteration_idx,
                ctx=ctx,
                backbone=backbone,
                qt_abs=qt_abs,
                base_nonzero=base_nonzero,
                prev_nonzero_iter=prev_nonzero_iter,
                use_up=use_up,
                use_sp=use_sp,
            )
            return step_cfg, pruner, outcome

    def _search_best_step(
        self,
        iteration_idx: int,
        ctx: TabPFNContext,
        backbone: nn.Module,
        qt_abs: float,
        base_nonzero: int,
        prev_nonzero_iter: int,
        use_up: bool,
        use_sp: bool,
    ) -> tuple[
        Optional[UpSpStep],
        Optional[PrunerStep],
        Optional[Dict[str, Any]],
    ]:
        if not use_up and not use_sp:
            print("[PIPE] Weder UP noch SP aktiv -> kein Such-Step möglich")
            return None, None, None

        common_state: dict = PrunerUtils.snapshot_state_dict(backbone)

        best_outcome: Optional[Dict[str, Any]] = None
        best_step_cfg: Optional[UpSpStep] = None

        seeds: List[int] = self._generate_random_seeds(n=self.cfg.up_num_seeds)
        seed_for_step = seeds[0] if seeds else 0

        def run_candidate(kind: str) -> tuple[Optional[UpSpStep], Optional[Dict[str, Any]]]:
            backbone.load_state_dict(common_state)

            step_cfg = UpSpStep(
                step=iteration_idx,
                kind=kind,
                seed=seed_for_step,
                intervals=[],
            )

            outcome = self._run_step(
                ctx=ctx,
                backbone=backbone,
                qt_abs=qt_abs,
                base_nonzero=base_nonzero,
                prev_nonzero_iter=prev_nonzero_iter,
                step_cfg=step_cfg,
                from_runner=False,
                apply_to_backbone=False,
            )
            return step_cfg, outcome

        up_outcome: Optional[Dict[str, Any]] = None
        up_step_cfg: Optional[UpSpStep] = None

        if use_up:

            up_step_cfg, up_outcome = run_candidate("up")

            if up_outcome is not None:
                up_success = bool(up_outcome.get("success", True))
                top_level_success = bool(up_outcome.get("top_level_success", True))

                if not top_level_success:
                        self._on_up_random_intervals_failure()

                if up_success:
                    best_outcome = up_outcome
                    best_step_cfg = up_step_cfg

        sp_outcome: Optional[Dict[str, Any]] = None
        sp_step_cfg: Optional[UpSpStep] = None

        if use_sp:
            sp_step_cfg, sp_outcome = run_candidate("sp")

            if sp_outcome is not None:
                sp_success = bool(sp_outcome.get("success", True))
                sp_top_level_success = bool(sp_outcome.get("top_level_success", True))

                if not sp_top_level_success:
                    self._on_sp_random_intervals_failure()

                if sp_success:
                    if best_outcome is None:
                        best_outcome = sp_outcome
                        best_step_cfg = sp_step_cfg
                    else:
                        used_kl = False
                        sp_kl = sp_outcome.get("kl_to_base")
                        best_kl = best_outcome.get("kl_to_base")

                        if sp_kl is not None and best_kl is not None:
                            used_kl = True
                            if sp_kl < best_kl - 1e-9:
                                best_outcome = sp_outcome
                                best_step_cfg = sp_step_cfg

                        if not used_kl:
                            if sp_outcome["nonzero"] < best_outcome["nonzero"]:
                                best_outcome = sp_outcome
                                best_step_cfg = sp_step_cfg
                            elif (
                                sp_outcome["nonzero"] == best_outcome["nonzero"]
                                and sp_outcome["Q"] > best_outcome["Q"]
                            ):
                                best_outcome = sp_outcome
                                best_step_cfg = sp_step_cfg

        infinity_mode = self.cfg.iterations is None

        if infinity_mode:
            def stuck(outcome: Optional[Dict[str, Any]]) -> bool:
                if outcome is None:
                    return False
                return (not outcome.get("success", True)) and (not outcome.get("had_multi_candidate", True))

            active_candidates = 0
            stuck_candidates = 0

            if use_up and up_outcome is not None:
                active_candidates += 1
                if stuck(up_outcome):
                    stuck_candidates += 1

            if use_sp and sp_outcome is not None:
                active_candidates += 1
                if stuck(sp_outcome):
                    stuck_candidates += 1

            if active_candidates > 0 and stuck_candidates == active_candidates:
                print(
                    "[PIPE] Infinity-Limit erreicht: UP/SP testen nur noch "
                    "Einzel-Gewichte/-Strukturen ohne Erfolg -> Pipeline beendet."
                )
                backbone.load_state_dict(common_state)
                return None, None, None

        if best_step_cfg is None or best_outcome is None:
            print(
                f"[PIPE] Kein gültiger Such-Step in Iteration {iteration_idx} "
                f"(alle Kandidaten unter QT_abs oder fehlerhaft) -> abbrechen"
            )
            backbone.load_state_dict(common_state)
            return None, None, None

        pruner: PrunerStep = best_outcome["pruner"]
        if pruner.last_state is None:
            backbone.load_state_dict(common_state)
            return None, None, None

        backbone.load_state_dict(pruner.last_state)

        total_pruned = int(best_outcome["total_pruned"])

        base_prunable = self.base_prunable_nonzero
        base_total = self.base_total_nonzero_overall

        if base_prunable is not None and base_prunable > 0:
            pct_pruned_prunable = 100.0 * float(total_pruned) / float(base_prunable)
            prunable_str = f"{pct_pruned_prunable:.2f}%"
        else:
            prunable_str = "n/a"

        if base_total is not None and base_total > 0:
            pct_pruned_total = 100.0 * float(total_pruned) / float(base_total)
            total_str = f"{pct_pruned_total:.2f}%"
        else:
            total_str = "n/a"

        kl_value = best_outcome.get("kl_to_base")
        kl_info = f", KL_to_base={kl_value:.6f}" if kl_value is not None else ""

        print(
            f"[PIPE] -> gewählt: {best_outcome['kind']} mit "
            f"Q={best_outcome['Q']:.4f}, "
            f"all remaining nonzero={int(best_outcome['nonzero'])}, "
            f"pruned in this step={int(best_outcome['step_pruned'])}, "
            f"pruned total in pipeline={total_pruned} "
            f"({prunable_str} der prunebaren in Pipeline, {total_str} aller ursprünglichen Nonzeros)"
            f"{kl_info}"
        )

        return best_step_cfg, pruner, best_outcome


    def _run_step(
        self,
        ctx: TabPFNContext,
        backbone: nn.Module,
        qt_abs: float,
        base_nonzero: int,
        prev_nonzero_iter: int,
        step_cfg: UpSpStep,
        from_runner: bool,
        apply_to_backbone: bool,
    ) -> Optional[Dict[str, Any]]:
        common_state: dict = PrunerUtils.snapshot_state_dict(backbone)
        backbone.load_state_dict(common_state)

        kind = step_cfg.kind.lower()

        seed_list = [int(step_cfg.seed)]

        if kind == "up":
            pruner = UnstructuredPruner()

            if (
                from_runner
                and step_cfg.intervals
                and step_cfg.seed is not None
            ):
                pruner.apply_intervals_from_runner(
                    ctx=ctx,
                    metric=self.cfg.metric,
                    average=self.cfg.qt_avg,
                    seed=int(step_cfg.seed),
                    interval_strings=step_cfg.intervals,
                )
            else:
                if self._up_current_num_intervals is None:
                    self._up_current_num_intervals = max(
                        1, int(self.cfg.up_num_intervals)
                    )

                if hasattr(self, "_up_attempts_remaining"):
                    pruner.attempts_remaining = self._up_attempts_remaining

                pruner.prune_random_intervals(
                    ctx=ctx,
                    qt_abs=qt_abs,
                    metric=self.cfg.metric,
                    average=self.cfg.qt_avg,
                    seeds=seed_list,
                    num_intervals=self._up_current_num_intervals,
                )

            chosen_kind = "UP"

        elif kind == "sp":
            pruner = StructuredPruner()

            if from_runner and step_cfg.intervals:
                pruner.apply_intervals_from_runner(
                    ctx=ctx,
                    metric=self.cfg.metric,
                    average=self.cfg.qt_avg,
                    seed=int(step_cfg.seed),
                    interval_strings=step_cfg.intervals,
                )
            else:
                if self._sp_current_num_intervals is None:
                    self._sp_current_num_intervals = max(
                        1, int(self.cfg.sp_num_intervals)
                    )

                if hasattr(self, "_sp_attempts_remaining"):
                    pruner.attempts_remaining = self._sp_attempts_remaining

                pruner.prune_random_intervals(
                    ctx=ctx,
                    qt_abs=qt_abs,
                    metric=self.cfg.metric,
                    average=self.cfg.qt_avg,
                    seeds=seed_list,
                    num_intervals=self._sp_current_num_intervals,
                )

            chosen_kind = "SP"
        else:
            raise ValueError(f"[PIPE] Unbekannter kind in Step: {step_cfg.kind}")

        Q_new = pruner.last_Q if pruner.last_Q is not None else float("-inf")
        t_new = pruner.last_t or 0.0
        nonzero_new = pruner.last_nonzero or prev_nonzero_iter

        had_multi_candidate = pruner.last_had_multi_candidate

        prefix = "[PIPE/RUNNER]" if from_runner else "[PIPE]"
        print(
            f"{prefix} {chosen_kind}: Q={Q_new:.4f}, "
            f"t={t_new:.3f}s, nonzero={nonzero_new}"
        )

        is_random_intervals_up = (kind == "up")
        is_random_intervals_sp = (kind == "sp")

        top_level_success = True
        if is_random_intervals_up or is_random_intervals_sp:
            top_level_success = pruner.last_top_level_success

        success_main = (Q_new >= qt_abs and pruner.last_state is not None)

        if not success_main:
            backbone.load_state_dict(common_state)

            print(
                f"{prefix} Schritt gilt als FEHLGESCHLAGEN "
                f"(Q={Q_new:.4f} < QT_abs={qt_abs:.4f} "
                f"oder state fehlt). kind={chosen_kind}"
            )

            if not (is_random_intervals_up or kind == "sp"):
                return None
            else:
                current_Q = float(Q_new)
                current_t = float(t_new)
                current_nonzero = int(prev_nonzero_iter)

                step_pruned = 0
                total_pruned = max(0, base_nonzero - current_nonzero)
                label = pruner.last_label or f"{chosen_kind}-STEP-{step_cfg.step}"

                meta: Dict[str, Any] = {}
                if from_runner:
                    meta = {
                        "runner": {
                            "step": step_cfg.step,
                            "kind": step_cfg.kind,
                            "seed": step_cfg.seed,
                            "intervals": step_cfg.intervals,
                        }
                    }

                return {
                    "pruner": pruner,
                    "kind": chosen_kind,
                    "label": label,
                    "Q": current_Q,
                    "t": current_t,
                    "nonzero": current_nonzero,
                    "step_pruned": step_pruned,
                    "total_pruned": total_pruned,
                    "meta": meta,
                    "success": False,
                    "top_level_success": top_level_success,
                    "had_multi_candidate": had_multi_candidate,
                    "kl_to_base": None,
                }

        current_Q = float(pruner.last_Q)
        current_t = float(pruner.last_t)
        current_nonzero = int(pruner.last_nonzero)

        kl_to_base: Optional[float] = None
        if self.base_val_proba is not None:
            try:
                backbone.load_state_dict(pruner.last_state)
                kl_to_base = PrunerUtils.kl_to_base(
                    ctx=ctx,
                    base_proba=self.base_val_proba,
                    eps=1e-12,
                )
            except Exception as exc:
                print(f"{prefix} Warnung: KL-Divergenz konnte nicht berechnet werden: {exc}")
                kl_to_base = None
            finally:
                backbone.load_state_dict(common_state)

        step_pruned: int = max(0, prev_nonzero_iter - current_nonzero)
        total_pruned: int = max(0, base_nonzero - current_nonzero)

        label = pruner.last_label or f"{chosen_kind}-STEP-{step_cfg.step}"

        if apply_to_backbone:
            backbone.load_state_dict(pruner.last_state)
            print(
                f"{prefix} -> übernommen: {chosen_kind} mit Q={current_Q:.4f}, "
                f"all remaining nonzero={current_nonzero}, "
                f"pruned in this iteration={step_pruned}, pruned total={total_pruned}"
            )
        else:
            backbone.load_state_dict(common_state)

        meta: Dict[str, Any] = {}
        if from_runner:
            meta = {
                "runner": {
                    "step": step_cfg.step,
                    "kind": step_cfg.kind,
                    "seed": step_cfg.seed,
                    "intervals": step_cfg.intervals,
                }
            }

        return {
            "pruner": pruner,
            "kind": chosen_kind,
            "label": label,
            "Q": current_Q,
            "t": current_t,
            "nonzero": current_nonzero,
            "step_pruned": step_pruned,
            "total_pruned": total_pruned,
            "meta": meta,
            "success": True,
            "top_level_success": top_level_success,
            "had_multi_candidate": had_multi_candidate,
            "kl_to_base": kl_to_base,
        }


    def get_runner_json(self) -> Dict[str, Any]:
        if self.last_result is None:
            raise RuntimeError("get_runner_json wurde aufgerufen, bevor die Pipeline gelaufen ist.")

        cfg = self.last_result.cfg

        effective_iterations: int = len(self.last_result.steps)

        parameters: Dict[str, Any] = {
            "openml_id": cfg.openml_id,
            "target_col": cfg.target_col,
            "metric": cfg.metric,
            "qt_pct": cfg.qt_pct,
            "pipeline_order": cfg.pipeline_order,
            "up_num_intervals": cfg.up_num_intervals,
            "up_num_seeds": cfg.up_num_seeds,
            "up_attempts_per_width": cfg.up_attempts_per_width,
            "sp_num_seeds": cfg.sp_num_seeds,
            "sp_num_intervals": cfg.sp_num_intervals,
            "sp_attempts_per_width": cfg.sp_attempts_per_width,
            "qt_avg": cfg.qt_avg,
            "test_size": cfg.test_size,
            "iterations": effective_iterations,
            "pruners": cfg.pruners,
        }

        pruned_transformer_blocks: Optional[Dict[str, Any]] = None
        tb = self.last_result.transformer_pruner
        if tb is not None:
            removed = tb.removed_indices
            block_count = tb.block_count

            if removed is not None or block_count is not None:
                pruned_transformer_blocks = {
                    "removed_indices": list(removed) if removed is not None else [],
                    "block_count": int(block_count) if block_count is not None else None,
                }

        up_sp_pipeline: List[Dict[str, Any]] = []
        for idx, step in enumerate(self.last_result.steps, start=1):
            if hasattr(step, "to_runner_step_dict"):
                step_dict = step.to_runner_step_dict(step_index=idx)
                cleaned = {
                    "step": step_dict.get("step", idx),
                    "kind": step_dict.get("kind"),
                    "seed": step_dict.get("seed"),
                    "intervals": step_dict.get("intervals", []),
                }
                up_sp_pipeline.append(cleaned)

        return {
            "parameters": parameters,
            "pruned_transformer_blocks": pruned_transformer_blocks,
            "up_sp_pipeline": up_sp_pipeline,
        }
