from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Union

import torch
import torch.nn as nn

from cli_config import RunConfig, UpSpStep
from structured_pruner import StructuredPruner
from tabpfn_runtime import TabPFNContext
from unstructured_pruner import UnstructuredPruner
from pruner_utils import PrunerUtils
from enums import UPMode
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

    @staticmethod
    def _generate_random_seeds(n: int = 5) -> List[int]:
        return [int(torch.randint(0, 2**31 - 1, (1,)).item()) for _ in range(n)]

    @staticmethod
    def _default_random_candidate_pcts() -> List[float]:
        return [
            5,
            10,
            15,
            20,
            25,
            30,
            35,
            40,
            45,
            50,
            55,
            60,
            65,
            70,
            75,
            80,
            85,
            90,
        ]

    def run(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        epsilon: float,
        metric: str,
        average: str,
        max_outer_loops: int = 10,
        verbose: bool = True,
    ) -> PipelineResult:
        tb_pruner = TransformerBlockPruner(verbose=verbose)
        tb_pruner.run(
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
        )
        self.transformer_pruner = tb_pruner

        if getattr(self.cfg, "has_explicit_pipeline", False):
            result = self._run_with_explicit_pipeline(
                ctx=ctx,
                qt_abs=qt_abs,
                epsilon=epsilon,
                metric=metric,
                average=average,
                max_outer_loops=max_outer_loops,
                verbose=verbose,
                transformer_pruner=tb_pruner,
            )
        else:
            result = self._run_with_search(
                ctx=ctx,
                qt_abs=qt_abs,
                epsilon=epsilon,
                metric=metric,
                average=average,
                max_outer_loops=max_outer_loops,
                verbose=verbose,
                transformer_pruner=tb_pruner,
            )

        self.last_result = result
        return result


    def get_runner_json(self) -> Dict[str, Any]:
        if self.last_result is None:
            raise RuntimeError("get_runner_json wurde aufgerufen, bevor die Pipeline gelaufen ist.")

        cfg = self.last_result.cfg

        parameters: Dict[str, Any] = {
            "openml_id": cfg.openml_id,
            "target_col": cfg.target_col,
            "metric": cfg.metric,
            "qt_pct": cfg.qt_pct,
            "epsilon": cfg.epsilon,
            "up_mode": cfg.up_mode.value if getattr(cfg, "up_mode", None) is not None else None,
            "up_l1_step_pct": getattr(cfg, "up_l1_step_pct", None),
            "up_interval_width_pct": getattr(cfg, "up_interval_width_pct", None),
            "up_num_seeds": getattr(cfg, "up_num_seeds", None),
            "sp_interval_width_pct": getattr(cfg, "sp_interval_width_pct", None),
            "sp_num_seeds": getattr(cfg, "sp_num_seeds", None),
            "qt_avg": getattr(cfg, "qt_avg", None),
            "test_size": getattr(cfg, "test_size", None),
        }

        pruned_transformer_blocks: Optional[Dict[str, Any]] = None
        tb = self.last_result.transformer_pruner
        if tb is not None:
            removed = getattr(tb, "removed_indices", None)
            block_count = getattr(tb, "block_count", None)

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
                    "mode": step_dict.get("mode"),
                    "seed": step_dict.get("seed"),
                    "intervals": step_dict.get("intervals", []),
                }
                up_sp_pipeline.append(cleaned)

        return {
            "parameters": parameters,
            "pruned_transformer_blocks": pruned_transformer_blocks,
            "up_sp_pipeline": up_sp_pipeline,
        }

    def _run_with_search(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
        max_outer_loops: int,
        verbose: bool,
        transformer_pruner: Optional[TransformerBlockPruner],
    ) -> PipelineResult:
        clf: nn.Module = ctx.clf
        backbone: nn.Module = PrunerUtils.find_backbone_in_classifier(clf)

        current_Q, current_t = PrunerUtils.evaluate_Q(ctx, metric, average)
        current_nonzero: int = PrunerUtils.count_nonzero_params(backbone)

        base_nonzero: int = current_nonzero

        path: List[str] = [
            f"BASE(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})"
        ]
        steps: List[PrunerStep] = []

        checkpoints: List[Dict[str, Any]] = [
            {
                "label": "BASE",
                "kind": "BASE",
                "Q": current_Q,
                "t_infer": current_t,
                "nonzero": current_nonzero,
                "state": PrunerUtils.snapshot_state_dict(backbone),
                "n_label": 0.0,
                "pruned_step": 0,
                "pruned_total": 0,
                "meta": {},
            }
        ]

        for it in range(1, max_outer_loops + 1):
            if verbose:
                print(f"\n[PIPE] Iteration {it}")

            prev_nonzero_iter: int = current_nonzero

            common_state: dict = PrunerUtils.snapshot_state_dict(backbone)
            backbone.load_state_dict(common_state)

            best_pruner: Optional[PrunerStep] = None
            best_Q: float = float("-inf")
            best_t: float = 0.0
            best_nonzero: int = prev_nonzero_iter
            best_kind: str = ""

            seeds: List[int] = self._generate_random_seeds(n=self.cfg.up_num_seeds)

            # -------------------------------------------------
            # Unstructured Pruning (UP) – Kandidat 1
            # -------------------------------------------------
            if self.cfg.up_mode is not None:
                backbone.load_state_dict(common_state)

                up = UnstructuredPruner(verbose=True)

                if self.cfg.up_mode == UPMode.L1:
                    up.prune_l1(
                        ctx=ctx,
                        qt_abs=qt_abs,
                        metric=metric,
                        average=average,
                        step_pct=self.cfg.up_l1_step_pct,
                        max_steps=100,
                    )
                elif self.cfg.up_mode == UPMode.RANDOM_FIXED:
                    candidate_pcts = self._default_random_candidate_pcts()
                    up.prune_random_fixed(
                        ctx=ctx,
                        qt_abs=qt_abs,
                        metric=metric,
                        average=average,
                        seeds=seeds,
                        candidate_pcts=candidate_pcts,
                    )
                elif self.cfg.up_mode == UPMode.RANDOM_INTERVALS:
                    up.prune_random_intervals(
                        ctx=ctx,
                        qt_abs=qt_abs,
                        metric=metric,
                        average=average,
                        seeds=seeds,
                        step_pct=self.cfg.up_interval_width_pct,
                    )
                else:
                    raise ValueError(f"Unbekannter UPMode: {self.cfg.up_mode}")

                Q_up = up.last_Q if up.last_Q is not None else float("-inf")
                t_up = up.last_t or 0.0
                nonzero_up = up.last_nonzero or prev_nonzero_iter
                pruned_up_step = max(0, prev_nonzero_iter - nonzero_up)

                if verbose:
                    print(
                        f"[PIPE] UP: Q={Q_up:.4f}, "
                        f"t={t_up:.3f}s, nonzero={nonzero_up}, "
                        f"pruned_step={pruned_up_step}"
                    )

                if up.last_state is not None:
                    choose_up = False
                    if best_pruner is None:
                        choose_up = True
                    else:
                        # Primär: mehr geprunte Parameter (nonzero kleiner ist besser)
                        if nonzero_up < best_nonzero:
                            choose_up = True
                        # Bei gleicher Parameternzahl: besseres Q als Tie-Breaker
                        elif nonzero_up == best_nonzero and Q_up > best_Q:
                            choose_up = True

                    if choose_up:
                        best_Q = Q_up
                        best_t = t_up
                        best_nonzero = nonzero_up
                        best_pruner = up
                        best_kind = "UP"

            # -------------------------------------------------
            # Structured Pruning (SP) – Kandidat 2
            # -------------------------------------------------
            backbone.load_state_dict(common_state)
            sp = StructuredPruner(verbose=True)
            sp.prune(
                ctx=ctx,
                qt_abs=qt_abs,
                metric=metric,
                average=average,
                interval_width_pct=self.cfg.sp_interval_width_pct,
                seeds=None,
            )

            Q_sp = sp.last_Q if sp.last_Q is not None else float("-inf")
            t_sp = sp.last_t or 0.0
            nonzero_sp = sp.last_nonzero or prev_nonzero_iter
            pruned_sp_step = max(0, prev_nonzero_iter - nonzero_sp)

            if verbose:
                print(
                    f"[PIPE] SP: Q={Q_sp:.4f}, "
                    f"t={t_sp:.3f}s, nonzero={nonzero_sp}, "
                    f"pruned_step={pruned_sp_step}"
                )

            if sp.last_state is not None:
                choose_sp = False
                if best_pruner is None:
                    choose_sp = True
                else:
                    # Primär: mehr geprunte Parameter
                    if nonzero_sp < best_nonzero:
                        choose_sp = True
                    # Tie-Breaker: höheres Q
                    elif nonzero_sp == best_nonzero and Q_sp > best_Q:
                        choose_sp = True

                if choose_sp:
                    best_Q = Q_sp
                    best_t = t_sp
                    best_nonzero = nonzero_sp
                    best_pruner = sp
                    best_kind = "SP"

            # -------------------------------------------------
            # Abbruchbedingung (nur noch Qualitätsschwelle qt_abs)
            # -------------------------------------------------
            if best_pruner is None or best_pruner.last_state is None or best_Q < qt_abs:
                if verbose:
                    print(
                        f"[PIPE] Auswahl < QT_abs "
                        f"({best_Q:.4f} < {qt_abs:.4f}) -> abbrechen"
                    )
                backbone.load_state_dict(common_state)
                break

            step_pruned: int = max(0, prev_nonzero_iter - best_nonzero)
            total_pruned: int = max(0, base_nonzero - best_nonzero)

            backbone.load_state_dict(best_pruner.last_state)
            current_Q = float(best_pruner.last_Q)
            current_t = float(best_pruner.last_t)
            current_nonzero = int(best_pruner.last_nonzero)

            label = best_pruner.last_label or f"{best_kind}-STEP-{it}"

            if verbose:
                print(
                    f"[PIPE] -> gewählt: {best_kind} mit "
                    f"Q={current_Q:.4f}, "
                    f"all remaining nonzero={current_nonzero}, "
                    f"pruned in this step={step_pruned}, "
                    f"pruned total in pipeline={total_pruned}"
                )

            steps.append(best_pruner)
            path.append(
                f"{label}(Q={current_Q:.4f}, t={current_t:.3f}s, "
                f"nonzero={current_nonzero}, "
                f"pruned_step={step_pruned}, pruned_total={total_pruned})"
            )
            checkpoints.append(
                {
                    "label": label,
                    "kind": best_kind,
                    "Q": current_Q,
                    "t_infer": current_t,
                    "nonzero": current_nonzero,
                    "state": PrunerUtils.snapshot_state_dict(backbone),
                    "n_label": 0.0,
                    "pruned_step": step_pruned,
                    "pruned_total": total_pruned,
                    "meta": {},
                }
            )

            # kein epsilon-Check mehr – Q darf schwanken,
            # wir laufen bis qt_abs unterschritten wird oder max_outer_loops erreicht ist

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



    def _run_with_explicit_pipeline(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        epsilon: float,
        metric: str,
        average: str,
        max_outer_loops: int,
        verbose: bool,
        transformer_pruner: Optional[TransformerBlockPruner],
    ) -> PipelineResult:
        clf: nn.Module = ctx.clf
        backbone: nn.Module = PrunerUtils.find_backbone_in_classifier(clf)

        current_Q, current_t = PrunerUtils.evaluate_Q(ctx, metric, average)
        current_nonzero: int = PrunerUtils.count_nonzero_params(backbone)
        base_nonzero: int = current_nonzero

        path: List[str] = [
            f"BASE(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})"
        ]
        steps: List[PrunerStep] = []

        checkpoints: List[Dict[str, Any]] = [
            {
                "label": "BASE",
                "kind": "BASE",
                "Q": current_Q,
                "t_infer": current_t,
                "nonzero": current_nonzero,
                "state": PrunerUtils.snapshot_state_dict(backbone),
                "n_label": 0.0,
                "pruned_step": 0,
                "pruned_total": 0,
                "meta": {"from_runner": True},
            }
        ]

        if not self.cfg.up_sp_pipeline:
            final_state = PrunerUtils.snapshot_state_dict(backbone)
            return PipelineResult(
                final_state=final_state,
                final_Q=current_Q,
                final_infer_time_s=current_t,
                steps=steps,
                path=path,
                iterations=0,
                checkpoints=checkpoints,
                cfg=self.cfg,
                transformer_pruner=transformer_pruner,
            )

        for step_cfg in self.cfg.up_sp_pipeline:
            if len(steps) >= max_outer_loops:
                if verbose:
                    print(
                        f"[PIPE/RUNNER] max_outer_loops={max_outer_loops} erreicht -> abbrechen"
                    )
                break

            if step_cfg.seed is None:
                if verbose:
                    print(
                        f"[PIPE/RUNNER] Schritt {step_cfg.step} "
                        f"(kind={step_cfg.kind}, mode={step_cfg.mode}) ohne Seed -> übersprungen"
                    )
                continue

            if verbose:
                print(
                    f"\n[PIPE/RUNNER] Schritt {step_cfg.step}: "
                    f"kind={step_cfg.kind}, mode={step_cfg.mode}, seed={step_cfg.seed}"
                )

            prev_nonzero_iter: int = current_nonzero
            common_state: dict = PrunerUtils.snapshot_state_dict(backbone)
            backbone.load_state_dict(common_state)

            kind = step_cfg.kind.lower()
            mode = (step_cfg.mode or "").lower()
            seed_list = [int(step_cfg.seed)]

            pruner: PrunerStep

            if kind == "up":
                pruner = UnstructuredPruner(verbose=True)

                if not mode and self.cfg.up_mode is not None:
                    mode = {
                        UPMode.L1: "l1",
                        UPMode.RANDOM_FIXED: "random_fixed",
                        UPMode.RANDOM_INTERVALS: "random_intervals",
                    }.get(self.cfg.up_mode, "").lower()

                if mode == "l1":
                    pruner.prune_l1(
                        ctx=ctx,
                        qt_abs=qt_abs,
                        metric=metric,
                        average=average,
                        step_pct=self.cfg.up_l1_step_pct,
                        max_steps=100,
                    )
                elif mode == "random_fixed":
                    candidate_pcts = self._default_random_candidate_pcts()
                    pruner.prune_random_fixed(
                        ctx=ctx,
                        qt_abs=qt_abs,
                        metric=metric,
                        average=average,
                        seeds=seed_list,
                        candidate_pcts=candidate_pcts,
                    )
                elif mode == "random_intervals":
                    pruner.prune_random_intervals(
                        ctx=ctx,
                        qt_abs=qt_abs,
                        metric=metric,
                        average=average,
                        seeds=seed_list,
                        step_pct=self.cfg.up_interval_width_pct,
                    )
                else:
                    raise ValueError(
                        f"[PIPE/RUNNER] Unbekannter UP-Mode in Pipeline: {mode}"
                    )
                chosen_kind = "UP"

            elif kind == "sp":
                pruner = StructuredPruner(verbose=True)
                pruner.prune(
                    ctx=ctx,
                    qt_abs=qt_abs,
                    metric=metric,
                    average=average,
                    interval_width_pct=self.cfg.sp_interval_width_pct,
                    seeds=seed_list,
                )
                chosen_kind = "SP"
            else:
                raise ValueError(
                    f"[PIPE/RUNNER] Unbekannter kind in Pipeline: {step_cfg.kind}"
                )

            Q_new = pruner.last_Q if pruner.last_Q is not None else float("-inf")
            t_new = pruner.last_t or 0.0
            nonzero_new = pruner.last_nonzero or prev_nonzero_iter

            if verbose:
                print(
                    f"[PIPE/RUNNER] {chosen_kind}: Q={Q_new:.4f}, "
                    f"t={t_new:.3f}s, nonzero={nonzero_new}"
                )

            if Q_new < qt_abs or pruner.last_state is None:
                if verbose:
                    print(
                        f"[PIPE/RUNNER] Schritt-Q < QT_abs "
                        f"({Q_new:.4f} < {qt_abs:.4f}) -> abbrechen"
                    )
                backbone.load_state_dict(common_state)
                break

            backbone.load_state_dict(pruner.last_state)
            current_Q = float(pruner.last_Q)
            current_t = float(pruner.last_t)
            current_nonzero = int(pruner.last_nonzero)

            step_pruned: int = max(0, prev_nonzero_iter - current_nonzero)
            total_pruned: int = max(0, base_nonzero - current_nonzero)

            label = pruner.last_label or f"{chosen_kind}-STEP-{step_cfg.step}"

            if verbose:
                print(
                    f"[PIPE/RUNNER] -> übernommen: {chosen_kind} mit Q={current_Q:.4f}, "
                    f"remaining nonzero={current_nonzero}, "
                    f"pruned_step={step_pruned}, pruned_total={total_pruned}"
                )

            meta = {
                "runner": {
                    "step": step_cfg.step,
                    "kind": step_cfg.kind,
                    "mode": step_cfg.mode,
                    "seed": step_cfg.seed,
                    "intervals": step_cfg.intervals,
                }
            }

            steps.append(pruner)
            path.append(
                f"{label}(Q={current_Q:.4f}, t={current_t:.3f}s, "
                f"nonzero={current_nonzero}, "
                f"pruned_step={step_pruned}, pruned_total={total_pruned})"
            )
            checkpoints.append(
                {
                    "label": label,
                    "kind": chosen_kind,
                    "Q": current_Q,
                    "t_infer": current_t,
                    "nonzero": current_nonzero,
                    "state": PrunerUtils.snapshot_state_dict(backbone),
                    "n_label": 0.0,
                    "pruned_step": step_pruned,
                    "pruned_total": total_pruned,
                    "meta": meta,
                }
            )

            if abs(current_Q - qt_abs) <= epsilon:
                if verbose:
                    print("[PIPE/RUNNER] Ziel erreicht: |Q - QT_abs| ≤ ε")
                break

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
