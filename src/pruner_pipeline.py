from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any

import torch
import torch.nn as nn

from cli_config import RunConfig
from structured_pruner import StructuredPruner
from tabpfn_runtime import TabPFNContext
from unstructured_pruner import UnstructuredPruner
from pruner_utils import PrunerUtils
from enums import UPMode


@dataclass
class PipelineResult:
    final_state: dict
    final_Q: float
    final_infer_time_s: float
    path: List[str]
    iterations: int
    checkpoints: List[Dict[str, Any]]
    cfg: RunConfig


class PrunerPipeline:

    def __init__(self, cfg: RunConfig) -> None:
        self.cfg: RunConfig = cfg

    @staticmethod
    def _generate_random_seeds(n: int = 5) -> List[int]:
        return [
            int(torch.randint(0, 2**31 - 1, (1,)).item())
            for _ in range(n)
        ]

    @staticmethod
    def _default_random_candidate_pcts() -> List[float]:
        """
        Standard-Prozentwerte für RANDOM_FIXED (wie vorher im UP hinterlegt).
        """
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
        clf: nn.Module = ctx.clf
        backbone: nn.Module = PrunerUtils.find_backbone_in_classifier(clf)

        current_Q, current_t = PrunerUtils.evaluate_Q(ctx, metric, average)
        current_nonzero: int = PrunerUtils.count_nonzero_params(backbone)

        base_nonzero: int = current_nonzero

        path: List[str] = [
            f"BASE(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})"
        ]
        checkpoints: List[Dict[str, Any]] = []

        checkpoints.append(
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
            }
        )

        for it in range(1, max_outer_loops + 1):
            if verbose:
                print(f"\n[PIPE] Iteration {it}")

            prev_nonzero_iter: int = current_nonzero

            common_state: dict = PrunerUtils.snapshot_state_dict(backbone)
            backbone.load_state_dict(common_state)

            best_state: dict | None = None
            best_Q: float = float("-inf")
            best_t: float = 0.0
            best_nonzero: int = prev_nonzero_iter
            best_label: str = ""
            best_kind: str = ""
            best_n_label: float = 0.0

            seeds: List[int] = self._generate_random_seeds(
                n=self.cfg.up_num_seeds
            )

            up = UnstructuredPruner(verbose=True)
            sp = StructuredPruner(
                interval_width_pct=self.cfg.sp_interval_width_pct,
                num_seeds=self.cfg.sp_num_seeds,
                verbose=True,
            )

            if self.cfg.up_mode is not None:
                backbone.load_state_dict(common_state)

                up_kind = "UP"
                state_up: dict
                Q_up: float
                t_up: float
                nonzero_up: int
                label_up: str
                meta_up: Dict[str, Any]

                if self.cfg.up_mode == UPMode.L1:
                    state_up, Q_up, t_up, nonzero_up, label_up, meta_up = up.prune_l1(
                        ctx=ctx,
                        qt_abs=qt_abs,
                        metric=metric,
                        average=average,
                        step_pct=self.cfg.up_l1_step_pct,
                        max_steps=100,
                    )
                elif self.cfg.up_mode == UPMode.RANDOM_FIXED:
                    candidate_pcts = self._default_random_candidate_pcts()
                    state_up, Q_up, t_up, nonzero_up, label_up, meta_up = (
                        up.prune_random_fixed(
                            ctx=ctx,
                            qt_abs=qt_abs,
                            metric=metric,
                            average=average,
                            seeds=seeds,
                            candidate_pcts=candidate_pcts,
                        )
                    )
                elif self.cfg.up_mode == UPMode.RANDOM_INTERVALS:
                    state_up, Q_up, t_up, nonzero_up, label_up, meta_up = (
                        up.prune_random_intervals(
                            ctx=ctx,
                            qt_abs=qt_abs,
                            metric=metric,
                            average=average,
                            seeds=seeds,
                            step_pct=self.cfg.up_interval_width_pct,
                        )
                    )
                else:
                    raise ValueError(f"Unbekannter UPMode: {self.cfg.up_mode}")

                if verbose:
                    print(
                        f"[PIPE] {up_kind}: Q={Q_up:.4f}, t={t_up:.3f}s, nonzero={nonzero_up}"
                    )

                if Q_up > best_Q:
                    best_Q = Q_up
                    best_state = state_up
                    best_t = t_up
                    best_nonzero = nonzero_up
                    best_label = label_up
                    best_kind = up_kind
                    best_n_label = float(meta_up.get("n_label", 0.0))

            backbone.load_state_dict(common_state)
            (
                state_sp,
                Q_sp,
                t_sp,
                nonzero_sp,
                label_sp,
                meta_sp,
            ) = sp.prune(
                ctx=ctx,
                qt_abs=qt_abs,
                metric=metric,
                average=average,
            )

            if verbose:
                print(
                    f"[PIPE] SP: Q={Q_sp:.4f}, t={t_sp:.3f}s, nonzero={nonzero_sp}"
                )

            if Q_sp > best_Q:
                best_Q = Q_sp
                best_state = state_sp
                best_t = t_sp
                best_nonzero = nonzero_sp
                best_label = label_sp
                best_kind = "SP"
                best_n_label = float(meta_sp.get("n_label", 0.0))

            if best_Q < qt_abs or best_state is None:
                if verbose:
                    print(
                        f"[PIPE] Auswahl < QT_abs ({best_Q:.4f} < {qt_abs:.4f}) -> abbrechen"
                    )
                backbone.load_state_dict(common_state)
                break

            step_pruned: int = max(0, prev_nonzero_iter - best_nonzero)
            total_pruned: int = max(0, base_nonzero - best_nonzero)

            backbone.load_state_dict(best_state)
            current_Q = best_Q
            current_t = best_t
            current_nonzero = best_nonzero

            if verbose:
                print(
                    f"[PIPE] -> gewählt: {best_kind} mit Q={current_Q:.4f}, "
                    f"nonzero={current_nonzero}, "
                    f"pruned_step={step_pruned}, pruned_total={total_pruned}"
                )

            path.append(
                f"{best_label}(Q={current_Q:.4f}, t={current_t:.3f}s, "
                f"nonzero={current_nonzero}, "
                f"pruned_step={step_pruned}, pruned_total={total_pruned})"
            )
            checkpoints.append(
                {
                    "label": best_label,
                    "kind": best_kind,
                    "Q": current_Q,
                    "t_infer": current_t,
                    "nonzero": current_nonzero,
                    "state": PrunerUtils.snapshot_state_dict(backbone),
                    "n_label": best_n_label,
                    "pruned_step": step_pruned,
                    "pruned_total": total_pruned,
                }
            )

            if abs(current_Q - qt_abs) <= epsilon:
                if verbose:
                    print(f"[PIPE] Ziel erreicht: |Q - QT_abs| ≤ ε")
                break

        final_state: dict = PrunerUtils.snapshot_state_dict(backbone)
        return PipelineResult(
            final_state=final_state,
            final_Q=current_Q,
            final_infer_time_s=current_t,
            path=path,
            iterations=len(path) - 1,
            checkpoints=checkpoints,
            cfg=self.cfg,
        )
