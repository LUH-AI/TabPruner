from __future__ import annotations
from dataclasses import dataclass
from typing import List

from base_pruner import BasePruner


@dataclass
class PipelineResult:
    final_state: dict
    final_Q: float
    final_infer_time_s: float
    path: List[str]
    iterations: int
    checkpoints: List[dict]


class PrunerPipeline:

    def __init__(self, pruners: List[BasePruner]):
        self.pruners = pruners

    def run(
        self,
        ctx,
        qt_abs: float,
        epsilon: float,
        metric: str,
        average: str = "macro",
        max_outer_loops: int = 5,
        verbose: bool = True,
    ) -> PipelineResult:
        clf = ctx.clf
        backbone = BasePruner._find_backbone_in_classifier(clf)

        current_Q, current_t = BasePruner._evaluate_Q(ctx, metric, average)
        current_nonzero = BasePruner._count_nonzero_params(backbone)
        path: List[str] = [f"BASE(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})"]
        checkpoints: List[dict] = []
        checkpoints.append({
            "label": "BASE",
            "kind": "BASE",
            "Q": current_Q,
            "t_infer": current_t,
            "nonzero": current_nonzero,
            "state": BasePruner._snapshot_state_dict(backbone),
            "n_label": 0.0,
        })

        for it in range(1, max_outer_loops + 1):
            if verbose:
                print(f"\n[PIPE] Iteration {it}")

            # Erstelle Snapshot vom aktuellen Stand
            common_state = BasePruner._snapshot_state_dict(backbone)
            backbone.load_state_dict(common_state)

            best_state = None
            best_Q = float("-inf")
            best_t = 0.0
            best_nonzero = 0
            best_label = ""
            best_kind = ""
            best_n_label = 0.0

            # Probiere alle Pruner von demselben Startzustand aus
            for pruner in self.pruners:
                backbone.load_state_dict(common_state)
                state, Q, t_infer, nonzero, label, meta = pruner.prune(
                    ctx=ctx,
                    qt_abs=qt_abs,
                    metric=metric,
                    average=average,
                )

                if verbose:
                    print(f"[PIPE] {pruner.name}: Q={Q:.4f}, t={t_infer:.3f}s, nonzero={nonzero}")

                if Q > best_Q:
                    best_Q = Q
                    best_state = state
                    best_t = t_infer
                    best_nonzero = nonzero
                    best_label = label
                    best_kind = pruner.name
                    best_n_label = float(meta.get("n_label", 0.0))

            # Falls beste Option trotzdem unter QT_abs -> abbrechen
            if best_Q < qt_abs:
                if verbose:
                    print(f"[PIPE] Auswahl < QT_abs ({best_Q:.4f} < {qt_abs:.4f}) -> abbrechen")
                backbone.load_state_dict(common_state)
                break

            # Übernehme den besten Kandidaten als neuen Zustand
            backbone.load_state_dict(best_state)
            current_Q = best_Q
            current_t = best_t
            current_nonzero = best_nonzero

            if verbose:
                print(f"[PIPE] -> gewählt: {best_kind} mit Q={current_Q:.4f}, nonzero={current_nonzero}")

            path.append(f"{best_label}(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})")
            checkpoints.append({
                "label": best_label,
                "kind": best_kind,
                "Q": current_Q,
                "t_infer": current_t,
                "nonzero": current_nonzero,
                "state": BasePruner._snapshot_state_dict(backbone),
                "n_label": best_n_label,
            })

            if abs(current_Q - qt_abs) <= epsilon:
                if verbose:
                    print(f"[PIPE] Ziel erreicht: |Q - QT_abs| ≤ ε")
                break

        final_state = BasePruner._snapshot_state_dict(backbone)
        return PipelineResult(
            final_state=final_state,
            final_Q=current_Q,
            final_infer_time_s=current_t,
            path=path,
            iterations=len(path) - 1,
            checkpoints=checkpoints,
        )
