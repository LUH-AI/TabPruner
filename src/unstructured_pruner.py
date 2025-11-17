from __future__ import annotations
from typing import List, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from base_pruner import BasePruner

class UnstructuredPruner(BasePruner):

    def __init__(
        self,
        step_pct: float = 10.0,
        max_steps: int = 100,
        verbose: bool = True,
    ):
        super().__init__(name="UP", verbose=verbose)
        self.step_pct = step_pct
        self.max_steps = max_steps

    # Diese Funktion geht durch alle module vom backbone und sucht sich jene aus,
    # welche weight heißen. Das sind unsere Gewichte, welche wir dann auch prunen
    # wollen. Diese werden dann auch von dieser Funktion returned.
    @staticmethod
    def _collect_prunable_params(backbone: nn.Module):
        params = []
        for m in backbone.modules():
            w = getattr(m, "weight", None)
            if isinstance(w, torch.Tensor) and w.dim() > 1:
                params.append((m, "weight"))
        return params

    # Hole die mask der jeweiligen Gewichte. Die Mask enthält Werte 0 oder 1
    # 1 zeigt ein aktives Gewicht an. 0 zeigt ein deaktiviertes Gewicht an.
    # Die Anzahl von 1 in der Mask ist dann die Anzahl der aktiven Gewichte
    @staticmethod
    def _remaining_active_weights(params_to_prune: List[Tuple[nn.Module, str]]) -> int:
        remaining = 0
        for m, name in params_to_prune:
            mask = getattr(m, f"{name}_mask", None)
            if mask is not None:
                remaining += int(mask.sum().item())
            else:
                w = getattr(m, name).detach()
                remaining += int((w != 0).sum().item())
        return remaining

    # Entferne die mask aus dem Gewichte objekt, damit nicht immer origin * mask
    # gerechnet werden muss und wir wieder die normalen Gewichte nutzen können
    @staticmethod
    def _bake_pruning(params_to_prune: List[Tuple[nn.Module, str]]) -> None:
        for m, name in params_to_prune:
            if hasattr(m, f"{name}_mask"):
                prune.remove(m, name)

    def _apply_up_step_relative(self, backbone: nn.Module) -> int:
        params_to_prune = self._collect_prunable_params(backbone)
        remaining = self._remaining_active_weights(params_to_prune)
        if remaining <= 0:
            return 0
        k = int(remaining * max(0.0, min(1.0, self.step_pct / 100.0)))
        if k <= 0:
            k = 1
        prune.global_unstructured(
            params_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=k,
        )
        self._bake_pruning(params_to_prune)
        new_remaining = self._remaining_active_weights(self._collect_prunable_params(backbone))
        return int(remaining - new_remaining)

    def prune(
        self,
        ctx,
        qt_abs: float,
        metric: str,
        average: str = "macro",
    ) -> Tuple[dict, float, float, int, str, Dict[str, Any]]:
        clf = ctx.clf
        backbone = self._find_backbone_in_classifier(clf)
        base_state = self._snapshot_state_dict(backbone)

        Q0, t0 = self._evaluate_Q(ctx, metric, average)
        nonzero0 = self._count_nonzero_params(backbone)
        if self.verbose:
            print(f"[UP-REL] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | t={t0:.3f}s | nonzero={nonzero0}")

        best_Q = Q0
        best_t = t0
        best_step_label = 0.0
        history: List[Tuple[float, float, int]] = [(0.0, Q0, nonzero0)]

        step_idx = 1
        last_good_state = base_state

        while step_idx <= self.max_steps:
            removed = self._apply_up_step_relative(backbone)
            if removed < 1:
                if self.verbose:
                    print(f"[UP-REL] Schritt {step_idx} ({self.step_pct:.1f}% vom Rest): keine zusätzlichen Gewichte")
                break

            # Qualität und Zeit nach diesem Pruning-Schritt messen
            Qn, dt = self._evaluate_Q(ctx, metric, average)
            nonzero = self._count_nonzero_params(backbone)
            label = step_idx * self.step_pct
            history.append((label, Qn, nonzero))

            if self.verbose:
                print(f"[UP-REL] Schritt {step_idx} (+= {self.step_pct:.1f}% Rest) -> Q={Qn:.4f} | t={dt:.3f}s | nonzero={nonzero}")

            if Qn >= qt_abs:
                best_Q = Qn
                best_t = dt
                best_step_label = label
                last_good_state = self._snapshot_state_dict(backbone)
                step_idx += 1
                continue
            else:
                if self.verbose:
                    print(f"[UP-REL] Überlauf bei Schritt {step_idx} -> Rollback")
                backbone.load_state_dict(last_good_state)
                break

        backbone.load_state_dict(last_good_state)

        # Label und Meta für die Pipeline
        step_tag = f"UP({self.step_pct:.0f}% vom Rest ×≈{best_step_label / self.step_pct:.0f})"
        meta: Dict[str, Any] = {
            "n_label": float(best_step_label),
            "history": history,
        }

        nonzero_final = self._count_nonzero_params(backbone)

        return last_good_state, best_Q, best_t, nonzero_final, step_tag, meta
