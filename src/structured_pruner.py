from __future__ import annotations
from typing import List, Tuple, Literal, Dict, Any

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from base_pruner import BasePruner

class StructuredPruner(BasePruner):

    def __init__(
        self,
        criterion: Literal["L1", "L2"] = "L1",
        epsilon: float = 1e-6,
        start_n: float = 1.0,
        max_pct: float = 99.0,
        verbose: bool = True,
    ):
        super().__init__(name="SP", verbose=verbose)
        self.criterion = criterion
        self.epsilon = epsilon
        self.start_n = start_n
        self.max_pct = max_pct

    # Hole die Module für das SP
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

    @classmethod
    def _structured_prune_amounts_global(
        cls,
        modules: List[nn.Module],
        n_percent: float,
    ) -> List[Tuple[nn.Module, int]]:
        remaining_total = 0
        per_mod_remaining = []
        # Sammle alle noch nicht 0 Strukturen
        for m in modules:
            r = cls._remaining_active_outputs_for_module(m)
            per_mod_remaining.append(r)
            remaining_total += r

        if remaining_total == 0:
            return [(m, 0) for m in modules]

        # Berechne die Anzahl der Strukturen welche genullt werden können abhängig von der Prozentanzahl
        frac = max(0.0, min(1.0, n_percent / 100.0))
        target_float = remaining_total * frac
        target_total = int(target_float)

        # Wenn frac zwar > 0 aber total bei 0 ist, dann soll ein Wert zwischen 0 und 1 geprunt werden
        # Ggf. haben wir 0.5% von 50. Dann sind das 0, also gehen wir auf mindestens 1
        if frac > 0.0 and target_total == 0:
            target_total = 1

        # Wenn kleiner 0, dann mach nichts
        if target_total <= 0:
            return [(m, 0) for m in modules]

        # Bestimme die Anzahl der Outputs von jedem Layer, welche geprunt werden sollen
        raw = [target_total * r / remaining_total for r in per_mod_remaining]

        # raw enthält floats. Wir können aber nicht z. B. 5,3 Outputs prunen, entwerder 5 oder 6.
        # Also runden wir nun hier auf ganze Zahlen
        assigned = [int(x) for x in raw]
        # Falls die gerundeten Zahlen nicht mehr mit der totalen Anzahl zusammen passen, müssen wir
        # den fehlenden Wert noch verteilen.
        remainder = target_total - sum(assigned)
        if remainder > 0:
            # Finde heraus, welcher Layer wie viel verloren hat
            fracs = [x - int(x) for x in raw]
            # Sortiere um herauszufinden, welcher Layer am ehesten noch einen Output mehr haben darf
            order = sorted(range(len(fracs)), key=lambda i: fracs[i], reverse=True)
            for i in order[:remainder]:
                assigned[i] += 1

        # Gibt die Layer mit der absoluten Anzahl an Outputs zurück, welche geprunt werden sollen
        return [(modules[i], assigned[i]) for i in range(len(modules))]

    # Entferne hier die Masken aus der Output Struktur, damit wir wieder nur die Gewichte haben
    @staticmethod
    def _bake_pruning_structured(modules: List[nn.Module]) -> None:
        for m in modules:
            if hasattr(m, "weight_mask"):
                prune.remove(m, "weight")

    # Setze bei genullten Gewichtsstrukturen auch den Bias auf 0
    # Den brauchen wir nicht mehr, wenn die gesamte Struktur dazu 0 ist
    @staticmethod
    def _zero_bias_for_pruned_outputs(m: nn.Module) -> None:
        if not hasattr(m, "bias") or not isinstance(m.bias, torch.Tensor):
            return
        if not hasattr(m, "weight_mask"):
            return
        W = m.weight
        M = m.weight_mask
        zeroed = (M.view(W.size(0), -1).sum(dim=1) == 0)
        with torch.no_grad():
            if m.bias.data.numel() == W.size(0):
                m.bias.data[zeroed] = 0.0

    def _apply_sp_mask_n_percent(
        self,
        backbone: nn.Module,
        n_percent: float,
        base_state: dict,
    ) -> int:
        backbone.load_state_dict(base_state)
        # Hole die Module, welche geprunt werden können
        modules = self._collect_structured_modules(backbone)
        if not modules:
            return 0
        # Bestimme pro Layer die absolute Anzahl der Outputs, welche geprunt werden sollen
        plan = self._structured_prune_amounts_global(modules, n_percent)
        total_to_remove = sum(k for _, k in plan)
        if total_to_remove <= 0:
            return 0
        pruned_units = 0
        for m, k in plan:
            if k <= 0:
                continue
            # Führe nun das tatsächliche pruning durch
            prune.ln_structured(
                m,
                name="weight",
                amount=k,
                n=(1 if self.criterion == "L1" else 2),
                dim=0,
            )
            # Wenn eine Struktur komplett 0 ist, dann braucht sie auch kein Bias mehr. Also diesen ggf. auch 0 setzen
            self._zero_bias_for_pruned_outputs(m)
            pruned_units += k
        # Entferne die Masken
        self._bake_pruning_structured(modules)
        return pruned_units

    def prune(
        self,
        ctx,
        qt_abs: float,
        metric: str,
        average: str = "macro",
    ) -> Tuple[dict, float, float, int, str, Dict[str, Any]]:
        clf = ctx.clf
        backbone = self._find_backbone_in_classifier(clf)

        modules = self._collect_structured_modules(backbone)
        total_structs = 0
        for m in modules:
            total_structs += self._remaining_active_outputs_for_module(m)

        if self.verbose:
            print(f"[SP] Strukturen (aktiv) initial: {total_structs} (Criterion={self.criterion})")

        base_state = self._snapshot_state_dict(backbone)
        Q0, t0 = self._evaluate_Q(ctx, metric, average)
        nonzero0 = self._count_nonzero_params(backbone)

        if self.verbose:
            print(f"[SP] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | t={t0:.3f}s | nonzero={nonzero0}")

        if total_structs == 0:
            # Nichts zu prunen
            label = f"SP(n≈0.00%, {self.criterion})"
            meta = {
                "n_label": 0.0,
                "history": [(0.0, Q0, nonzero0)],
                "total_structures": 0,
            }
            return base_state, Q0, t0, nonzero0, label, meta

        best_state = base_state
        best_Q = Q0
        best_t = t0
        last_good_n = 0.0
        history: List[Tuple[float, float, int]] = [(0.0, Q0, nonzero0)]

        n = float(self.start_n)
        while True:
            if n < self.epsilon or n >= self.max_pct:
                if self.verbose:
                    print(f"[SP] Abbruch: n={n:.6f}%")
                break

            # Führe das pruning auf das aktuelle backbone aus
            nulled = self._apply_sp_mask_n_percent(backbone, n, base_state)
            Q, dt = self._evaluate_Q(ctx, metric, average)
            nonzero = self._count_nonzero_params(backbone)
            history.append((n, Q, nonzero))

            if nulled < 1 or Q < qt_abs:
                if self.verbose:
                    print(f"[SP] Schritt verworfen @ n={n:.3f}% -> halbiere")
                n *= 0.5
                continue

            if self.verbose:
                print(f"[SP] OK @ n={n:.3f}%: Q={Q:.4f} | t={dt:.3f}s | nonzero={nonzero}")

            last_good_n = n
            best_Q = Q
            best_t = dt
            best_state = self._snapshot_state_dict(backbone)
            break

        backbone.load_state_dict(best_state)

        label = f"SP(n≈{last_good_n:.2f}%, {self.criterion})"
        meta: Dict[str, Any] = {
            "n_label": float(last_good_n),
            "history": history,
            "total_structures": total_structs,
        }

        nonzero_final = self._count_nonzero_params(backbone)

        return best_state, best_Q, best_t, nonzero_final, label, meta
