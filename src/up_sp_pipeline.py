from __future__ import annotations
import copy
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Literal

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from tabpfn_runtime import compute_quality

def _find_backbone_in_classifier(clf: object) -> nn.Module:
    for name in ("model", "backbone", "network", "transformer", "net", "torch_model"):
        m = getattr(clf, name, None)
        if isinstance(m, nn.Module):
            return m
    for k in dir(clf):
        v = getattr(clf, k, None)
        if isinstance(v, nn.Module):
            return v
    raise RuntimeError("Kein PyTorch-Backbone im TabPFNClassifier gefunden.")

def _snapshot_state_dict(module: nn.Module) -> dict:
    return copy.deepcopy(module.state_dict())

def _evaluate_Q(ctx, metric: str, average: str) -> Tuple[float, float]:
    t0 = time.perf_counter()
    q = compute_quality(ctx, metric=metric, average=average, verbose=False)
    dt = time.perf_counter() - t0
    return float(q.metric_value), dt

# Zähle die Anzahl nicht null Parameter. Das schließt auch andere Parameter außer
# der Gewichte ein. Beim Prunen wollen wir nur jene Parameter haben (Module), welche
# auch Gewichte sind. Beim erfassen aller Parameter sollten wir aber der vollständigkeit
# alle auch nicht Gewichte mitzählen.
def _count_nonzero_params(module: nn.Module) -> int:
    total = 0
    for p in module.parameters():
        if p is None:
            continue
        total += (p != 0).sum().item()
    return int(total)

# Diese Funktion geht durch alle module vom backbone und sucht sich jene aus,
# welche weight heißen. Das sind unsere Gewichte, welche wir dann auch prunen
# wollen. Diese werden dann auch von dieser Funktion returned.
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
def _bake_pruning(params_to_prune: List[Tuple[nn.Module, str]]) -> None:
    for m, name in params_to_prune:
        if hasattr(m, f"{name}_mask"):
            prune.remove(m, name)

# Hole die Module für das SP
def _collect_structured_modules(backbone: nn.Module) -> List[nn.Linear]:
    modules: List[nn.Linear] = []
    for m in backbone.modules():
        if isinstance(m, nn.Linear) and hasattr(m, "weight"):
            modules.append(m)
    return modules

def _remaining_active_outputs_for_module(m: nn.Module) -> int:
    W = m.weight
    mask = getattr(m, "weight_mask", None)
    if mask is not None:
        M = mask
    else:
        M = (W != 0).to(W.dtype)
    row_active = (M.view(W.size(0), -1).sum(dim=1) > 0)
    return int(row_active.sum().item())

def _structured_prune_amounts_global(
    modules: List[nn.Module],
    n_percent: float,
) -> List[Tuple[nn.Module, int]]:
    remaining_total = 0
    per_mod_remaining = []
    # Sammle alle noch nicht 0 Strukturen
    for m in modules:
        r = _remaining_active_outputs_for_module(m)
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

# Entferne hier die Masken aus der Output Strukur, damit wir wieder nur die Gewichte haben
def _bake_pruning_structured(modules: List[nn.Module]) -> None:
    for m in modules:
        if hasattr(m, "weight_mask"):
            prune.remove(m, "weight")

# Setze bei genullten Gewichtsstrukturen auch den Bias auf 0
# Den brauchen wir nicht mehr, wenn die gesamte Struktur dazu 0 ist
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

@dataclass
class UPResult:
    best_state: dict
    best_Q: float
    best_infer_time_s: float
    last_good_step_label: float
    history: List[Tuple[float, float, int]]

@dataclass
class SPResult:
    best_state: dict
    best_Q: float
    best_infer_time_s: float
    last_good_n: float
    used_criterion: Literal["L1", "L2"]
    history: List[Tuple[float, float, int]]
    total_structures: int

@dataclass
class PipelineResult:
    final_state: dict
    final_Q: float
    final_infer_time_s: float
    path: List[str]
    iterations: int
    checkpoints: List[dict]

def _apply_up_step_relative(backbone: nn.Module, step_pct: float) -> int:
    params_to_prune = _collect_prunable_params(backbone)
    remaining = _remaining_active_weights(params_to_prune)
    if remaining <= 0:
        return 0
    k = int(remaining * max(0.0, min(1.0, step_pct / 100.0)))
    if k <= 0:
        k = 1
    prune.global_unstructured(
        params_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=k,
    )
    _bake_pruning(params_to_prune)
    new_remaining = _remaining_active_weights(_collect_prunable_params(backbone))
    return int(remaining - new_remaining)

def run_unstructured_pruning(
    ctx,
    qt_abs: float,
    metric: str,
    average: str = "macro",
    step_pct: float = 10.0,
    max_steps: int = 100,
    verbose: bool = True,
) -> UPResult:
    clf = ctx.clf
    backbone = _find_backbone_in_classifier(clf)
    base_state = _snapshot_state_dict(backbone)
    Q0, t0 = _evaluate_Q(ctx, metric, average)
    nonzero0 = _count_nonzero_params(backbone)
    if verbose:
        print(f"[UP-REL] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | t={t0:.3f}s | nonzero={nonzero0}")
    best_Q = Q0
    best_t = t0
    best_step_label = 0.0
    history: List[Tuple[float, float, int]] = [(0.0, Q0, nonzero0)]
    step_idx = 1
    last_good_state = base_state
    while step_idx <= max_steps:
        removed = _apply_up_step_relative(backbone, step_pct)
        if removed < 1:
            if verbose:
                print(f"[UP-REL] Schritt {step_idx} ({step_pct:.1f}% vom Rest): keine zusätzlichen Gewichte")
            break
        t1 = time.perf_counter()
        qn = compute_quality(ctx, metric=metric, average=average, verbose=False)
        dt = time.perf_counter() - t1
        Qn = qn.metric_value
        nonzero = _count_nonzero_params(backbone)
        label = step_idx * step_pct
        history.append((label, Qn, nonzero))
        if verbose:
            print(f"[UP-REL] Schritt {step_idx} (+= {step_pct:.1f}% Rest) -> Q={Qn:.4f} | t={dt:.3f}s | nonzero={nonzero}")
        if Qn >= qt_abs:
            best_Q = Qn
            best_t = dt
            best_step_label = label
            last_good_state = _snapshot_state_dict(backbone)
            step_idx += 1
            continue
        else:
            if verbose:
                print(f"[UP-REL] Überlauf bei Schritt {step_idx} -> Rollback")
            backbone.load_state_dict(last_good_state)
            break
    backbone.load_state_dict(last_good_state)
    return UPResult(
        best_state=last_good_state,
        best_Q=best_Q,
        best_infer_time_s=best_t,
        last_good_step_label=best_step_label,
        history=history,
    )

def _apply_sp_mask_n_percent(
    backbone: nn.Module,
    n_percent: float,
    base_state: dict,
    criterion: Literal["L1", "L2"] = "L1",
) -> int:
    backbone.load_state_dict(base_state)
    # Hole die Module, welche geprunt werden können
    modules = _collect_structured_modules(backbone)
    if not modules:
        return 0
    # Bestimme pro Layer die absolute Anzahl der Outputs, welche geprunt werden sollen
    plan = _structured_prune_amounts_global(modules, n_percent)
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
            n=(1 if criterion == "L1" else 2),
            dim=0,
        )
        # Wenn eine Strukur komplett 0 ist, dann braucht sie auch kein Bias mehr. Also diesen ggf. auch 0 setzen
        _zero_bias_for_pruned_outputs(m)
        pruned_units += k
    # Entferne die Masken
    _bake_pruning_structured(modules)
    return pruned_units

def run_structured_pruning(
    ctx,
    qt_abs: float,
    epsilon: float,
    metric: str,
    average: str = "macro",
    criterion: Literal["L1", "L2"] = "L1",
    start_n: float = 1.0,
    max_pct: float = 99.0,
    verbose: bool = True,
) -> SPResult:
    clf = ctx.clf
    backbone = _find_backbone_in_classifier(clf)
    modules = _collect_structured_modules(backbone)
    total_structs = 0
    for m in modules:
        total_structs += _remaining_active_outputs_for_module(m)
    if verbose:
        print(f"[SP] Strukturen (aktiv) initial: {total_structs} (Criterion={criterion})")
    base_state = _snapshot_state_dict(backbone)
    Q0, t0 = _evaluate_Q(ctx, metric, average)
    nonzero0 = _count_nonzero_params(backbone)
    if verbose:
        print(f"[SP] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | t={t0:.3f}s | nonzero={nonzero0}")
    if total_structs == 0:
        return SPResult(
            best_state=base_state,
            best_Q=Q0,
            best_infer_time_s=t0,
            last_good_n=0.0,
            used_criterion=criterion,
            history=[(0.0, Q0, nonzero0)],
            total_structures=0,
        )
    best_state = base_state
    best_Q = Q0
    best_t = t0
    last_good_n = 0.0
    history: List[Tuple[float, float, int]] = [(0.0, Q0, nonzero0)]
    n = float(start_n)
    while True:
        if n < epsilon or n >= max_pct:
            if verbose:
                print(f"[SP] Abbruch: n={n:.6f}%")
            break
        # Führe das pruning auf das aktuelle backbone aus
        nulled = _apply_sp_mask_n_percent(backbone, n, base_state, criterion=criterion)
        Q, dt = _evaluate_Q(ctx, metric, average)
        nonzero = _count_nonzero_params(backbone)
        history.append((n, Q, nonzero))
        if nulled < 1 or Q < qt_abs:
            if verbose:
                print(f"[SP] Schritt verworfen @ n={n:.3f}% -> halbiere")
            n *= 0.5
            continue
        if verbose:
            print(f"[SP] OK @ n={n:.3f}%: Q={Q:.4f} | t={dt:.3f}s | nonzero={nonzero}")
        last_good_n = n
        best_Q = Q
        best_t = dt
        best_state = _snapshot_state_dict(backbone)
        break
    backbone.load_state_dict(best_state)
    return SPResult(
        best_state=best_state,
        best_Q=best_Q,
        best_infer_time_s=best_t,
        last_good_n=last_good_n,
        used_criterion=criterion,
        history=history,
        total_structures=total_structs,
    )

def up_sp_pipeline(
    ctx,
    qt_abs: float,
    epsilon: float,
    metric: str,
    average: str = "macro",
    sp_criterion: Literal["L1", "L2"] = "L1",
    max_outer_loops: int = 5,
    verbose: bool = True,
    up_step_pct: float = 10.0,
) -> PipelineResult:
    clf = ctx.clf
    backbone = _find_backbone_in_classifier(clf)
    current_Q, current_t = _evaluate_Q(ctx, metric, average)
    current_nonzero = _count_nonzero_params(backbone)
    path: List[str] = [f"BASE(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})"]
    checkpoints: List[dict] = []
    checkpoints.append({
        "label": "BASE",
        "kind": "BASE",
        "Q": current_Q,
        "t_infer": current_t,
        "nonzero": current_nonzero,
        "state": _snapshot_state_dict(backbone),
        "n_label": 0.0,
    })
    for it in range(1, max_outer_loops + 1):
        if verbose:
            print(f"\n[PIPE] Iteration {it}")

        # Erstelle Snapshot vom aktuellen Stand und lade diesen dann ins backbone
        common_state = _snapshot_state_dict(backbone)
        backbone.load_state_dict(common_state)

        # Wende UP auf aktuellen Stand an
        up_result = run_unstructured_pruning(
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
            step_pct=up_step_pct,
            verbose=verbose,
        )
        # Bei UP kann es mehrere erfolgreiche Stände geben
        # Nimm hier aber nur den mit bester Qualität
        Q_up = up_result.best_Q
        t_up = up_result.best_infer_time_s
        state_up = up_result.best_state
        backbone.load_state_dict(state_up)
        up_nonzero = _count_nonzero_params(backbone)
        if verbose:
            print(f"[PIPE] UP(rel): Q_up={Q_up:.4f}, t={t_up:.3f}s, steps≈{up_result.last_good_step_label:.1f}%, nonzero={up_nonzero}")

        # Zurück auf den gemeinsamen Startzustand
        backbone.load_state_dict(common_state)

        # Wende SP auf denselben Startzustand an
        sp_result = run_structured_pruning(
            ctx=ctx,
            qt_abs=qt_abs,
            epsilon=epsilon,
            metric=metric,
            average=average,
            criterion=sp_criterion,
            verbose=verbose,
        )
        Q_sp = sp_result.best_Q
        t_sp = sp_result.best_infer_time_s
        state_sp = sp_result.best_state
        backbone.load_state_dict(state_sp)
        sp_nonzero = _count_nonzero_params(backbone)
        if verbose:
            print(f"[PIPE] SP: Q_sp={Q_sp:.4f}, t={t_sp:.3f}s, n≈{sp_result.last_good_n:.3f}%, nonzero={sp_nonzero}")

        # Entscheidung: UP vs. SP nach Q
        choose_up = (Q_up >= Q_sp)
        chosen_Q = Q_up if choose_up else Q_sp
        chosen_t = t_up if choose_up else t_sp
        chosen_state = state_up if choose_up else state_sp
        chosen_nonzero = up_nonzero if choose_up else sp_nonzero
        step_tag = (
            f"UP({up_step_pct:.0f}% vom Rest ×≈{up_result.last_good_step_label/ up_step_pct:.0f})"
            if choose_up
            else f"SP(n≈{sp_result.last_good_n:.2f}%, {sp_criterion})"
        )
        if verbose:
            print(f"[PIPE] -> gewählt: {'UP' if choose_up else 'SP'} mit Q={chosen_Q:.4f}, nonzero={chosen_nonzero}")

        if chosen_Q < qt_abs:
            if verbose:
                print(f"[PIPE] Auswahl < QT_abs ({chosen_Q:.4f} < {qt_abs:.4f}) -> abbrechen")
            backbone.load_state_dict(common_state)
            break

        backbone.load_state_dict(chosen_state)
        current_Q = chosen_Q
        current_t = chosen_t
        current_nonzero = chosen_nonzero
        path.append(f"{step_tag}(Q={current_Q:.4f}, t={current_t:.3f}s, nonzero={current_nonzero})")
        checkpoints.append({
            "label": step_tag,
            "kind": "UP" if choose_up else "SP",
            "Q": current_Q,
            "t_infer": current_t,
            "nonzero": current_nonzero,
            "state": _snapshot_state_dict(backbone),
            "n_label": up_result.last_good_step_label if choose_up else float(sp_result.last_good_n),
        })
        if abs(current_Q - qt_abs) <= epsilon:
            if verbose:
                print(f"[PIPE] Ziel erreicht: |Q - QT_abs| ≤ ε")
            break

    final_state = _snapshot_state_dict(backbone)
    return PipelineResult(
        final_state=final_state,
        final_Q=current_Q,
        final_infer_time_s=current_t,
        path=path,
        iterations=len(path) - 1,
        checkpoints=checkpoints,
    )