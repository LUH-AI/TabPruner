from __future__ import annotations
import copy
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Literal

import torch
import torch.nn as nn

from tabpfn_runtime import compute_quality


# ---------------------------------------------------------------------------
# gemeinsame Helfer
# ---------------------------------------------------------------------------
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


def _load_state_dict(module: nn.Module, state: dict) -> None:
    module.load_state_dict(state)


def _evaluate_Q(ctx, metric: str, average: str) -> Tuple[float, float]:
    t0 = time.perf_counter()
    q = compute_quality(ctx, metric=metric, average=average, verbose=False)
    dt = time.perf_counter() - t0
    return float(q.metric_value), dt


def _count_nonzero_params(module: nn.Module) -> int:
    total = 0
    for p in module.parameters():
        if p is None:
            continue
        total += (p != 0).sum().item()
    return int(total)


def _collect_prunable_params(backbone: nn.Module):
    items = []
    for mod in backbone.modules():
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.dim() > 1:
            items.append((mod, "weight"))
    return items


def _flatten_weights(items):
    flats, sizes = [], []
    for mod, p_name in items:
        w = getattr(mod, p_name).detach().view(-1)
        flats.append(w)
        sizes.append(w.numel())
    if not flats:
        return torch.empty(0), []
    flat = torch.cat(flats)
    ranges, s = [], 0
    for n in sizes:
        ranges.append((s, s + n))
        s += n
    return flat, ranges


# ---------------------------------------------------------------------------
# Datenklassen
# ---------------------------------------------------------------------------
@dataclass
class UPResult:
    best_state: dict
    best_Q: float
    best_infer_time_s: float
    last_good_n: float
    # wenn wir überhaupt ein schlechtes n gesehen haben
    first_bad_n: Optional[float]
    # (percent, Q, nonzero)
    history: List[Tuple[float, float, int]]


@dataclass(frozen=True)
class StructureUnit:
    module: nn.Module
    kind: Literal["linear_out", "conv2d_out"]
    index: int
    score: float
    param_name: str
    shape: torch.Size


@dataclass
class SPResult:
    best_state: dict
    best_Q: float
    best_infer_time_s: float
    last_good_n: float
    used_criterion: Literal["L1", "L2"]
    # (percent, Q, nonzero)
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


# ---------------------------------------------------------------------------
# fester UP mit „Fenster“-Modus
# ---------------------------------------------------------------------------
def _apply_up_mask_fixed(
    backbone: nn.Module,
    items,
    ranges,
    sorted_idx_asc: torch.Tensor,
    n_pct: float,
    base_state: dict,
) -> int:
    _load_state_dict(backbone, base_state)

    total = sorted_idx_asc.numel()
    if total == 0:
        return 0

    k = int(total * max(0.0, min(1.0, n_pct / 100.0)))
    if k <= 0:
        return 0

    keep = torch.ones(total, dtype=torch.bool)
    keep[sorted_idx_asc[:k]] = False

    for (mod, p_name), (a, b) in zip(items, ranges):
        w = getattr(mod, p_name)
        local = keep[a:b].view_as(w.data)
        w.data = w.data * local

    return int((~keep).sum().item())


def run_unstructured_pruning_fixed_steps(
    ctx,
    qt_abs: float,
    metric: str,
    average: str = "macro",
    step_pct: float = 10.0,
    max_pct: float = 100.0,
    verbose: bool = True,
    # NEU: wenn gesetzt, laufen wir feiner zwischen low und high in 1%-Schritten
    narrow_window: Optional[Tuple[float, float]] = None,
) -> UPResult:
    """
    Zwei Modi:
    - normal: 10%, 20%, 30%, ...
    - narrow: wir wissen aus vorheriger Iteration, dass low ok war und high nicht,
      dann testen wir low+1, low+2, ..., high-1
    """
    clf = ctx.clf
    backbone = _find_backbone_in_classifier(clf)

    base_state = _snapshot_state_dict(backbone)
    items = _collect_prunable_params(backbone)
    flat, ranges = _flatten_weights(items)

    if flat.numel() == 0:
        q0, t0 = _evaluate_Q(ctx, metric, average)
        nonzero0 = _count_nonzero_params(backbone)
        return UPResult(
            best_state=base_state,
            best_Q=q0,
            best_infer_time_s=t0,
            last_good_n=0.0,
            first_bad_n=None,
            history=[(0.0, q0, nonzero0)],
        )

    importance = flat.abs()
    order = torch.argsort(importance, dim=0, descending=False)

    q0, t0 = _evaluate_Q(ctx, metric, average)
    nonzero0 = _count_nonzero_params(backbone)
    if verbose:
        mode_txt = "NARROW" if narrow_window else "FIXED"
        print(f"[UP-{mode_txt}] Q0={q0:.4f} | QT_abs={qt_abs:.4f} | t={t0:.3f}s | nonzero={nonzero0}")

    best_state = base_state
    best_Q = q0
    best_t = t0
    best_n = 0.0
    first_bad_n: Optional[float] = None
    history: List[Tuple[float, float, int]] = [(0.0, q0, nonzero0)]

    if narrow_window is None:
        # normaler Modus: 10%, 20%, ...
        n = step_pct
        while n <= max_pct + 1e-6:
            nulled = _apply_up_mask_fixed(backbone, items, ranges, order, n, base_state)
            if nulled < 1:
                if verbose:
                    print(f"[UP-FIXED] n={n:.1f}% -> keine Gewichte genullt, überspringe")
                n += step_pct
                continue

            t1 = time.perf_counter()
            qn = compute_quality(ctx, metric=metric, average=average, verbose=False)
            dt = time.perf_counter() - t1
            Qn = qn.metric_value
            nonzero = _count_nonzero_params(backbone)
            history.append((n, Qn, nonzero))

            if verbose:
                print(f"[UP-FIXED] n={n:.1f}% -> Q={Qn:.4f} | t={dt:.3f}s | nonzero={nonzero}")

            if Qn >= qt_abs:
                # gültig -> merken
                if (n > best_n) or (n == best_n and Qn > best_Q):
                    best_n = n
                    best_Q = Qn
                    best_t = dt
                    best_state = _snapshot_state_dict(backbone)
                n += step_pct
            else:
                # hier merken wir uns, wo es schlecht wurde
                first_bad_n = n
                if verbose:
                    print(
                        f"[UP-FIXED] Überlauf bei n={n:.1f}% (Q={Qn:.4f} < QT_abs={qt_abs:.4f}) -> Iteration beendet"
                    )
                break
    else:
        # Fenster-Modus: z. B. (20, 30) -> 21, 22, ..., 29
        low, high = narrow_window
        start = int(low) + 1
        end = int(high)       # high selbst war ja schlecht
        for n in range(start, end):
            n_float = float(n)
            nulled = _apply_up_mask_fixed(backbone, items, ranges, order, n_float, base_state)
            if nulled < 1:
                if verbose:
                    print(f"[UP-NARROW] n={n_float:.1f}% -> keine Gewichte genullt, überspringe")
                continue

            t1 = time.perf_counter()
            qn = compute_quality(ctx, metric=metric, average=average, verbose=False)
            dt = time.perf_counter() - t1
            Qn = qn.metric_value
            nonzero = _count_nonzero_params(backbone)
            history.append((n_float, Qn, nonzero))

            if verbose:
                print(f"[UP-NARROW] n={n_float:.1f}% -> Q={Qn:.4f} | t={dt:.3f}s | nonzero={nonzero}")

            if Qn >= qt_abs:
                if (n_float > best_n) or (n_float == best_n and Qn > best_Q):
                    best_n = n_float
                    best_Q = Qn
                    best_t = dt
                    best_state = _snapshot_state_dict(backbone)
            else:
                # im narrow-Modus können wir auch merken, wo es wieder schlecht wird
                if first_bad_n is None:
                    first_bad_n = n_float
                break

    _load_state_dict(backbone, best_state)
    return UPResult(
        best_state=best_state,
        best_Q=best_Q,
        best_infer_time_s=best_t,
        last_good_n=best_n,
        first_bad_n=first_bad_n,
        history=history,
    )


# ---------------------------------------------------------------------------
# Structured Pruning
# ---------------------------------------------------------------------------
def _collect_structures_with_scores(
    backbone: nn.Module,
    criterion: Literal["L1", "L2"] = "L1",
) -> List[StructureUnit]:
    units: List[StructureUnit] = []
    for m in backbone.modules():
        if isinstance(m, nn.Linear) and hasattr(m, "weight") and m.weight is not None:
            W = m.weight.detach()
            if W.dim() == 2 and W.size(0) > 0:
                if criterion == "L1":
                    scores = W.abs().sum(dim=1)
                else:
                    scores = torch.sqrt((W * W).sum(dim=1))
                for i in range(W.size(0)):
                    units.append(
                        StructureUnit(
                            module=m,
                            kind="linear_out",
                            index=i,
                            score=float(scores[i].cpu()),
                            param_name="weight",
                            shape=W.shape,
                        )
                    )
        elif isinstance(m, nn.Conv2d) and hasattr(m, "weight") and m.weight is not None:
            W = m.weight.detach()
            if W.dim() == 4 and W.size(0) > 0:
                if criterion == "L1":
                    scores = W.abs().view(W.size(0), -1).sum(dim=1)
                else:
                    scores = torch.sqrt((W * W).view(W.size(0), -1).sum(dim=1))
                for i in range(W.size(0)):
                    units.append(
                        StructureUnit(
                            module=m,
                            kind="conv2d_out",
                            index=i,
                            score=float(scores[i].cpu()),
                            param_name="weight",
                            shape=W.shape,
                        )
                    )
    units.sort(key=lambda u: u.score)
    return units


def _apply_sp_mask_n_percent(
    backbone: nn.Module,
    units_sorted: List[StructureUnit],
    n_percent: float,
    base_state: dict,
) -> int:
    _load_state_dict(backbone, base_state)
    total = len(units_sorted)
    if total == 0:
        return 0
    k = int(total * max(0.0, min(1.0, n_percent / 100.0)))
    if k <= 0:
        return 0
    nulled = 0
    for u in units_sorted[:k]:
        W = getattr(u.module, u.param_name)
        if u.kind == "linear_out":
            W.data[u.index, :].zero_()
            if hasattr(u.module, "bias") and isinstance(u.module.bias, torch.Tensor):
                if u.module.bias.data.numel() == W.size(0):
                    u.module.bias.data[u.index] = 0.0
        elif u.kind == "conv2d_out":
            W.data[u.index, :, :, :].zero_()
            if hasattr(u.module, "bias") and isinstance(u.module.bias, torch.Tensor):
                if u.module.bias.data.numel() == W.size(0):
                    u.module.bias.data[u.index] = 0.0
        nulled += 1
    return nulled


def run_structured_pruning(
    ctx,
    qt_abs: float,
    epsilon: float,
    metric: str,
    average: str = "macro",
    criterion: Literal["L1", "L2"] = "L1",
    start_n: float = 1.0,
    start_k: float = 1.0,
    max_pct: float = 99.0,
    verbose: bool = True,
) -> SPResult:
    clf = ctx.clf
    backbone = _find_backbone_in_classifier(clf)

    units_sorted = _collect_structures_with_scores(backbone, criterion=criterion)
    total = len(units_sorted)
    if verbose:
        print(f"[SP] Strukturen erfasst: {total} (Criterion={criterion})")

    base_state = _snapshot_state_dict(backbone)
    Q0, t0 = _evaluate_Q(ctx, metric, average)
    nonzero0 = _count_nonzero_params(backbone)
    if verbose:
        print(f"[SP] Q0={Q0:.4f} | QT_abs={qt_abs:.4f} | t={t0:.3f}s | nonzero={nonzero0}")

    if total == 0:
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
    k = float(start_k)

    def try_n(n_pct: float) -> Tuple[float, float, int, int]:
        nulled = _apply_sp_mask_n_percent(backbone, units_sorted, n_pct, base_state)
        Q, dt = _evaluate_Q(ctx, metric, average)
        nonzero = _count_nonzero_params(backbone)
        history.append((n_pct, Q, nonzero))
        return Q, dt, nulled, nonzero

    while True:
        if k < epsilon or n <= 0 or n >= max_pct:
            if verbose:
                print(f"[SP] Abbruch: k={k:.6f}, n={n:.3f}%")
            break

        Q, dt, nulled, nonzero = try_n(n)
        if nulled < 1:
            if verbose:
                print(f"[SP] Abbruch: keine zusätzlichen Strukturen bei n={n:.3f}%")
            break

        if Q >= qt_abs:
            if verbose:
                print(f"[SP] OK @ n={n:.3f}%: Q={Q:.4f} | t={dt:.3f}s | nonzero={nonzero}")

            last_good_n = n

            if Q > best_Q:
                best_Q = Q
                best_t = dt
                best_state = _snapshot_state_dict(backbone)

            if abs(Q - qt_abs) <= epsilon:
                break

            n = n + k
            k *= 2.0
        else:
            if verbose:
                print(f"[SP] Überlauf @ n={n:.3f}%: Q={Q:.4f} < QT_abs={qt_abs:.4f}")
            n = last_good_n + 1.0
            Q, dt, _, nonzero = try_n(n)
            if Q >= qt_abs:
                last_good_n = n
                if Q > best_Q:
                    best_Q = Q
                    best_t = dt
                    best_state = _snapshot_state_dict(backbone)
                if abs(Q - qt_abs) <= epsilon:
                    break
                n = n + 1.0
                k = 2.0
                continue
            k = 1.0
            while True:
                k *= 0.5
                if k < epsilon:
                    break
                n = last_good_n + k
                Q, dt, _, nonzero = try_n(n)
                if Q >= qt_abs:
                    last_good_n = n
                    if Q > best_Q:
                        best_Q = Q
                        best_t = dt
                        best_state = _snapshot_state_dict(backbone)
                    if abs(Q - qt_abs) <= epsilon:
                        k = 0.0
                    else:
                        n = n + k
                        k *= 2.0
                    break
            if k < epsilon:
                break

    _load_state_dict(backbone, best_state)
    return SPResult(
        best_state=best_state,
        best_Q=best_Q,
        best_infer_time_s=best_t,
        last_good_n=last_good_n,
        used_criterion=criterion,
        history=history,
        total_structures=total,
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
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
        "n_pct": 0.0,
    })

    # NEU: merken, ob wir im nächsten Durchlauf ein Fenster verfeinern sollen
    pending_up_window: Optional[Tuple[float, float]] = None

    for it in range(1, max_outer_loops + 1):
        if verbose:
            print(f"\n[PIPE] Iteration {it}")

        common_state = _snapshot_state_dict(backbone)

        # UP: entweder normal oder Fenster
        _load_state_dict(backbone, common_state)
        up_res = run_unstructured_pruning_fixed_steps(
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
            step_pct=up_step_pct,
            verbose=verbose,
            narrow_window=pending_up_window,
        )
        Q_up = up_res.best_Q
        t_up = up_res.best_infer_time_s
        state_up = up_res.best_state
        _load_state_dict(backbone, state_up)
        up_nonzero = _count_nonzero_params(backbone)
        if verbose:
            print(
                f"[PIPE] UP(fixed): Q_up={Q_up:.4f}, t={t_up:.3f}s, "
                f"last_good_n={up_res.last_good_n:.3f}%, nonzero={up_nonzero}"
            )

        # SP immer vom gleichen Ausgang
        _load_state_dict(backbone, common_state)
        sp_res = run_structured_pruning(
            ctx=ctx,
            qt_abs=qt_abs,
            epsilon=epsilon,
            metric=metric,
            average=average,
            criterion=sp_criterion,
            verbose=verbose,
        )
        Q_sp = sp_res.best_Q
        t_sp = sp_res.best_infer_time_s
        state_sp = sp_res.best_state
        _load_state_dict(backbone, state_sp)
        sp_nonzero = _count_nonzero_params(backbone)
        if verbose:
            print(
                f"[PIPE] SP: Q_sp={Q_sp:.4f}, t={t_sp:.3f}s, "
                f"last_good_n={sp_res.last_good_n:.3f}%, nonzero={sp_nonzero}"
            )

        # Entscheidung
        choose_up = (Q_up >= Q_sp)
        chosen_Q = Q_up if choose_up else Q_sp
        chosen_t = t_up if choose_up else t_sp
        chosen_state = state_up if choose_up else state_sp
        chosen_nonzero = up_nonzero if choose_up else sp_nonzero
        chosen_n = up_res.last_good_n if choose_up else sp_res.last_good_n

        step_tag = (
            f"UP(n≈{up_res.last_good_n:.2f}%)"
            if choose_up
            else f"SP(n≈{sp_res.last_good_n:.2f}%, {sp_criterion})"
        )

        if verbose:
            if choose_up:
                print(f"[PIPE] -> gewählt: UP mit Q={chosen_Q:.4f}, n≈{chosen_n:.2f}%, nonzero={chosen_nonzero}")
            else:
                print(f"[PIPE] -> gewählt: SP mit Q={chosen_Q:.4f}, n≈{chosen_n:.2f}%, nonzero={chosen_nonzero}")

        if up_res.last_good_n > 0.0 and up_res.first_bad_n is not None:
            if not choose_up:
                pending_up_window = (up_res.last_good_n, up_res.first_bad_n)
            else:
                pending_up_window = (up_res.last_good_n, up_res.first_bad_n)
        else:
            pending_up_window = None

        if chosen_Q < qt_abs:
            if verbose:
                print(f"[PIPE] Auswahl < QT_abs ({chosen_Q:.4f} < {qt_abs:.4f}) -> abbrechen")
            _load_state_dict(backbone, common_state)
            break

        _load_state_dict(backbone, chosen_state)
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
            "n_pct": float(chosen_n),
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
