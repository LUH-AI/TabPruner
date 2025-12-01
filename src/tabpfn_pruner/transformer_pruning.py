from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union, Iterable

import time

import torch
import torch.nn as nn

from tabpfn_runtime import TabPFNContext, compute_quality


@dataclass
class TransformerPruneReport:
    removed_indices: List[int]
    final_metric_value: float
    metric_name: str
    block_count: int
    infer_time_s: float
    nonzero_params: int


def _log(enabled: bool, *a: Any) -> None:
    if enabled:
        print(*a)


def _reason_from_exception(e: Exception) -> str:
    if isinstance(e, KeyError):
        return f"fehlender Key '{e.args[0] if e.args else 'unbekannt'}'"
    return f"{type(e).__name__}: {e}"


class PassthroughBlock(nn.Module):
    def __init__(self, template: Optional[nn.Module] = None) -> None:
        super().__init__()

        if template is not None and hasattr(template, "save_peak_mem_factor"):
            self.save_peak_mem_factor = getattr(template, "save_peak_mem_factor")
        else:
            self.save_peak_mem_factor = 1.0

        for attr in ("has_separate_parameters", "is_identity", "uses_positional_encoding"):
            if template is not None and hasattr(template, attr):
                setattr(self, attr, getattr(template, attr))

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if len(args) >= 1:
            return args[0]
        for key in ("x", "hidden_states", "h", "state", "inputs"):
            if key in kwargs:
                return kwargs[key]
        if kwargs:
            return next(iter(kwargs.values()))
        raise RuntimeError("PassthroughBlock: Hidden States/State nicht gefunden.")


def _find_backbone_in_classifier(clf: object) -> nn.Module:
    for name in ("model", "backbone", "network", "transformer", "net", "torch_model"):
        mod: Any = getattr(clf, name, None)
        if isinstance(mod, nn.Module):
            return mod

    for k in dir(clf):
        try:
            v: Any = getattr(clf, k)
            if isinstance(v, nn.Module):
                return v
        except Exception:
            pass

    raise RuntimeError("Kein PyTorch-Backbone im TabPFNClassifier gefunden.")


def _count_nonzero_params(module: nn.Module) -> int:
    total: int = 0
    for p in module.parameters():
        if p is None:
            continue
        total += int(torch.count_nonzero(p).item())
    return total


def _count_total_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p is not None)


def _iter_block_containers(
    root: nn.Module,
) -> Iterable[Tuple[str, nn.Module, Union[nn.Sequential, nn.ModuleList]]]:
    named = dict(root.named_modules())

    for full_name, mod in named.items():
        for attr_name in dir(mod):
            if attr_name.startswith("_"):
                continue
            try:
                attr = getattr(mod, attr_name)
            except Exception:
                continue

            if isinstance(attr, (nn.Sequential, nn.ModuleList)) and len(attr) >= 1:
                path = f"{full_name}.{attr_name}" if full_name else attr_name
                yield path, mod, attr


def _find_block_container(
    backbone: nn.Module,
) -> Tuple[nn.Module, Union[nn.Sequential, nn.ModuleList], str]:
    candidates: List[
        Tuple[float, str, nn.Module, Union[nn.Sequential, nn.ModuleList]]
    ] = []

    for path, parent, cont in _iter_block_containers(backbone):
        num_blocks = len(cont)
        if num_blocks < 2:
            continue

        blocks_param = 0
        attn_bonus = 0.0

        for b in cont:
            params_b = sum(p.numel() for p in b.parameters())
            blocks_param += params_b

            type_name = type(b).__name__.lower()
            if "transformer" in type_name or "attention" in type_name:
                attn_bonus += params_b * 0.5
            elif "block" in type_name or "layer" in type_name:
                attn_bonus += params_b * 0.1

        if blocks_param == 0:
            continue

        score = float(blocks_param) + attn_bonus
        candidates.append((score, path, parent, cont))

    if not candidates:
        raise RuntimeError(
            "Kein geeigneter Block-Container mit Parametern gefunden "
            "(ModuleList/Sequential mit >=2 Blöcken und >0 Parametern)."
        )

    candidates.sort(key=lambda t: t[0], reverse=True)
    _, best_path, best_parent, best_cont = candidates[0]

    attr_name = best_path.split(".")[-1]
    return best_parent, best_cont, attr_name


@torch.no_grad()
def _y_layernorm_importance(block: nn.Module) -> float:
    if isinstance(block, PassthroughBlock):
        return float("-inf")

    lns: List[nn.LayerNorm] = [
        m for m in block.modules() if isinstance(m, nn.LayerNorm)
    ]
    if not lns:
        return 0.0

    ln: nn.LayerNorm = max(
        lns,
        key=lambda m: (getattr(m, "normalized_shape", [0])[0]
                       if hasattr(m, "normalized_shape") else 0),
    )
    w: Optional[torch.Tensor] = getattr(ln, "weight", None)
    return float(torch.norm(w.detach(), p=2).cpu()) if w is not None else 0.0


def prune_transformer_blocks(
    ctx: TabPFNContext,
    qt_abs: float,
    metric: str,
    average: str = "macro",
    verbose: bool = True,
    max_blocks_per_round: Optional[int] = None,
    max_rounds: Optional[int] = None,
    preselected_indices: Optional[Iterable[int]] = None,
) -> TransformerPruneReport:
    backbone: nn.Module = _find_backbone_in_classifier(ctx.clf)
    parent: nn.Module
    blocks: Union[nn.Sequential, nn.ModuleList]
    attr_name: str
    parent, blocks, attr_name = _find_block_container(backbone)

    _log(
        verbose,
        f"Gefundener Block-Container: {attr_name} mit {len(blocks)} Blöcken "
        f"(Typ: {type(blocks).__name__})",
    )

    total_params_before: int = _count_total_params(backbone)
    nonzero_before: int = _count_nonzero_params(backbone)

    block_param_counts: List[int] = []
    for b in blocks:
        block_param_counts.append(_count_total_params(b))
    block_params_before: int = sum(block_param_counts)

    _log(
        verbose,
        f"[STATS] Vor Block-Pruning: Parameter gesamt={total_params_before}, "
        f"nonzero={nonzero_before}, "
        f"block_params_prunable={block_params_before}",
    )

    removed: List[int] = []
    last_metric_value: Optional[float] = None
    last_metric_name: Optional[str] = None
    last_infer_time: float = 0.0
    pruned_params_cumulative: int = 0

    if preselected_indices is not None:
        idx_list = sorted({int(i) for i in preselected_indices})
        _log(verbose, f"[REPLAY] Wende vorgegebene Block-Indizes an: {idx_list}")

        for i in idx_list:
            if i < 0 or i >= len(blocks):
                _log(
                    verbose,
                    f"[REPLAY] Ignoriere ungültigen Block-Index {i} "
                    f"(gültig: 0..{len(blocks) - 1})",
                )
                continue
            if isinstance(blocks[i], PassthroughBlock):
                _log(verbose, f"[REPLAY] Block {i} ist bereits Passthrough – übersprungen.")
                continue

            original: nn.Module = blocks[i]
            block_params = _count_total_params(original)
            blocks[i] = PassthroughBlock(template=original)
            pruned_params_cumulative += block_params

            _log(
                verbose,
                f"[REPLAY] Block {i} auf Passthrough gesetzt "
                f"| Block-Parameter={block_params} "
                f"| kumulativ geprunte Parameter={pruned_params_cumulative}",
            )

        t0_replay: float = time.perf_counter()
        q_replay = compute_quality(ctx, metric=metric, average=average, verbose=False)
        last_metric_value = q_replay.metric_value
        last_metric_name = q_replay.metric_name
        last_infer_time = time.perf_counter() - t0_replay

        removed = [i for i in idx_list if 0 <= i < len(blocks)]

    else:
        round_id: int = 0
        changed: bool = True

        while changed:
            round_id += 1
            if max_rounds is not None and round_id > max_rounds:
                _log(verbose, f"[LIM] Maximale Rundenzahl erreicht ({max_rounds}).")
                break

            changed = False
            error_reasons: Dict[int, str] = {}

            importances: List[Tuple[float, int]] = []
            for i, b in enumerate(blocks):
                if isinstance(b, PassthroughBlock):
                    continue
                importance: float = _y_layernorm_importance(b)
                importances.append((importance, i))

            if not importances:
                _log(verbose, "Keine verbleibenden entfernbaren Blöcke.")
                break

            order_by_importance: List[int] = [
                i for _, i in sorted(importances, key=lambda t: t[0])
            ]
            _log(
                verbose,
                f"Runde {round_id}: Prüfreihenfolge "
                f"(irrelevant -> relevant, aktuelle Indizes): {order_by_importance}",
            )

            tested: int = 0
            for _, i in sorted(importances, key=lambda t: t[0]):
                if isinstance(blocks[i], PassthroughBlock):
                    continue

                original: nn.Module = blocks[i]
                block_params = block_param_counts[i]

                blocks[i] = PassthroughBlock(template=original)

                _log(
                    verbose,
                    f"  [TEST] Block (ursprünglicher Index) {i} "
                    f"| Block-Parameter={block_params}",
                )
                try:
                    t0: float = time.perf_counter()
                    q = compute_quality(ctx, metric=metric, average=average, verbose=False)
                    infer_time: float = time.perf_counter() - t0
                    _log(
                        verbose,
                        f"  [OK]   Block {i}: {q.metric_name.upper()}={q.metric_value:.4f} "
                        f"| t={infer_time:.3f}s "
                        f"| Block-Parameter={block_params}",
                    )

                    if q.metric_value >= qt_abs:
                        removed.append(i)
                        changed = True
                        last_metric_value = q.metric_value
                        last_metric_name = q.metric_name
                        last_infer_time = infer_time
                        pruned_params_cumulative += block_params

                        _log(
                            verbose,
                            f"         -> entfernt ({q.metric_name.upper()} "
                            f">= QT_abs={qt_abs:.4f}) "
                            f"| geprunte Parameter={block_params} "
                            f"| kumulativ geprunte Parameter={pruned_params_cumulative}",
                        )
                    else:
                        blocks[i] = original
                        _log(
                            verbose,
                            f"  [KEEP] Block {i}: {q.metric_name.upper()}={q.metric_value:.4f} "
                            f"< QT_abs={qt_abs:.4f} (Rollback) "
                            f"| geprunte Parameter=0 "
                            f"| kumulativ geprunte Parameter={pruned_params_cumulative}",
                        )

                except Exception as e:
                    blocks[i] = original
                    reason: str = _reason_from_exception(e)
                    error_reasons[i] = reason
                    _log(
                        verbose,
                        f"  [ERR]  Block {i}: {reason} - Metriken nicht berechnet (Rollback)",
                    )

                tested += 1
                if max_blocks_per_round is not None and tested >= max_blocks_per_round:
                    _log(
                        verbose,
                        f"  [LIM]  Rundenlimit erreicht "
                        f"(max_blocks_per_round={max_blocks_per_round}).",
                    )
                    break

            if error_reasons:
                joined: str = "; ".join(
                    f"{k}->{v}" for k, v in sorted(error_reasons.items())
                )
                _log(verbose, f"  Zusammenfassung Fehler (Runde {round_id}): {joined}")

            if not changed:
                _log(verbose, "Kein weiterer Block entfernbar. Pruning beendet.")

    total_params_after: int = _count_total_params(backbone)
    nonzero_after: int = _count_nonzero_params(backbone)

    block_params_after: int = 0
    for b in blocks:
        block_params_after += _count_total_params(b)

    pruned_params_total: int = total_params_before - total_params_after
    pruned_pct_total: float = (
        (pruned_params_total / total_params_before) * 100.0
        if total_params_before > 0
        else 0.0
    )

    pruned_block_params: int = block_params_before - block_params_after
    pruned_block_pct: float = (
        (pruned_block_params / block_params_before) * 100.0
        if block_params_before > 0
        else 0.0
    )

    _log(
        verbose,
        f"[STATS] Nach Block-Pruning: Parameter gesamt={total_params_after}, "
        f"nonzero={nonzero_after}, "
        f"block_params_prunable={block_params_after}",
    )
    _log(
        verbose,
        f"[SUMMARY] Block-Pruning: geprunte Parameter gesamt="
        f"{pruned_params_total} / {total_params_before} "
        f"({pruned_pct_total:.2f}%), "
        f"im Block-Container={pruned_block_params} / {block_params_before} "
        f"({pruned_block_pct:.2f}%)",
    )

    if last_metric_value is None or last_metric_name is None:
        t0_f: float = time.perf_counter()
        q_final = compute_quality(ctx, metric=metric, average=average, verbose=False)
        last_metric_value = q_final.metric_value
        last_metric_name = q_final.metric_name
        last_infer_time = time.perf_counter() - t0_f

    nonzero: int = nonzero_after

    return TransformerPruneReport(
        removed_indices=sorted(set(removed)),
        final_metric_value=float(last_metric_value),
        metric_name=last_metric_name,
        block_count=len(blocks),
        infer_time_s=last_infer_time,
        nonzero_params=nonzero,
    )

class TransformerBlockPruner:

    def __init__(self, verbose: bool = True) -> None:
        self.verbose: bool = verbose

        self.removed_indices: List[int] = []
        self.block_count: Optional[int] = None
        self.final_metric_value: Optional[float] = None
        self.metric_name: Optional[str] = None
        self.infer_time_s: Optional[float] = None
        self.nonzero_params: Optional[int] = None

    def _reset_last_run(self) -> None:
        self.removed_indices = []
        self.block_count = None
        self.final_metric_value = None
        self.metric_name = None
        self.infer_time_s = None
        self.nonzero_params = None

    def run(
        self,
        ctx: TabPFNContext,
        qt_abs: float,
        metric: str,
        average: str,
        verbose: Optional[bool] = None,
    ) -> None:
        self._reset_last_run()
        use_verbose = self.verbose if verbose is None else verbose

        report = prune_transformer_blocks(
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
            verbose=use_verbose,
        )

        self.removed_indices = list(report.removed_indices)
        self.block_count = int(report.block_count)
        self.final_metric_value = float(report.final_metric_value)
        self.metric_name = report.metric_name
        self.infer_time_s = float(report.infer_time_s)
        self.nonzero_params = int(report.nonzero_params)
