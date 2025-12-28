from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union, Iterable

import time

import torch.nn as nn

from pruner_utils import PrunerUtils, TabPFNContext


@dataclass
class TransformerPruneReport:
    removed_indices: List[int]
    removed_events: List[Dict[str, Any]]
    final_metric_value: float
    metric_name: str
    block_count: int
    infer_time_s: float
    nonzero_params: int


class PassthroughBlock(nn.Module):
    def __init__(self, template: Optional[nn.Module] = None) -> None:
        super().__init__()

        self.save_peak_mem_factor = getattr(template, "save_peak_mem_factor", 1.0)
        self.removed_events: List[Dict[str, Any]] = []

        if template is not None:
            for attr in ("has_separate_parameters", "is_identity", "uses_positional_encoding"):
                if hasattr(template, attr):
                    setattr(self, attr, getattr(template, attr))

    def forward(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        return x



def _count_total_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p is not None)


def _iter_block_containers(
    root: nn.Module,
) -> Iterable[Tuple[str, Union[nn.Sequential, nn.ModuleList]]]:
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
                yield path, attr


def _find_block_container(
    backbone: nn.Module,
) -> Tuple[Union[nn.Sequential, nn.ModuleList], str]:
    candidates: List[
        Tuple[float, str, Union[nn.Sequential, nn.ModuleList]]
    ] = []

    for path, cont in _iter_block_containers(backbone):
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
        candidates.append((score, path, cont))

    if not candidates:
        raise RuntimeError(
            "Kein geeigneter Block-Container mit Parametern gefunden "
            "(ModuleList/Sequential mit >=2 Blöcken und >0 Parametern)."
        )

    candidates.sort(key=lambda t: t[0], reverse=True)
    _, best_path, best_cont = candidates[0]

    attr_name = best_path.split(".")[-1]
    return best_cont, attr_name


def prune_transformer_blocks(
    ctx: TabPFNContext,
    qt_abs: float,
    metric: str,
    average: str = "macro",
    preselected_indices: Optional[Iterable[int]] = None,
) -> TransformerPruneReport:
    backbone = PrunerUtils.find_backbone_in_classifier(ctx.clf)
    blocks, attr_name = _find_block_container(backbone)

    print(
        f"Gefundener Block-Container: {attr_name} mit {len(blocks)} Blöcken "
        f"(Typ: {type(blocks).__name__})",
    )

    total_params_before: int = _count_total_params(backbone)
    nonzero_before: int = PrunerUtils.count_nonzero_params(backbone)

    block_param_counts: List[int] = []
    for b in blocks:
        block_param_counts.append(_count_total_params(b))
    block_params_before: int = sum(block_param_counts)

    print(
        f"[STATS] Vor Block-Pruning: Parameter gesamt={total_params_before}, "
        f"nonzero={nonzero_before}, "
        f"block_params_prunable={block_params_before}",
    )

    removed: List[int] = []
    removed_events: List[Dict[str, Any]] = []
    last_metric_value: Optional[float] = None
    last_metric_name: Optional[str] = None
    last_infer_time: float = 0.0
    pruned_params_cumulative: int = 0

    if preselected_indices is not None:
        idx_list = sorted({int(i) for i in preselected_indices})
        print(f"[REPLAY] Wende vorgegebene Block-Indizes an: {idx_list}")

        for i in idx_list:
            if i < 0 or i >= len(blocks):
                print(
                    f"[REPLAY] Ignoriere ungültigen Block-Index {i} "
                    f"(gültig: 0..{len(blocks) - 1})",
                )
                continue
            if isinstance(blocks[i], PassthroughBlock):
                print(f"[REPLAY] Block {i} ist bereits Passthrough - übersprungen.")
                continue

            original: nn.Module = blocks[i]
            block_params = _count_total_params(original)

            blocks[i] = PassthroughBlock(template=original)
            pruned_params_cumulative += block_params

            t0_i: float = time.perf_counter()
            q_i = PrunerUtils.compute_quality(ctx, metric=metric, average=average)
            infer_time_i: float = time.perf_counter() - t0_i

            removed_events.append({
                "block_idx": int(i),
                "weights_abs": PrunerUtils.get_current_weights_abs(backbone),
                "weights_prunable": PrunerUtils.get_current_weights_prunable(backbone),
                "structs_abs": PrunerUtils.get_current_structures_abs(backbone),
                "structs_prunable": PrunerUtils.get_current_structures_prunable(backbone),
                "weights_active_abs": PrunerUtils.get_current_weights_active_abs(backbone),
                "structs_active_abs": PrunerUtils.get_current_structures_active_abs(backbone),
                "t_infer": float(infer_time_i),
                "Q": float(q_i.metric_value),
            })

            print(
                f"[REPLAY] Block {i} auf Passthrough gesetzt "
                f"| Block-Parameter={block_params} "
                f"| kumulativ geprunte Parameter={pruned_params_cumulative} "
                f"| {q_i.metric_name.upper()}={q_i.metric_value:.4f} "
                f"| t={infer_time_i:.3f}s",
            )

        if removed_events:
            last_metric_value = float(removed_events[-1]["Q"])
            last_metric_name = str(removed_events[-1]["metric"])
            last_infer_time = float(removed_events[-1]["t_infer"])
            removed = [int(ev["block_idx"]) for ev in removed_events]
        else:
            t0_replay: float = time.perf_counter()
            q_replay = PrunerUtils.compute_quality(ctx, metric=metric, average=average)
            last_metric_value = q_replay.metric_value
            last_metric_name = q_replay.metric_name
            last_infer_time = time.perf_counter() - t0_replay
            removed = []


    else:
        candidate_indices: List[int] = [
            i for i, b in enumerate(blocks) if not isinstance(b, PassthroughBlock)
        ]

        if not candidate_indices:
            print("Keine verbleibenden entfernbaren Blöcke.")
        else:
            print(
                "Prüfreihenfolge (aktueller Index, in Reihenfolge): "
                f"{candidate_indices}",
            )

            for i in candidate_indices:
                if isinstance(blocks[i], PassthroughBlock):
                    continue

                original: nn.Module = blocks[i]
                block_params = block_param_counts[i]

                blocks[i] = PassthroughBlock(template=original)

                print(
                    f"  [TEST] Block (Index) {i} "
                    f"| Block-Parameter={block_params}",
                )
                try:
                    t0: float = time.perf_counter()
                    q = PrunerUtils.compute_quality(ctx, metric=metric, average=average)
                    infer_time: float = time.perf_counter() - t0
                    print(
                        f"  [OK]   Block {i}: {q.metric_name.upper()}={q.metric_value:.4f} "
                        f"| t={infer_time:.3f}s "
                        f"| Block-Parameter={block_params}",
                    )

                    if q.metric_value >= qt_abs:
                        removed.append(i)
                        last_metric_value = q.metric_value
                        last_metric_name = q.metric_name
                        last_infer_time = infer_time
                        pruned_params_cumulative += block_params

                        removed_events.append({
                            "block_idx": int(i),
                            "weights_abs": PrunerUtils.get_current_weights_abs(backbone),
                            "weights_prunable": PrunerUtils.get_current_weights_prunable(backbone),
                            "structs_abs": PrunerUtils.get_current_structures_abs(backbone),
                            "structs_prunable": PrunerUtils.get_current_structures_prunable(backbone),
                            "weights_active_abs": PrunerUtils.get_current_weights_active_abs(backbone),
                            "structs_active_abs": PrunerUtils.get_current_structures_active_abs(backbone),
                            "t_infer": float(infer_time),
                            "Q": float(q.metric_value),
                        })

                        print(
                            f"         -> entfernt ({q.metric_name.upper()} "
                            f">= QT_abs={qt_abs:.4f}) "
                            f"| geprunte Parameter={block_params} "
                            f"| kumulativ geprunte Parameter={pruned_params_cumulative}",
                        )
                    else:
                        blocks[i] = original
                        print(
                            f"  [KEEP] Block {i}: {q.metric_name.upper()}={q.metric_value:.4f} "
                            f"< QT_abs={qt_abs:.4f} (Rollback) "
                            f"| geprunte Parameter=0 "
                            f"| kumulativ geprunte Parameter={pruned_params_cumulative}",
                        )

                except Exception as e:
                    blocks[i] = original

                    if isinstance(e, KeyError):
                        reason = f"fehlender Key '{e.args[0] if e.args else 'unbekannt'}'"
                    else:
                        reason = f"{type(e).__name__}: {e}"

                    print(
                        f"  [ERR]  Block {i}: {reason} - Metriken nicht berechnet (Rollback)"
                    )

    total_params_after: int = _count_total_params(backbone)
    nonzero_after: int = PrunerUtils.count_nonzero_params(backbone)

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

    print(
        f"[STATS] Nach Block-Pruning: Parameter gesamt={total_params_after}, "
        f"nonzero={nonzero_after}, "
        f"block_params_prunable={block_params_after}",
    )
    print(
        f"[SUMMARY] Block-Pruning: geprunte Parameter gesamt="
        f"{pruned_params_total} / {total_params_before} "
        f"({pruned_pct_total:.2f}%), "
        f"im Block-Container={pruned_block_params} / {block_params_before} "
        f"({pruned_block_pct:.2f}%)",
    )

    if last_metric_value is None or last_metric_name is None:
        t0_f: float = time.perf_counter()
        q_final = PrunerUtils.compute_quality(ctx, metric=metric, average=average)
        last_metric_value = q_final.metric_value
        last_metric_name = q_final.metric_name
        last_infer_time = time.perf_counter() - t0_f

    nonzero: int = nonzero_after

    return TransformerPruneReport(
        removed_indices=sorted(set(removed)),
        removed_events=removed_events,
        final_metric_value=float(last_metric_value),
        metric_name=last_metric_name,
        block_count=len(blocks),
        infer_time_s=last_infer_time,
        nonzero_params=nonzero,
    )


class TransformerBlockPruner:
    def __init__(self) -> None:
        self.removed_indices: List[int] = []
        self.block_count: Optional[int] = None
        self.final_metric_value: Optional[float] = None
        self.metric_name: Optional[str] = None
        self.infer_time_s: Optional[float] = None
        self.nonzero_params: Optional[int] = None

    def _reset_last_run(self) -> None:
        self.removed_indices = []
        self.removed_events = []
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
        preselected_indices: Optional[Iterable[int]] = None,
    ) -> None:
        self._reset_last_run()

        report = prune_transformer_blocks(
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
            preselected_indices=preselected_indices,
        )

        self.removed_indices = list(report.removed_indices)
        self.removed_events = list(report.removed_events)
        self.block_count = int(report.block_count)
        self.final_metric_value = float(report.final_metric_value)
        self.metric_name = report.metric_name
        self.infer_time_s = float(report.infer_time_s)
        self.nonzero_params = int(report.nonzero_params)
