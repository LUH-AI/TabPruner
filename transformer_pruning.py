from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union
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
    def forward(self, *args, **kwargs):
        # Gibt die ersten Hidden States zurück, egal wie das Modell sie nennt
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
        mod = getattr(clf, name, None)
        if isinstance(mod, nn.Module):
            return mod

    # Fallback: alles durchgehen und erstes nn.Module nehmen
    for k in dir(clf):
        try:
            v = getattr(clf, k)
            if isinstance(v, nn.Module):
                return v
        except Exception:
            pass

    raise RuntimeError("Kein PyTorch-Backbone im TabPFNClassifier gefunden.")


def _as_block_container(mod: nn.Module) -> Optional[Union[nn.Sequential, nn.ModuleList]]:
    return mod if isinstance(mod, (nn.Sequential, nn.ModuleList)) and len(mod) >= 1 else None


def _find_block_container(backbone: nn.Module) -> Tuple[nn.Module, Union[nn.Sequential, nn.ModuleList], str]:
    for name in ("blocks", "layers", "transformer", "layer", "encoder"):
        cont = getattr(backbone, name, None)
        blk = _as_block_container(cont) if cont is not None else None
        if blk is not None:
            return backbone, blk, name

    # manche Architekturen haben backbone.encoder.layers o. Ä.
    enc = getattr(backbone, "encoder", None)
    if isinstance(enc, nn.Module):
        for name in ("blocks", "layers", "layer"):
            cont = getattr(enc, name, None)
            blk = _as_block_container(cont) if cont is not None else None
            if blk is not None:
                return enc, blk, name

    raise RuntimeError("Kein Block-Container (ModuleList/Sequential) im Backbone gefunden.")


@torch.no_grad()
def _y_layernorm_importance(block: nn.Module) -> float:
    if isinstance(block, PassthroughBlock):
        return float("-inf")

    lns = [m for m in block.modules() if isinstance(m, nn.LayerNorm)]
    if not lns:
        return 0.0

    # nimm die LN mit der größten Dim, oft die „Haupt“-LN
    ln = max(
        lns,
        key=lambda m: (getattr(m, "normalized_shape", [0])[0] if hasattr(m, "normalized_shape") else 0),
    )
    w = getattr(ln, "weight", None)
    return float(torch.norm(w.detach(), p=2).cpu()) if w is not None else 0.0


def _count_nonzero_params(module: nn.Module) -> int:
    total = 0
    for p in module.parameters():
        if p is None:
            continue
        total += (p != 0).sum().item()
    return int(total)


def prune_transformer_blocks(
    ctx: TabPFNContext,
    qt_abs: float,
    metric: str,
    average: str = "macro",
    verbose: bool = True,
    max_blocks_per_round: Optional[int] = None,
    max_rounds: Optional[int] = None,
) -> TransformerPruneReport:
    backbone = _find_backbone_in_classifier(ctx.clf)
    parent, blocks, attr_name = _find_block_container(backbone)
    _log(verbose, f"Gefundener Block-Container: {attr_name} mit {len(blocks)} Blöcken (Typ: {type(blocks).__name__})")

    removed: List[int] = []
    last_metric_value: Optional[float] = None
    last_metric_name: Optional[str] = None
    last_infer_time: float = 0.0

    round_id = 0
    changed = True
    while changed:
        round_id += 1
        if max_rounds is not None and round_id > max_rounds:
            _log(verbose, f"[LIM] Maximale Rundenzahl erreicht ({max_rounds}).")
            break

        changed = False
        error_reasons: dict[int, str] = {}

        # Wichtigkeit jedes Blocks bestimmen
        importances: List[Tuple[float, int]] = []
        for i, b in enumerate(blocks):
            if isinstance(b, PassthroughBlock):
                continue
            importances.append((_y_layernorm_importance(b), i))

        if not importances:
            _log(verbose, "Keine verbleibenden entfernbaren Blöcke.")
            break

        # von unwichtig zu wichtig sortieren
        order = [i for _, i in sorted(importances, key=lambda t: t[0])]
        _log(verbose, f"Runde {round_id}: Prüfreihenfolge (irrelevant -> relevant): {order}")

        tested = 0
        for i in order:
            if isinstance(blocks[i], PassthroughBlock):
                continue

            original = blocks[i]
            # PassthroughBlock ist ein leerer Block. Wir ersetzen block i durch einen leeren Block
            blocks[i] = PassthroughBlock()

            _log(verbose, f"  [TEST] Block {i} ...")
            try:
                t0 = time.perf_counter()
                # Jetzt die Qualität berechnen nachdem wir den leeren eingesetzt
                q = compute_quality(ctx, metric=metric, average=average, verbose=False)
                infer_time = time.perf_counter() - t0
                _log(verbose, f"  [OK]   Block {i}: {q.metric_name.upper()}={q.metric_value:.4f} | t={infer_time:.3f}s")

                if q.metric_value >= qt_abs:
                    # Block kann weg
                    removed.append(i)
                    changed = True
                    last_metric_value, last_metric_name = q.metric_value, q.metric_name
                    last_infer_time = infer_time
                    _log(verbose, f"         -> entfernt ({q.metric_name.upper()} >= QT_abs={qt_abs:.4f})")
                else:
                    # zurückrollen
                    blocks[i] = original
                    _log(
                        verbose,
                        f"  [KEEP] Block {i}: {q.metric_name.upper()}={q.metric_value:.4f} < QT_abs={qt_abs:.4f} (Rollback)",
                    )

            except Exception as e:
                blocks[i] = original
                reason = _reason_from_exception(e)
                error_reasons[i] = reason
                _log(verbose, f"  [ERR]  Block {i}: {reason} - Metriken nicht berechnet (Rollback)")

            tested += 1
            if max_blocks_per_round is not None and tested >= max_blocks_per_round:
                _log(verbose, f"  [LIM]  Rundenlimit erreicht (max_blocks_per_round={max_blocks_per_round}).")
                break

        if error_reasons:
            joined = "; ".join(f"{k}->{v}" for k, v in sorted(error_reasons.items()))
            _log(verbose, f"  Zusammenfassung Fehler (Runde {round_id}): {joined}")

        if not changed:
            _log(verbose, "Kein weiterer Block entfernbar. Pruning beendet.")

    # Falls während des Prunings nie ein gültiger Wert gesetzt wurde: jetzt messen
    if last_metric_value is None or last_metric_name is None:
        t0 = time.perf_counter()
        q = compute_quality(ctx, metric=metric, average=average, verbose=False)
        last_metric_value, last_metric_name = q.metric_value, q.metric_name
        last_infer_time = time.perf_counter() - t0

    # jetzt noch aktuelle Parameter zählen
    nonzero = _count_nonzero_params(backbone)

    return TransformerPruneReport(
        removed_indices=sorted(set(removed)),
        final_metric_value=float(last_metric_value),
        metric_name=last_metric_name,
        block_count=len(blocks),
        infer_time_s=last_infer_time,
        nonzero_params=nonzero,
    )
