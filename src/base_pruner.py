from __future__ import annotations
import copy
import time
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any

import torch.nn as nn
from tabpfn_runtime import compute_quality

class BasePruner(ABC):

    def __init__(self, name: str, verbose: bool = True):
        self.name = name
        self.verbose = verbose

    @staticmethod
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

    @staticmethod
    def _snapshot_state_dict(module: nn.Module) -> dict:
        return copy.deepcopy(module.state_dict())

    @staticmethod
    def _evaluate_Q(ctx, metric: str, average: str) -> Tuple[float, float]:
        t0 = time.perf_counter()
        q = compute_quality(ctx, metric=metric, average=average, verbose=False)
        dt = time.perf_counter() - t0
        return float(q.metric_value), dt

    # Zähle die Anzahl nicht null Parameter. Das schließt auch andere Parameter außer
    # der Gewichte ein. Beim Prunen wollen wir nur jene Parameter haben (Module), welche
    # auch Gewichte sind. Beim erfassen aller Parameter sollten wir aber der Vollständigkeit
    # halber alle auch nicht Gewichte mitzählen.
    @staticmethod
    def _count_nonzero_params(module: nn.Module) -> int:
        total = 0
        for p in module.parameters():
            if p is None:
                continue
            total += (p != 0).sum().item()
        return int(total)

    @abstractmethod
    def prune(
        self,
        ctx,
        qt_abs: float,
        metric: str,
        average: str = "macro",
    ) -> Tuple[dict, float, float, int, str, Dict[str, Any]]:
        raise NotImplementedError
