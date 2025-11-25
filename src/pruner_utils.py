from __future__ import annotations

import copy
import time
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from tabpfn_runtime import TabPFNContext, compute_quality


class PrunerUtils:
    @staticmethod
    def find_backbone_in_classifier(clf: object) -> nn.Module:
        for name in ("model", "backbone", "network", "transformer", "net", "torch_model"):
            m = getattr(clf, name, None)
            if isinstance(m, nn.Module):
                return m

        for attr in dir(clf):
            m = getattr(clf, attr, None)
            if isinstance(m, nn.Module):
                return m

        if isinstance(clf, nn.Module):
            return clf

        raise RuntimeError("Kein PyTorch-Backbone im Klassifikator gefunden.")

    @staticmethod
    def snapshot_state_dict(module: nn.Module) -> dict:
        return copy.deepcopy(module.state_dict())

    @staticmethod
    def evaluate_Q(
        ctx: TabPFNContext,
        metric: str,
        average: str,
    ) -> Tuple[float, float]:
        t0 = time.perf_counter()
        q = compute_quality(ctx, metric=metric, average=average, verbose=False)
        dt = time.perf_counter() - t0
        return float(q.metric_value), float(dt)

    @staticmethod
    def count_nonzero_params(module: nn.Module) -> int:
        total = 0
        for p in module.parameters():
            if p is None:
                continue
            total += (p != 0).sum().item()
        return int(total)

    @staticmethod
    def collect_prunable_params(backbone: nn.Module) -> List[Tuple[nn.Module, str]]:
        params: List[Tuple[nn.Module, str]] = []
        for module in backbone.modules():
            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.dim() > 1:
                params.append((module, "weight"))
        return params

    @staticmethod
    def remaining_active_weights(
        params_to_prune: List[Tuple[nn.Module, str]]
    ) -> int:
        remaining: int = 0
        for module, name in params_to_prune:
            mask = getattr(module, f"{name}_mask", None)
            if mask is not None:
                remaining += int(mask.sum().item())
            else:
                weight = getattr(module, name).detach()
                remaining += int((weight != 0).sum().item())
        return remaining

    @staticmethod
    def bake_pruning(params_to_prune: List[Tuple[nn.Module, str]]) -> None:
        for module, name in params_to_prune:
            if hasattr(module, f"{name}_mask"):
                prune.remove(module, name)

    @staticmethod
    def get_weights_by_size(
        backbone: nn.Module,
        params_to_prune: List[Tuple[nn.Module, str]],
        k: int,
    ) -> int:
        remaining_before: int = PrunerUtils.remaining_active_weights(params_to_prune)

        prune.global_unstructured(
            params_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=k,
        )
        PrunerUtils.bake_pruning(params_to_prune)

        new_params: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        remaining_after: int = PrunerUtils.remaining_active_weights(new_params)
        removed: int = int(remaining_before - remaining_after)
        return removed

    @staticmethod
    def get_weights_by_seed(
        backbone: nn.Module,
        params_to_prune: List[Tuple[nn.Module, str]],
        k: int,
        seed: int,
    ) -> int:
        remaining_before: int = PrunerUtils.remaining_active_weights(params_to_prune)

        total_elems: int = 0
        numels_per_param: List[int] = []
        for module, name in params_to_prune:
            weight: torch.Tensor = getattr(module, name)
            n_elements: int = weight.numel()
            numels_per_param.append(n_elements)
            total_elems += n_elements

        if total_elems == 0:
            return 0

        active_global: torch.Tensor = torch.zeros(total_elems, dtype=torch.bool)
        offset: int = 0
        for (module, name), n_elements in zip(params_to_prune, numels_per_param):
            weight = getattr(module, name).detach()
            active_local: torch.Tensor = (weight != 0).view(-1).cpu()
            active_global[offset: offset + n_elements] = active_local
            offset += n_elements

        active_indices: torch.Tensor = active_global.nonzero(as_tuple=False).view(-1)
        num_active: int = int(active_indices.numel())
        if num_active == 0:
            return 0

        k_eff: int = min(k, num_active)

        generator: torch.Generator = torch.Generator()
        generator.manual_seed(int(seed))
        permutation: torch.Tensor = torch.randperm(num_active, generator=generator)
        chosen_global: torch.Tensor = active_indices[permutation[:k_eff]]

        offset = 0
        with torch.no_grad():
            for (module, name), n_elements in zip(params_to_prune, numels_per_param):
                weight = getattr(module, name)
                end: int = offset + n_elements

                mask_local: torch.Tensor = (chosen_global >= offset) & (chosen_global < end)
                if mask_local.any():
                    idx_local: torch.Tensor = chosen_global[mask_local] - offset
                    weight_flat: torch.Tensor = weight.data.view(-1)
                    idx_local_device: torch.Tensor = idx_local.to(weight_flat.device)
                    weight_flat[idx_local_device] = 0.0

                offset = end

        new_params: List[Tuple[nn.Module, str]] = PrunerUtils.collect_prunable_params(backbone)
        remaining_after: int = PrunerUtils.remaining_active_weights(new_params)
        removed: int = int(remaining_before - remaining_after)
        return removed