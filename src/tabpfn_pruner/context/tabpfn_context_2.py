from __future__ import annotations

import copy
from dataclasses import dataclass
import re
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tabpfn import TabPFNClassifier, TabPFNRegressor

from constants import ContextName
from context.base_context import (
    BaseContext,
    StructView,
    TransformerBlockView,
    WeightView,
)
from pruner.passthrough_bock import BasePassthroughBlock, PassthroughBlockTabPFN


@dataclass
class TabPFNContext_2(BaseContext):
    @property
    def context_name(self) -> str:
        return ContextName.TABPFN2

    def predict_for_quality(self, X: pd.DataFrame) -> np.ndarray:
        if isinstance(self.model, TabPFNClassifier):
            return self.model.predict_proba(X)

        if isinstance(self.model, TabPFNRegressor):
            return self.model.predict(X)

        raise RuntimeError("Kein PyTorch-Backbone im Modell gefunden.")

    def find_backbone(self) -> nn.Module:
        m = getattr(self.model, "model_", None)
        if isinstance(m, nn.Module):
            return m

        for attr in dir(self.model):
            m = getattr(self.model, attr, None)
            if isinstance(m, nn.Module):
                return m

        raise RuntimeError("Kein PyTorch-Backbone im Klassifikator gefunden.")

    def snapshot_state_dict(self) -> dict:
        return copy.deepcopy(self.find_backbone().state_dict())

    def _count_active_outputs(self, m: nn.Linear) -> int:
        W = m.weight
        mask = getattr(m, "weight_mask", None)

        if mask is not None:
            M = mask
        else:
            M = (W != 0)

        row_active = (M.view(W.size(0), -1).sum(dim=1) > 0)

        b = getattr(m, "bias", None)
        if isinstance(b, torch.Tensor):
            row_active = row_active | (b != 0)

        return int(row_active.sum().item())

    def iter_all_linear_modules(self) -> List[nn.Linear]:
        mods: List[nn.Linear] = []
        for _, m in self.find_backbone().named_modules():
            if isinstance(m, nn.Linear) and hasattr(m, "weight") and isinstance(m.weight, torch.Tensor):
                mods.append(m)
        return mods

    def iter_prunable_linear_modules(self) -> List[nn.Linear]:
        mods: List[nn.Linear] = []
        for name, m in self.find_backbone().named_modules():
            if not isinstance(m, nn.Linear):
                continue
            if not name.startswith("transformer_encoder.layers."):
                continue
            if ".mlp." not in name:
                continue
            if hasattr(m, "weight") and isinstance(m.weight, torch.Tensor):
                mods.append(m)
        return mods

    def get_current_weights_abs(self) -> int:
        total = 0
        for p in self.find_backbone().parameters():
            if p is None:
                continue
            total += p.numel()
        return int(total)

    def get_current_weights_prunable(self) -> int:
        total = 0
        with torch.no_grad():
            for m in self.iter_prunable_linear_modules():
                total += int((m.weight != 0).sum().item())
        return int(total)

    def get_current_structures_abs(self) -> int:
        total = 0
        for m in self.iter_prunable_linear_modules():
            total += int(m.weight.size(0))
        return int(total)

    def get_current_structures_prunable(self) -> int:
        total = 0
        with torch.no_grad():
            for m in self.iter_prunable_linear_modules():
                total += self._count_active_outputs(m)
        return int(total)

    def get_current_weights_active_abs(self) -> int:
        total = 0
        with torch.no_grad():
            for p in self.find_backbone().parameters():
                if p is None:
                    continue
                total += int((p != 0).sum().item())
        return int(total)

    def get_current_structures_active_abs(self) -> int:
        total = 0
        with torch.no_grad():
            for m in self.iter_all_linear_modules():
                total += self._count_active_outputs(m)
        return int(total)

    def get_active_weights(self, seed: int) -> WeightView:
        params_to_prune: List[Tuple[nn.Module, str]] = []
        numels_per_param: List[int] = []

        total_elems = 0
        for m in self.iter_prunable_linear_modules():
            weight = getattr(m, "weight", None)
            if not isinstance(weight, torch.Tensor):
                continue
            if weight.dim() <= 1:
                continue

            params_to_prune.append((m, "weight"))
            numel = int(weight.numel())
            numels_per_param.append(numel)
            total_elems += numel

        if total_elems <= 0:
            return WeightView(
                params_to_prune=params_to_prune,
                numels_per_param=numels_per_param,
                active_indices=torch.zeros(0, dtype=torch.long),
            )

        active_global = torch.zeros(total_elems, dtype=torch.bool)

        offset = 0
        with torch.no_grad():
            for (module, name), numel in zip(params_to_prune, numels_per_param):
                weight = getattr(module, name).detach()
                active_local = (weight != 0).view(-1).cpu()
                active_global[offset: offset + numel] = active_local
                offset += numel

        active_indices = active_global.nonzero(as_tuple=False).view(-1).to(torch.long)

        if active_indices.numel() > 1:
            gen = torch.Generator().manual_seed(int(seed))
            perm = torch.randperm(active_indices.numel(), generator=gen)
            active_indices = active_indices[perm]

        return WeightView(
            params_to_prune=params_to_prune,
            numels_per_param=numels_per_param,
            active_indices=active_indices,
        )

    def get_active_structs(self, seed: int) -> StructView:
        active_structs: List[Tuple[nn.Linear, int]] = []

        with torch.no_grad():
            for m in self.iter_prunable_linear_modules():
                W = m.weight
                mask = getattr(m, "weight_mask", None)
                M = mask if mask is not None else (W != 0).to(W.dtype)

                row_active = (M.view(W.size(0), -1).sum(dim=1) > 0)

                b = getattr(m, "bias", None)
                if isinstance(b, torch.Tensor):
                    row_active = row_active | (b != 0)

                active_rows = row_active.nonzero(as_tuple=False).view(-1).tolist()
                for r in active_rows:
                    active_structs.append((m, int(r)))

        if len(active_structs) > 1:
            gen = torch.Generator().manual_seed(int(seed))
            perm = torch.randperm(len(active_structs), generator=gen).tolist()
            active_structs = [active_structs[i] for i in perm]

        return StructView(active_structs=active_structs)

    def get_transformer_blocks(self) -> TransformerBlockView:
        backbone = self.find_backbone()
        blocks, path = self._find_block_container(backbone)

        block_indices = [i for i, _block in enumerate(blocks)]

        return TransformerBlockView(
            container=blocks,
            path=path,
            block_indices=block_indices,
        )

    def _iter_block_containers(
        self,
        root: nn.Module,
    ) -> List[Tuple[str, Union[nn.Sequential, nn.ModuleList]]]:
        out: List[Tuple[str, Union[nn.Sequential, nn.ModuleList]]] = []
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
                    out.append((path, attr))

        return out

    def _count_module_params(self, module: nn.Module) -> int:
        total = 0
        for param in module.parameters():
            if param is None:
                continue
            total += param.numel()
        return int(total)

    def _find_block_container(
        self,
        backbone: nn.Module,
    ) -> Tuple[Union[nn.Sequential, nn.ModuleList], str]:
        candidates: List[Tuple[float, str, Union[nn.Sequential, nn.ModuleList]]] = []

        for path, cont in self._iter_block_containers(backbone):
            if len(cont) < 2:
                continue

            blocks_param = 0
            bonus = 0.0

            for block in cont:
                p = self._count_module_params(block)
                blocks_param += p

                tn = type(block).__name__.lower()
                if "transformer" in tn or "attention" in tn:
                    bonus += p * 0.5
                elif "block" in tn or "layer" in tn:
                    bonus += p * 0.1

            if blocks_param <= 0:
                continue

            score = float(blocks_param) + float(bonus)
            candidates.append((score, path, cont))

        if not candidates:
            raise RuntimeError(
                "Kein geeigneter Block-Container gefunden "
                "(ModuleList/Sequential mit >=2 Blöcken und >0 Parametern)."
            )

        candidates.sort(key=lambda t: t[0], reverse=True)
        _, best_path, best_cont = candidates[0]
        return best_cont, best_path
    
    def get_passthrough_block(self, template: Optional[nn.Module] = None) -> BasePassthroughBlock:
        return PassthroughBlockTabPFN(template=template)
    
    def print_model_overview(self, max_lines: int = 400) -> None:
        backbone = self.find_backbone()

        print("\n" + "=" * 100)
        print(f"Model overview for {self.context_name}")
        print(f"Backbone type: {type(backbone).__name__}")
        print("=" * 100)

        lines_printed = 0
        for name, module in backbone.named_modules():
            indent = "  " * name.count(".")
            mod_type = type(module).__name__

            extra = ""
            if isinstance(module, nn.Linear):
                weight = getattr(module, "weight", None)
                if isinstance(weight, torch.Tensor):
                    extra = f"  weight_shape={tuple(weight.shape)}"

            display_name = name if name else "<root>"
            print(f"{indent}{display_name}: {mod_type}{extra}")

            lines_printed += 1
            if lines_printed >= max_lines:
                print(f"... truncated after {max_lines} lines")
                break

        print("=" * 100 + "\n")


    def print_all_linear_modules(self) -> None:
        backbone = self.find_backbone()

        print("\n" + "=" * 100)
        print(f"All linear modules for {self.context_name}")
        print("=" * 100)

        found = 0
        for name, module in backbone.named_modules():
            if not isinstance(module, nn.Linear):
                continue

            weight = getattr(module, "weight", None)
            bias = getattr(module, "bias", None)

            if not isinstance(weight, torch.Tensor):
                continue

            bias_shape = tuple(bias.shape) if isinstance(bias, torch.Tensor) else None

            print(
                f"{name:<80} "
                f"weight={tuple(weight.shape)!s:<20} "
                f"bias={bias_shape}"
            )
            found += 1

        if found == 0:
            print("No nn.Linear modules found.")

        print("=" * 100 + "\n")


    def print_prunable_overview(self) -> None:
        selected: List[Tuple[str, nn.Linear]] = []

        for name, module in self.find_backbone().named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not hasattr(module, "weight") or not isinstance(module.weight, torch.Tensor):
                continue
            if re.fullmatch(r"blocks\.\d+\.mlp\.(0|2)", name):
                selected.append((name, module))

        print("\n" + "=" * 100)
        print(f"Prunable overview for {self.context_name}")
        print("=" * 100)

        for name, module in selected:
            print(f"{name:<80} weight={tuple(module.weight.shape)}")

        print(f"\nTotal prunable modules: {len(selected)}")
        print("=" * 100 + "\n")