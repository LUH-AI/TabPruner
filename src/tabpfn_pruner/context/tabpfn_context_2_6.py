from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tabpfn import TabPFNClassifier, TabPFNRegressor

from constants import ContextName
from context.base_context import ActiveMLPState, ActivePruningState, ActiveTransformerBlockState, BaseContext, StructView, TransformerBlockView, WeightView
from pruner.passthrough_bock import BasePassthroughBlock, PassthroughBlockTabPFN


@dataclass
class TabPFNContext_2_6(BaseContext):
    @property
    def context_name(self) -> str:
        return ContextName.TABPFN2_6
    
    def load_state_dict(self, state: dict) -> None:
        self.find_backbone().load_state_dict(copy.deepcopy(state))

    def predict_for_quality(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        if isinstance(model, TabPFNClassifier):
            return model.predict_proba(X)

        if isinstance(model, TabPFNRegressor):
            return model.predict(X)

        raise RuntimeError("Kein PyTorch-Backbone im Modell gefunden.")

    def find_backbone(self, model: Optional[Any] = None) -> nn.Module:
        try:
            if model is None:
                backbone = self.model.model_
            else:
                backbone = model.model_
        except Exception as e:
            raise RuntimeError(
                "Kein initialisiertes PyTorch-Backbone im Modell gefunden."
            ) from e

        if isinstance(backbone, nn.Module):
            return backbone

        raise RuntimeError("Kein PyTorch-Backbone im Modell gefunden.")
    
    def capture_current_pruning_state(self, model: Optional[Any] = None):
        backbone = self.find_backbone(model=model)
        blocks = getattr(backbone, "blocks", None)

        if not isinstance(blocks, nn.ModuleList):
            raise RuntimeError("Kein gültiger blocks-Container gefunden.")

        state_blocks: List[ActiveTransformerBlockState] = []

        for block_idx, block in enumerate(blocks):
            block_path = f"blocks.{block_idx}"

            block_state = ActiveTransformerBlockState(
                path=block_path,
                removed=isinstance(block, BasePassthroughBlock),
                mlps=[],
            )

            if not block_state.removed:
                for mlp_idx in (0, 2):
                    mlp_path = f"{block_path}.mlp.{mlp_idx}"
                    mlp_module = self._get_module_by_path(mlp_path, model=model)

                    if not isinstance(mlp_module, nn.Linear):
                        raise RuntimeError(f"{mlp_path} ist kein nn.Linear.")

                    with torch.no_grad():
                        mask = (mlp_module.weight != 0).to(dtype=mlp_module.weight.dtype).detach().cpu().clone()

                    block_state.mlps.append(
                        ActiveMLPState(
                            path=mlp_path,
                            mask=mask,
                        )
                    )

            state_blocks.append(block_state)

        return ActivePruningState(blocks=state_blocks)
    
    def run_fast_pruning(
        self,
        pruning_state: Optional[ActivePruningState] = None,
        model: Optional[Any] = None,
    ) -> None:
        state = pruning_state if pruning_state is not None else self.current_pruning_state
        if state is None:
            return

        for block_state in state.blocks:
            parent, name = self._get_parent_and_name(block_state.path, model=model)

            if block_state.removed:
                current_block = self._get_module_by_path(block_state.path, model=model)
                passthrough = self.get_passthrough_block(template=current_block)

                if isinstance(parent, (nn.ModuleList, nn.Sequential)) and name.isdigit():
                    parent[int(name)] = passthrough
                else:
                    setattr(parent, name, passthrough)

                continue

            for mlp_state in block_state.mlps:
                mlp_module = self._get_module_by_path(mlp_state.path, model=model)

                if not isinstance(mlp_module, nn.Linear):
                    raise RuntimeError(f"{mlp_state.path} ist kein nn.Linear.")

                with torch.no_grad():
                    mask = mlp_state.mask.to(
                        device=mlp_module.weight.device,
                        dtype=mlp_module.weight.dtype,
                    )
                    mlp_module.weight.mul_(mask)

                    if mlp_module.bias is not None:
                        row_active = (mask != 0).any(dim=1).to(dtype=mlp_module.bias.dtype)
                        mlp_module.bias.mul_(row_active.to(device=mlp_module.bias.device))
    
    def _get_parent_and_name(self, path: str, model: Optional[Any] = None) -> tuple[nn.Module, str]:
        parts = path.split(".")
        if not parts:
            raise RuntimeError("Leerer Pfad ist ungültig.")

        parent_path = ".".join(parts[:-1])
        name = parts[-1]

        parent = self.find_backbone(model=model) if parent_path == "" else self._get_module_by_path(parent_path, model=model)
        return parent, name
    
    def _get_module_by_path(self, path: str, model: Optional[Any] = None) -> nn.Module:
        module: nn.Module = self.find_backbone(model=model)
        if not path:
            return module

        for part in path.split("."):
            if isinstance(module, (nn.ModuleList, nn.Sequential)) and part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)

        return module

    def has_initialized_backbone(self, model: Optional[Any] = None) -> bool:
        try:
            if model is None:
                backbone = self.model.model_
            else:
                backbone = model.model_ 
        except Exception:
            return False

        return isinstance(backbone, nn.Module)

    def snapshot_state_dict(self, model: Optional[Any] = None) -> dict:
        return copy.deepcopy(self.find_backbone(model=model).state_dict())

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

    def iter_all_linear_modules(self, model: Optional[Any] = None) -> List[nn.Linear]:
        mods: List[nn.Linear] = []
        for _, m in self.find_backbone(model=model).named_modules():
            if isinstance(m, nn.Linear) and hasattr(m, "weight") and isinstance(m.weight, torch.Tensor):
                mods.append(m)
        return mods

    def iter_prunable_linear_modules(self, model: Optional[Any] = None) -> List[nn.Linear]:
        mods: List[nn.Linear] = []
        for name, m in self.find_backbone(model=model).named_modules():
            if not isinstance(m, nn.Linear):
                continue
            if not re.fullmatch(r"blocks\.\d+\.mlp\.(0|2)", name):
                continue
            if hasattr(m, "weight") and isinstance(m.weight, torch.Tensor):
                mods.append(m)
        return mods

    def get_current_weights_abs(self, model: Optional[Any] = None) -> int:
        total = 0
        for p in self.find_backbone(model=model).parameters():
            if p is None:
                continue
            total += p.numel()
        return int(total)

    def get_current_weights_prunable(self, model: Optional[Any] = None) -> int:
        total = 0
        with torch.no_grad():
            for m in self.iter_prunable_linear_modules(model=model):
                total += int((m.weight != 0).sum().item())
        return int(total)

    def get_current_structures_abs(self, model: Optional[Any] = None) -> int:
        total = 0
        for m in self.iter_prunable_linear_modules(model=model):
            total += int(m.weight.size(0))
        return int(total)

    def get_current_structures_prunable(self, model: Optional[Any] = None) -> int:
        total = 0
        with torch.no_grad():
            for m in self.iter_prunable_linear_modules(model=model):
                total += self._count_active_outputs(m)
        return int(total)

    def get_current_weights_active_abs(self, model: Optional[Any] = None) -> int:
        total = 0
        with torch.no_grad():
            for p in self.find_backbone(model=model).parameters():
                if p is None:
                    continue
                total += int((p != 0).sum().item())
        return int(total)

    def get_current_structures_active_abs(self, model: Optional[Any] = None) -> int:
        total = 0
        with torch.no_grad():
            for m in self.iter_all_linear_modules(model=model):
                total += self._count_active_outputs(m)
        return int(total)

    def get_active_weights(self, seed: int, model: Optional[Any] = None) -> WeightView:
        params_to_prune: List[Tuple[nn.Module, str]] = []
        numels_per_param: List[int] = []

        total_elems = 0
        for module in self.iter_prunable_linear_modules(model=model):
            weight = getattr(module, "weight", None)
            if not isinstance(weight, torch.Tensor):
                continue
            if weight.dim() <= 1:
                continue

            params_to_prune.append((module, "weight"))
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

    def get_active_structs(self, seed: int, model: Optional[Any] = None) -> StructView:
        active_structs: List[Tuple[nn.Linear, int]] = []

        with torch.no_grad():
            for m in self.iter_prunable_linear_modules(model=model):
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

                active_rows = row_active.nonzero(as_tuple=False).view(-1).tolist()
                for row_idx in active_rows:
                    active_structs.append((m, int(row_idx)))

        if len(active_structs) > 1:
            gen = torch.Generator().manual_seed(int(seed))
            perm = torch.randperm(len(active_structs), generator=gen).tolist()
            active_structs = [active_structs[i] for i in perm]

        return StructView(active_structs=active_structs)

    def get_transformer_blocks(self, model: Optional[Any] = None) -> TransformerBlockView:
        backbone = self.find_backbone(model=model)
        blocks = getattr(backbone, "blocks", None)

        if not isinstance(blocks, nn.ModuleList):
            raise RuntimeError(
                "Kein Block-Container 'blocks' im TabPFN-2.6-Backbone gefunden."
            )

        return TransformerBlockView(
            container=blocks,
            path="blocks",
            block_indices=list(range(len(blocks))),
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
    
    def get_passthrough_block(self, template: Optional[nn.Module] = None) -> BasePassthroughBlock:
        return PassthroughBlockTabPFN(template=template)
    
    def print_model_overview(self, max_lines: int = 400, model: Optional[Any] = None) -> None:
        backbone = self.find_backbone(model=model)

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


    def print_all_linear_modules(self, model: Optional[Any] = None) -> None:
        backbone = self.find_backbone(model=model)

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


    def print_prunable_overview(self, model: Optional[Any] = None) -> None:
        selected: List[Tuple[str, nn.Linear]] = []

        for name, module in self.find_backbone(model=model).named_modules():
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