from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tabicl import TabICLClassifier, TabICLRegressor

from constants import ContextName, DatasetType
from context.base_context import (
    ActiveMLPState,
    ActivePruningState,
    ActiveTransformerBlockState,
    BaseContext,
    StructView,
    TransformerBlockView,
    WeightView,
)
from pruner.passthrough_bock import BasePassthroughBlock, PassthroughBlockTabICL


@dataclass
class TabICLv2_Context(BaseContext):
    @property
    def context_name(self) -> str:
        """Return the context name identifier for the TabICLv2 model."""
        return ContextName.TABICLV2

    def load_state_dict(self, state: dict, model: Optional[Any] = None) -> None:
        """Load a deep copy of the given state dictionary into the model backbone."""
        self.find_backbone(model=model).load_state_dict(copy.deepcopy(state))

    def predict_for_quality(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        """Return predictions from a TabICL classifier or regressor for quality assessment."""
        if isinstance(model, TabICLClassifier):
            return np.asarray(model.predict_proba(X))
        if isinstance(model, TabICLRegressor):
            return np.asarray(model.predict(X))
        raise RuntimeError("No supported TabICL model found.")

    def find_backbone(self, model: Optional[Any] = None) -> nn.Module:
        """Locate and return the PyTorch nn.Module backbone within the given or stored model."""
        active_model = self.model if model is None else model

        preferred_attrs = [
            "model_",
            "model",
            "_model",
            "network",
            "net",
            "_net",
            "estimator_",
        ]

        for attr in preferred_attrs:
            candidate = getattr(active_model, attr, None)
            if isinstance(candidate, nn.Module):
                return candidate

        for attr in dir(active_model):
            if attr.startswith("__"):
                continue
            try:
                candidate = getattr(active_model, attr, None)
            except Exception:
                continue
            if isinstance(candidate, nn.Module):
                return candidate

        raise RuntimeError("No PyTorch backbone found in TabICLv2 model.")

    def has_initialized_backbone(self, model: Optional[Any] = None) -> bool:
        """Return True if the model has an accessible, initialized PyTorch backbone."""
        try:
            backbone = self.find_backbone(model=model)
        except Exception:
            return False
        return isinstance(backbone, nn.Module)

    def snapshot_state_dict(self, model: Optional[Any] = None) -> dict:
        """Return a deep copy of the backbone's current state dictionary."""
        return copy.deepcopy(self.find_backbone(model=model).state_dict())

    def _get_module_by_path(self, path: str, model: Optional[Any] = None) -> nn.Module:
        """Traverse the backbone by a dot-separated path and return the target submodule."""
        module: nn.Module = self.find_backbone(model=model)
        if not path:
            return module

        for part in path.split("."):
            if isinstance(module, (nn.ModuleList, nn.Sequential)) and part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)

        return module

    def _get_parent_and_name(
        self,
        path: str,
        model: Optional[Any] = None,
    ) -> Tuple[nn.Module, str]:
        """Return the parent module and the final attribute name for a dot-separated path."""
        parts = path.split(".")
        if not parts:
            raise RuntimeError("Empty path is invalid.")

        parent_path = ".".join(parts[:-1])
        name = parts[-1]

        parent = (
            self.find_backbone(model=model)
            if parent_path == ""
            else self._get_module_by_path(parent_path, model=model)
        )
        return parent, name

    def _iter_prunable_linear_named_modules(
        self,
        model: Optional[Any] = None,
    ) -> List[Tuple[str, nn.Linear]]:
        """Return a list of (name, module) pairs for all prunable MLP linear layers in the backbone."""
        modules: List[Tuple[str, nn.Linear]] = []

        for name, module in self.find_backbone(model=model).named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not re.fullmatch(
                r"icl_predictor\.tf_icl\.blocks\.\d+\.(linear1|linear2)",
                name,
            ):
                continue
            if not hasattr(module, "weight") or not isinstance(module.weight, torch.Tensor):
                continue
            modules.append((name, module))

        if not modules:
            raise RuntimeError("No prunable MLP linear modules found in TabICLv2 backbone.")

        return modules

    def iter_prunable_linear_modules(self, model: Optional[Any] = None) -> List[nn.Linear]:
        """Return a list of all prunable MLP linear modules in the backbone."""
        return [module for _, module in self._iter_prunable_linear_named_modules(model=model)]

    def iter_all_linear_modules(self, model: Optional[Any] = None) -> List[nn.Linear]:
        """Return a list of all nn.Linear modules with valid weight tensors in the backbone."""
        modules: List[nn.Linear] = []
        for _, module in self.find_backbone(model=model).named_modules():
            if isinstance(module, nn.Linear) and hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
                modules.append(module)
        return modules

    def _get_block_container(self, model: Optional[Any] = None) -> nn.ModuleList:
        """Return the transformer block container at 'icl_predictor.tf_icl.blocks' in the backbone."""
        backbone = self.find_backbone(model=model)
        blocks = getattr(
            getattr(getattr(backbone, "icl_predictor", None), "tf_icl", None),
            "blocks",
            None,
        )

        if not isinstance(blocks, nn.ModuleList):
            raise RuntimeError(
                "No block container 'icl_predictor.tf_icl.blocks' found in TabICLv2 backbone."
            )

        return blocks

    def capture_current_pruning_state(
        self,
        model: Optional[Any] = None,
    ) -> ActivePruningState:
        """Snapshot the current pruning state of all transformer blocks and their MLP weight masks."""
        blocks = self._get_block_container(model=model)
        state_blocks: List[ActiveTransformerBlockState] = []

        for block_idx, block in enumerate(blocks):
            block_path = f"icl_predictor.tf_icl.blocks.{block_idx}"

            block_state = ActiveTransformerBlockState(
                path=block_path,
                removed=isinstance(block, BasePassthroughBlock),
                mlps=[],
            )

            if not block_state.removed:
                for linear_name in ("linear1", "linear2"):
                    mlp_path = f"{block_path}.{linear_name}"
                    mlp_module = self._get_module_by_path(mlp_path, model=model)

                    if not isinstance(mlp_module, nn.Linear):
                        raise RuntimeError(f"{mlp_path} is not an nn.Linear.")

                    with torch.no_grad():
                        mask = (mlp_module.weight != 0).to(
                            dtype=mlp_module.weight.dtype
                        ).detach().cpu().clone()

                    block_state.mlps.append(
                        ActiveMLPState(
                            path=mlp_path,
                            mask=mask,
                        )
                    )

            state_blocks.append(block_state)

        return ActivePruningState(blocks=state_blocks)

    def backup_materialization(
        self,
        pruning_state: Optional[ActivePruningState],
        model: Optional[Any] = None,
    ) -> dict:
        """Create a backup of all blocks and MLP tensors that would be modified by the given pruning state."""
        if pruning_state is None:
            return {
                "blocks": {},
                "tensors": {},
            }

        block_backups: Dict[int, nn.Module] = {}
        tensor_backups: Dict[str, Dict[str, torch.Tensor]] = {}

        block_view = self.get_transformer_blocks(model=model)
        container = block_view.container

        for block_state in pruning_state.blocks:
            parts = block_state.path.split(".")
            if len(parts) < 1:
                raise RuntimeError(f"Invalid block path: {block_state.path}")

            block_idx = int(parts[-1])

            if block_state.removed:
                if block_idx not in block_backups:
                    block_backups[block_idx] = container[block_idx]
                continue

            for mlp_state in block_state.mlps:
                mask = mlp_state.mask
                if not isinstance(mask, torch.Tensor):
                    continue

                if torch.all(mask != 0):
                    continue

                if mlp_state.path in tensor_backups:
                    continue

                mlp_module = self._get_module_by_path(mlp_state.path, model=model)

                if not isinstance(mlp_module, nn.Linear):
                    raise RuntimeError(f"{mlp_state.path} is not an nn.Linear.")

                saved: Dict[str, torch.Tensor] = {
                    "weight": mlp_module.weight.detach().clone()
                }

                if mlp_module.bias is not None:
                    saved["bias"] = mlp_module.bias.detach().clone()

                tensor_backups[mlp_state.path] = saved

        return {
            "blocks": block_backups,
            "tensors": tensor_backups,
        }

    def restore_materialization(
        self,
        backup: Any,
        model: Optional[Any] = None,
    ) -> None:
        """Restore previously backed-up blocks and MLP weight tensors into the model."""
        if not backup:
            return

        block_backups = backup.get("blocks", {})
        tensor_backups = backup.get("tensors", {})

        if block_backups:
            block_view = self.get_transformer_blocks(model=model)
            container = block_view.container

            for block_idx, original_block in block_backups.items():
                container[int(block_idx)] = original_block

        for path, saved in tensor_backups.items():
            mlp_module = self._get_module_by_path(path, model=model)

            if not isinstance(mlp_module, nn.Linear):
                raise RuntimeError(f"{path} is not an nn.Linear.")

            with torch.no_grad():
                mlp_module.weight.copy_(saved["weight"])

                if mlp_module.bias is not None and "bias" in saved:
                    mlp_module.bias.copy_(saved["bias"])

    def run_fast_pruning(
        self,
        pruning_state: Optional[ActivePruningState] = None,
        model: Optional[Any] = None,
    ) -> None:
        """Apply the pruning state to the model by zeroing masked weights and replacing removed blocks with passthroughs."""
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
                    raise RuntimeError(f"{mlp_state.path} is not an nn.Linear.")

                with torch.no_grad():
                    mask = mlp_state.mask.to(
                        device=mlp_module.weight.device,
                        dtype=mlp_module.weight.dtype,
                    )
                    mlp_module.weight.mul_(mask)

                    if mlp_module.bias is not None:
                        row_active = (mask != 0).any(dim=1).to(dtype=mlp_module.bias.dtype)
                        mlp_module.bias.mul_(row_active.to(device=mlp_module.bias.device))

    def _count_active_outputs(self, module: nn.Linear) -> int:
        """Count the number of output rows in an nn.Linear that have at least one non-zero weight or bias value."""
        weight = module.weight
        mask = getattr(module, "weight_mask", None)
        active_mask = mask if mask is not None else (weight != 0)

        row_active = (active_mask.view(weight.size(0), -1).sum(dim=1) > 0)

        bias = getattr(module, "bias", None)
        if isinstance(bias, torch.Tensor):
            row_active = row_active | (bias != 0)

        return int(row_active.sum().item())

    def _count_active_outputs_from_mask(self, mask: torch.Tensor) -> int:
        """Count the number of output rows with at least one non-zero entry in the given weight mask."""
        row_active = (mask.view(mask.size(0), -1) != 0).any(dim=1)
        return int(row_active.sum().item())

    def _iter_active_state_mlps(self) -> List[ActiveMLPState]:
        """Return a flat list of MLP states for all non-removed blocks in the current pruning state."""
        if self.current_pruning_state is None:
            raise RuntimeError("working_state is not initialized.")

        mlps: List[ActiveMLPState] = []

        for block_state in self.current_pruning_state.blocks:
            if block_state.removed:
                continue
            mlps.extend(block_state.mlps)

        return mlps

    def get_current_weights_abs(self, model: Optional[Any] = None) -> int:
        """Return the total number of parameters in the backbone, including all weights and biases."""
        total = 0
        for param in self.find_backbone(model=model).parameters():
            if param is not None:
                total += param.numel()
        return int(total)

    def get_current_weights_prunable(self, model: Optional[Any] = None) -> int:
        """Return the count of non-zero weights across all prunable MLP linear modules."""
        if model is not None:
            total = 0
            with torch.no_grad():
                for module in self.iter_prunable_linear_modules(model=model):
                    total += int((module.weight != 0).sum().item())
            return int(total)

        total = 0
        with torch.no_grad():
            for mlp_state in self._iter_active_state_mlps():
                mask = mlp_state.mask
                if not isinstance(mask, torch.Tensor):
                    continue
                total += int((mask != 0).sum().item())

        return int(total)

    def get_current_structures_abs(self, model: Optional[Any] = None) -> int:
        """Return the total number of output rows across all prunable MLP linear modules."""
        total = 0
        for module in self.iter_prunable_linear_modules(model=model):
            total += int(module.weight.size(0))
        return int(total)

    def get_current_structures_prunable(self, model: Optional[Any] = None) -> int:
        """Return the count of active (non-zero) output structures across all prunable MLP linear modules."""
        if model is not None:
            total = 0
            with torch.no_grad():
                for module in self.iter_prunable_linear_modules(model=model):
                    total += self._count_active_outputs(module)
            return int(total)

        total = 0
        with torch.no_grad():
            for mlp_state in self._iter_active_state_mlps():
                mask = mlp_state.mask
                if not isinstance(mask, torch.Tensor):
                    continue
                total += self._count_active_outputs_from_mask(mask)

        return int(total)

    def get_current_weights_active_abs(self, model: Optional[Any] = None) -> int:
        """Return the total count of non-zero parameter values across the entire backbone."""
        if model is not None:
            total = 0
            with torch.no_grad():
                for param in self.find_backbone(model=model).parameters():
                    if param is not None:
                        total += int((param != 0).sum().item())
            return int(total)

        base_active_total = self.get_current_weights_active_abs(model=self.model)
        base_prunable_active = self.get_current_weights_prunable(model=self.model)
        state_prunable_active = self.get_current_weights_prunable(model=None)

        return int(base_active_total - base_prunable_active + state_prunable_active)

    def get_current_structures_active_abs(self, model: Optional[Any] = None) -> int:
        """Return the total count of active output structures across all linear modules in the backbone."""
        if model is not None:
            total = 0
            with torch.no_grad():
                for module in self.iter_all_linear_modules(model=model):
                    total += self._count_active_outputs(module)
            return int(total)

        base_active_total = self.get_current_structures_active_abs(model=self.model)
        base_prunable_active = self.get_current_structures_prunable(model=self.model)
        state_prunable_active = self.get_current_structures_prunable(model=None)

        return int(base_active_total - base_prunable_active + state_prunable_active)

    def get_active_weights(
        self,
        *,
        seed: Optional[int] = None,
        model: Optional[Any] = None,
    ) -> WeightView:
        """Build and return a shuffled WeightView of all non-zero weight indices across active MLP layers."""
        if self.current_pruning_state is None:
            raise RuntimeError("working_state is not initialized.")

        params_to_prune: List[str] = []
        numels_per_param: List[int] = []

        total_elems = 0
        for block_state in self.current_pruning_state.blocks:
            if block_state.removed:
                continue

            for mlp_state in block_state.mlps:
                mask = mlp_state.mask
                if not isinstance(mask, torch.Tensor):
                    continue
                if mask.dim() <= 1:
                    continue

                params_to_prune.append(mlp_state.path)
                numel = int(mask.numel())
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
            for block_state in self.current_pruning_state.blocks:
                if block_state.removed:
                    continue

                for mlp_state in block_state.mlps:
                    mask = mlp_state.mask
                    if not isinstance(mask, torch.Tensor):
                        continue
                    if mask.dim() <= 1:
                        continue

                    numel = int(mask.numel())
                    active_local = (mask != 0).view(-1).cpu()
                    active_global[offset: offset + numel] = active_local
                    offset += numel

        active_indices = active_global.nonzero(as_tuple=False).view(-1).to(torch.long)

        if active_indices.numel() > 1:
            gen = torch.Generator()
            if seed is not None:
                gen.manual_seed(int(seed))
            perm = torch.randperm(active_indices.numel(), generator=gen)
            active_indices = active_indices[perm]

        return WeightView(
            params_to_prune=params_to_prune,
            numels_per_param=numels_per_param,
            active_indices=active_indices,
        )

    def get_active_structs(
        self,
        *,
        seed: Optional[int] = None,
        model: Optional[Any] = None,
    ) -> StructView:
        """Build and return a shuffled StructView of all active output-row indices across active MLP layers."""
        if self.current_pruning_state is None:
            raise RuntimeError("working_state is not initialized.")

        active_structs: List[Tuple[str, int]] = []

        with torch.no_grad():
            for block_state in self.current_pruning_state.blocks:
                if block_state.removed:
                    continue

                for mlp_state in block_state.mlps:
                    mask = mlp_state.mask
                    if not isinstance(mask, torch.Tensor):
                        continue

                    row_active = (mask.view(mask.size(0), -1).sum(dim=1) > 0)
                    active_rows = row_active.nonzero(as_tuple=False).view(-1).tolist()

                    for row_idx in active_rows:
                        active_structs.append((mlp_state.path, int(row_idx)))

        if len(active_structs) > 1:
            gen = torch.Generator()
            if seed is not None:
                gen.manual_seed(int(seed))
            perm = torch.randperm(len(active_structs), generator=gen).tolist()
            active_structs = [active_structs[i] for i in perm]

        return StructView(active_structs=active_structs)

    def get_transformer_blocks(self, model: Optional[Any] = None) -> TransformerBlockView:
        """Return a TransformerBlockView wrapping all transformer blocks in the backbone."""
        blocks = self._get_block_container(model=model)

        return TransformerBlockView(
            container=blocks,
            path="icl_predictor.tf_icl.blocks",
            block_indices=list(range(len(blocks))),
        )

    def get_passthrough_block(self, template: Optional[nn.Module] = None) -> BasePassthroughBlock:
        """Create and return a TabICL-specific passthrough block based on the given template module."""
        return PassthroughBlockTabICL(template=template)

    def print_model_overview(self, max_lines: int = 400, model: Optional[Any] = None) -> None:
        """Print a formatted overview of all named modules in the backbone, up to max_lines lines."""
        backbone = self.find_backbone(model=model)

        print("\n" + "=" * 100)
        print(f"Model overview for {self.context_name}")
        print(f"Backbone type: {type(backbone).__name__}")
        print("=" * 100)

        lines_printed = 0
        for name, module in backbone.named_modules():
            indent = "  " * name.count(".")
            module_type = type(module).__name__

            extra = ""
            if isinstance(module, nn.Linear):
                weight = getattr(module, "weight", None)
                if isinstance(weight, torch.Tensor):
                    extra = f"  weight_shape={tuple(weight.shape)}"

            display_name = name if name else "<root>"
            print(f"{indent}{display_name}: {module_type}{extra}")

            lines_printed += 1
            if lines_printed >= max_lines:
                print(f"... truncated after {max_lines} lines")
                break

        print("=" * 100 + "\n")

    def print_all_linear_modules(self, model: Optional[Any] = None) -> None:
        """Print the name, weight shape, and bias shape of every nn.Linear module in the backbone."""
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
        """Print the name and weight shape of each prunable MLP linear module in the backbone."""
        selected = self._iter_prunable_linear_named_modules(model=model)

        print("\n" + "=" * 100)
        print(f"Prunable overview for {self.context_name}")
        print("=" * 100)

        for name, module in selected:
            print(f"{name:<80} weight={tuple(module.weight.shape)}")

        print(f"\nTotal prunable modules: {len(selected)}")
        print("=" * 100 + "\n")