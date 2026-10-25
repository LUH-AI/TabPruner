from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tabpfn import TabPFNClassifier, TabPFNRegressor

from constants import ContextName
from context.base_context import (
    ActiveMLPState,
    ActivePruningState,
    ActiveTransformerBlockState,
    BaseContext,
    StructView,
    TransformerBlockView,
    WeightView,
)
from pruner.passthrough_bock import BasePassthroughBlock, PassthroughBlockTabPFN


@dataclass
class TabPFNContext_2_6(BaseContext):
    @property
    def context_name(self) -> str:
        """Return the context name identifier for the TabPFN 2.6 model."""
        return ContextName.TABPFN2_6

    def load_state_dict(self, state: dict) -> None:
        """Load a deep copy of the given state dictionary into the model backbone."""
        self.find_backbone().load_state_dict(copy.deepcopy(state))

    def predict_for_quality(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        """Return predictions from a TabPFN classifier or regressor for quality assessment."""
        if isinstance(model, TabPFNClassifier):
            return model.predict_proba(X)

        if isinstance(model, TabPFNRegressor):
            return model.predict(X)

        raise RuntimeError("No PyTorch backbone found in model.")

    def find_backbone(self, model: Optional[Any] = None) -> nn.Module:
        """Return the PyTorch nn.Module backbone from the given or stored model via the model_ attribute."""
        try:
            if model is None:
                backbone = self.model.model_
            else:
                backbone = model.model_
        except Exception as e:
            raise RuntimeError(
                "No initialized PyTorch backbone found in model."
            ) from e

        if isinstance(backbone, nn.Module):
            return backbone

        raise RuntimeError("No PyTorch backbone found in model.")

    def capture_current_pruning_state(self, model: Optional[Any] = None) -> ActivePruningState:
        """Snapshot the current pruning state of all transformer blocks and their MLP weight masks."""
        block_view = self.get_transformer_blocks(model=model)
        blocks = block_view.container

        state_blocks: List[ActiveTransformerBlockState] = []

        for block_idx, block in enumerate(blocks):
            block_path = f"{block_view.path}.{block_idx}"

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
                        raise RuntimeError(f"{mlp_path} is not an nn.Linear.")

                    with torch.no_grad():
                        mask = (
                            (mlp_module.weight != 0)
                            .to(dtype=mlp_module.weight.dtype)
                            .detach()
                            .cpu()
                            .clone()
                        )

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
            container_path, block_index = block_state.path.rsplit(".", 1)
            if container_path != block_view.path:
                raise RuntimeError(f"Invalid block path: {block_state.path}")

            block_idx = int(block_index)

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

    def _get_parent_and_name(self, path: str, model: Optional[Any] = None) -> tuple[nn.Module, str]:
        """Return the parent module and the final attribute name for a dot-separated path."""
        parts = path.split(".")
        if not parts:
            raise RuntimeError("Empty path is invalid.")

        parent_path = ".".join(parts[:-1])
        name = parts[-1]

        parent = self.find_backbone(model=model) if parent_path == "" else self._get_module_by_path(parent_path, model=model)
        return parent, name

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

    def _get_block_state_by_path(
        self,
        pruning_state: ActivePruningState,
        block_path: str,
    ) -> ActiveTransformerBlockState:
        """Look up and return the ActiveTransformerBlockState matching the given block path."""
        for block_state in pruning_state.blocks:
            if block_state.path == block_path:
                return block_state
        raise RuntimeError(f"No block state found for {block_path}")

    def has_initialized_backbone(self, model: Optional[Any] = None) -> bool:
        """Return True if the model has an accessible, initialized PyTorch backbone."""
        try:
            if model is None:
                backbone = self.model.model_
            else:
                backbone = model.model_
        except Exception:
            return False

        return isinstance(backbone, nn.Module)

    def snapshot_state_dict(self, model: Optional[Any] = None) -> dict:
        """Return a deep copy of the backbone's current state dictionary."""
        return copy.deepcopy(self.find_backbone(model=model).state_dict())

    def _count_active_outputs(self, m: nn.Linear) -> int:
        """Count the number of output rows in an nn.Linear that have at least one non-zero weight or bias value."""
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


    def iter_all_linear_modules(self, model: Optional[Any] = None) -> List[nn.Linear]:
        """Return a list of all nn.Linear modules with valid weight tensors in the backbone."""
        mods: List[nn.Linear] = []
        for _, m in self.find_backbone(model=model).named_modules():
            if isinstance(m, nn.Linear) and hasattr(m, "weight") and isinstance(m.weight, torch.Tensor):
                mods.append(m)
        return mods


    def iter_prunable_linear_modules(self, model: Optional[Any] = None) -> List[nn.Linear]:
        """Return the two MLP projections in each prunable transformer block."""
        mods: List[nn.Linear] = []
        block_path = re.escape(self.get_transformer_blocks(model=model).path)
        for name, m in self.find_backbone(model=model).named_modules():
            if not isinstance(m, nn.Linear):
                continue
            if not re.fullmatch(rf"{block_path}\.\d+\.mlp\.(0|2)", name):
                continue
            if hasattr(m, "weight") and isinstance(m.weight, torch.Tensor):
                mods.append(m)
        return mods


    def get_current_weights_abs(self, model: Optional[Any] = None) -> int:
        """Return the total number of parameters in the backbone, including all weights and biases."""
        total = 0
        for p in self.find_backbone(model=model).parameters():
            if p is None:
                continue
            total += p.numel()
        return int(total)


    def get_current_weights_prunable(self, model: Optional[Any] = None) -> int:
        """Return the count of non-zero weights across all prunable MLP linear modules."""
        if model is not None:
            total = 0
            with torch.no_grad():
                for m in self.iter_prunable_linear_modules(model=model):
                    total += int((m.weight != 0).sum().item())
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
        for m in self.iter_prunable_linear_modules(model=model):
            total += int(m.weight.size(0))
        return int(total)


    def get_current_structures_prunable(self, model: Optional[Any] = None) -> int:
        """Return the count of active (non-zero) output structures across all prunable MLP linear modules."""
        if model is not None:
            total = 0
            with torch.no_grad():
                for m in self.iter_prunable_linear_modules(model=model):
                    total += self._count_active_outputs(m)
            return int(total)

        total = 0
        with torch.no_grad():
            for mlp_state in self._iter_active_state_mlps():
                mask = mlp_state.mask
                if not isinstance(mask, torch.Tensor):
                    continue
                total += self._count_active_outputs_from_mask(mask)

        return int(total)


    def _removed_nonprunable_counts(self) -> tuple[int, int]:
        """Account for attention, biases and norms removed by pending block pruning."""
        weights = structures = 0
        for block_state in self._get_pruning_state_for_eval(use_working_state=True).blocks:
            if not block_state.removed:
                continue
            block = self._get_module_by_path(block_state.path)
            if isinstance(block, BasePassthroughBlock):
                continue
            prunable_mlps = [self._get_module_by_path(mlp.path) for mlp in block_state.mlps]
            weights += sum(int((parameter != 0).sum().item()) for parameter in block.parameters())
            weights -= sum(int((mlp.weight != 0).sum().item()) for mlp in prunable_mlps)
            structures += sum(self._count_active_outputs(module) for module in block.modules()
                              if isinstance(module, nn.Linear) and module not in prunable_mlps)
        return weights, structures

    def get_current_weights_active_abs(self, model: Optional[Any] = None) -> int:
        """Return the total count of non-zero parameter values across the entire backbone."""
        if model is not None:
            total = 0
            with torch.no_grad():
                for p in self.find_backbone(model=model).parameters():
                    if p is None:
                        continue
                    total += int((p != 0).sum().item())
            return int(total)

        base_active_total = self.get_current_weights_active_abs(model=self.model)
        base_prunable_active = self.get_current_weights_prunable(model=self.model)
        state_prunable_active = self.get_current_weights_prunable(model=None)

        removed_weights, _ = self._removed_nonprunable_counts()
        return int(base_active_total - base_prunable_active + state_prunable_active - removed_weights)


    def get_current_structures_active_abs(self, model: Optional[Any] = None) -> int:
        """Return the total count of active output structures across all linear modules in the backbone."""
        if model is not None:
            total = 0
            with torch.no_grad():
                for m in self.iter_all_linear_modules(model=model):
                    total += self._count_active_outputs(m)
            return int(total)

        base_active_total = self.get_current_structures_active_abs(model=self.model)
        base_prunable_active = self.get_current_structures_prunable(model=self.model)
        state_prunable_active = self.get_current_structures_prunable(model=None)

        _, removed_structures = self._removed_nonprunable_counts()
        return int(base_active_total - base_prunable_active + state_prunable_active - removed_structures)


    def get_active_weights(self, seed: int, model: Optional[Any] = None) -> WeightView:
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
            gen = torch.Generator().manual_seed(int(seed))
            perm = torch.randperm(active_indices.numel(), generator=gen)
            active_indices = active_indices[perm]

        return WeightView(
            params_to_prune=params_to_prune,
            numels_per_param=numels_per_param,
            active_indices=active_indices,
        )


    def get_active_structs(self, seed: int, model: Optional[Any] = None) -> StructView:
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
            gen = torch.Generator().manual_seed(int(seed))
            perm = torch.randperm(len(active_structs), generator=gen).tolist()
            active_structs = [active_structs[i] for i in perm]

        return StructView(active_structs=active_structs)


    def get_transformer_blocks(self, model: Optional[Any] = None) -> TransformerBlockView:
        """Return a TransformerBlockView wrapping all transformer blocks in the backbone."""
        backbone = self.find_backbone(model=model)
        blocks = getattr(backbone, "blocks", None)

        if not isinstance(blocks, nn.ModuleList):
            raise RuntimeError(
                "No block container 'blocks' found in TabPFN-2.6 backbone."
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
        """Discover and return all non-empty nn.Sequential and nn.ModuleList containers in the given module tree."""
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
        """Return the total number of parameters in the given module."""
        total = 0
        for param in module.parameters():
            if param is None:
                continue
            total += param.numel()
        return int(total)

    def get_passthrough_block(self, template: Optional[nn.Module] = None) -> BasePassthroughBlock:
        """Create and return a TabPFN-specific passthrough block based on the given template module."""
        return PassthroughBlockTabPFN(template=template)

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
        selected: List[Tuple[str, nn.Linear]] = []
        block_path = re.escape(self.get_transformer_blocks(model=model).path)

        for name, module in self.find_backbone(model=model).named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not hasattr(module, "weight") or not isinstance(module.weight, torch.Tensor):
                continue
            if re.fullmatch(rf"{block_path}\.\d+\.mlp\.(0|2)", name):
                selected.append((name, module))

        print("\n" + "=" * 100)
        print(f"Prunable overview for {self.context_name}")
        print("=" * 100)

        for name, module in selected:
            print(f"{name:<80} weight={tuple(module.weight.shape)}")

        print(f"\nTotal prunable modules: {len(selected)}")
        print("=" * 100 + "\n")
