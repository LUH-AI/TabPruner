from __future__ import annotations

from typing import Any

import torch.nn as nn
from constants import ContextName
from context.base_context import TransformerBlockView
from context.tabpfn_context_2_6 import TabPFNContext_2_6
from pruner.passthrough_bock import BasePassthroughBlock, PassthroughBlockTabPFN3


class TabPFNContext_3(TabPFNContext_2_6):
    """Prune the ICL blocks of TabPFN-3, retaining its feature encoders and decoder."""

    @property
    def context_name(self) -> str:
        return ContextName.TABPFN3

    def get_transformer_blocks(self, model: Any = None) -> TransformerBlockView:
        blocks = self.find_backbone(model=model).icl_blocks
        if not isinstance(blocks, nn.ModuleList):
            raise RuntimeError("No block container 'icl_blocks' found in TabPFN backbone.")
        return TransformerBlockView(
            container=blocks,
            path="icl_blocks",
            block_indices=list(range(len(blocks))),
        )

    def get_passthrough_block(self, template: nn.Module | None = None) -> BasePassthroughBlock:
        return PassthroughBlockTabPFN3(template=template)


class TabPFNContext_3_5(TabPFNContext_3):
    """TabPFN-3.5 shares the ICL block layout and tuple return contract of v3."""

    @property
    def context_name(self) -> str:
        return ContextName.TABPFN3_5


class TabPFNContext_3_5Fast(TabPFNContext_3_5):
    """Use the same pruning operations with the smaller v3.5-Fast backbone."""

    @property
    def context_name(self) -> str:
        return ContextName.TABPFN3_5_FAST
