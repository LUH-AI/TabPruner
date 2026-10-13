from __future__ import annotations

from constants import ContextName
from context.tabpfn_context_2_6 import TabPFNContext_2_6


class TabPFN2BlockContext(TabPFNContext_2_6):
    """Pruning for the v2 checkpoint's block layout in TabPFN 9."""

    @property
    def context_name(self) -> str:
        return ContextName.TABPFN2


class TabPFN2_5BlockContext(TabPFNContext_2_6):
    """Pruning for the v2.5 checkpoint's block layout in TabPFN 9."""

    @property
    def context_name(self) -> str:
        return ContextName.TABPFN2_5
