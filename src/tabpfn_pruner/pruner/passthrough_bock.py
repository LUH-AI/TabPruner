from __future__ import annotations

from abc import ABC, abstractmethod
from inspect import signature
from typing import Any, Optional

import torch.nn as nn


class BasePassthroughBlock(nn.Module, ABC):
    """
    Shared base class for model-specific passthrough blocks.
    Copies optional attributes from the original block so the dummy
    behaves as similarly as possible to the replaced block.
    """
    def __init__(self, template: Optional[nn.Module] = None) -> None:
        """Initialise the passthrough block, optionally copying compatibility attributes from a template module."""
        super().__init__()

        self.save_peak_mem_factor = getattr(template, "save_peak_mem_factor", 1.0)

        if template is not None:
            for attr in (
                "has_separate_parameters",
                "is_identity",
                "uses_positional_encoding",
            ):
                if hasattr(template, attr):
                    setattr(self, attr, getattr(template, attr))

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


class PassthroughBlockTabPFN(BasePassthroughBlock):
    """
    Passthrough for TabPFN blocks.
    Typically expects the main tensor as the first positional argument
    or alternatively as x/src in kwargs.
    """
    def __init__(self, template: Optional[nn.Module] = None) -> None:
        super().__init__(template=template)
        # Recent v2.5/v2.6 blocks return (hidden states, KV cache), including
        # when no cache is requested. Older library versions return a tensor.
        if isinstance(template, PassthroughBlockTabPFN):
            # Reapplying a pruning state may replace an existing bypass. Its
            # generic forward signature no longer exposes the original API.
            self.returns_kv = template.returns_kv
        else:
            self.returns_kv = template is not None and "return_kv" in signature(template.forward).parameters

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Preserve the input and the replaced block's return convention."""
        if args:
            hidden_states = args[0]
        else:
            for key in ("x_BRCE_container", "x", "src", "hidden_states"):
                if key in kwargs:
                    hidden_states = kwargs[key]
                    break
            else:
                raise TypeError(
                    "PassthroughBlockTabPFN.forward() could not find an input tensor."
                )

        if self.returns_kv:
            # Match TabPFN's ownership-transfer convention used outside
            # gradient checkpointing: the tensor is wrapped in a one-item list.
            if isinstance(hidden_states, list):
                hidden_states = hidden_states.pop(0)
            return hidden_states, None
        return hidden_states


class PassthroughBlockTabPFN3(PassthroughBlockTabPFN):
    """Preserve the (hidden states, KV entry) contract of v3/v3.5 ICL blocks."""

    def forward(self, x_BRE: Any, *args: Any, **kwargs: Any) -> Any:
        return x_BRE, None


class PassthroughBlockTabICL(BasePassthroughBlock):
    """
    Passthrough for TabICL blocks.
    TabICL encoder typically calls blocks as block(q=..., train_size=..., rope=...).
    When need_kv=True is set, tuple-like behaviour is imitated.
    """
    def forward(
        self,
        q: Any = None,
        k: Any = None,
        v: Any = None,
        cached_kv: Any = None,
        key_padding_mask: Any = None,
        attn_mask: Any = None,
        train_size: Any = None,
        rope: Any = None,
        need_kv: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Return the query tensor unchanged, or a (q, None, None) tuple when need_kv is True."""
        if q is None:
            if len(args) > 0:
                q = args[0]
            elif "x" in kwargs:
                q = kwargs["x"]
            elif "src" in kwargs:
                q = kwargs["src"]

        if q is None:
            raise TypeError(
                "PassthroughBlockTabICL.forward() could not find an input tensor."
            )

        if need_kv:
            return q, None, None

        return q
