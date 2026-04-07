from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import torch.nn as nn


class BasePassthroughBlock(nn.Module, ABC):
    """
    Gemeinsame Elternklasse für modellspezifische Passthrough-Blöcke.
    Kopiert optionale Eigenschaften vom Originalblock, damit der Dummy
    sich möglichst ähnlich zum ersetzten Block verhält.
    """
    def __init__(self, template: Optional[nn.Module] = None) -> None:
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
    Passthrough für TabPFN-Blöcke.
    Erwartet typischerweise den Haupttensor als erstes positionsbasiertes
    Argument oder alternativ als x/src in kwargs.
    """
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if len(args) > 0:
            return args[0]

        for key in ("x", "src", "hidden_states"):
            if key in kwargs:
                return kwargs[key]

        raise TypeError(
            "PassthroughBlockTabPFN.forward() konnte keinen Eingabetensor finden."
        )


class PassthroughBlockTabICL(BasePassthroughBlock):
    """
    Passthrough für TabICL-Blöcke.
    TabICL-Encoder ruft Blöcke typischerweise als block(q=..., train_size=..., rope=...) auf.
    Wenn need_kv=True gesetzt ist, wird tuple-artiges Verhalten imitiert.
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
        if q is None:
            if len(args) > 0:
                q = args[0]
            elif "x" in kwargs:
                q = kwargs["x"]
            elif "src" in kwargs:
                q = kwargs["src"]

        if q is None:
            raise TypeError(
                "PassthroughBlockTabICL.forward() konnte keinen Eingabetensor finden."
            )

        if need_kv:
            return q, None, None

        return q