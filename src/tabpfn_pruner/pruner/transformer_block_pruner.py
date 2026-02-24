from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch.nn as nn

from pruner.base_pruner import BasePruner
from pruner.pruner_step import PrunerStep, TransformerBlockPrunerStep
from pruner_utils import ModelSnapshot, PrunerUtils, TabPFNContext


class PassthroughBlock(nn.Module):
    def __init__(self, template: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.save_peak_mem_factor = getattr(template, "save_peak_mem_factor", 1.0)

        if template is not None:
            for attr in ("has_separate_parameters", "is_identity", "uses_positional_encoding"):
                if hasattr(template, attr):
                    setattr(self, attr, getattr(template, attr))

    def forward(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        return x

@dataclass
class TransformerBlockCandidate:
    block_idx: int
    tested: bool = False
    success: bool = False
    metric: str = ""
    block_params: int = 0
    snapshot: Optional[ModelSnapshot] = None
    state: Optional[dict] = None


class TransformerBlockPruner(BasePruner):
    def __init__(self, *, ctx: TabPFNContext, qt_abs: float, metric: str, average: str) -> None:
        super().__init__(
            name="TransformerBlockPruner",
            shortname="TBP",
            log_label="TBP",
            ctx=ctx,
            qt_abs=qt_abs,
            metric=metric,
            average=average,
        )

        self.container_path: Optional[str] = None
        self.block_count: Optional[int] = None

        self.blocks: List[TransformerBlockCandidate] = []

        self._base_state: Optional[dict] = None
        self._blocks_ref: Optional[Union[nn.Sequential, nn.ModuleList]] = None

    @property
    def removed_indices(self) -> List[int]:
        return [b.block_idx for b in self.blocks if b.success]

    @property
    def pending_blocks(self) -> List[TransformerBlockCandidate]:
        return [b for b in self.blocks if not b.tested]

    @property
    def failed_blocks_sorted(self) -> List[TransformerBlockCandidate]:
        arr = [b for b in self.blocks if b.tested and not b.success]
        arr.sort(key=lambda x: float(x.snapshot.Q_val) if x.snapshot is not None else float("-inf"), reverse=True)
        return arr

    def get_pruner_step(self, step_index: int) -> PrunerStep:
        return TransformerBlockPrunerStep(
                step_index=int(step_index),
                shortname=str(self.shortname),
                removed_indices=list(self.removed_indices),
            )
    
    @staticmethod
    def _iter_block_containers(
        root: nn.Module,
    ) -> Iterable[Tuple[str, Union[nn.Sequential, nn.ModuleList]]]:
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
                    yield path, attr

    @staticmethod
    def _find_block_container(
        backbone: nn.Module,
    ) -> Tuple[Union[nn.Sequential, nn.ModuleList], str]:
        candidates: List[Tuple[float, str, Union[nn.Sequential, nn.ModuleList]]] = []

        for path, cont in TransformerBlockPruner._iter_block_containers(backbone):
            if len(cont) < 2:
                continue

            blocks_param = 0
            bonus = 0.0

            for b in cont:
                p = int(PrunerUtils.get_current_weights_abs(b))
                blocks_param += p

                tn = type(b).__name__.lower()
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

    def run(self) -> "TransformerBlockPruner":
        backbone = PrunerUtils.find_backbone_in_classifier(self.ctx.clf)
        self._backbone = backbone
        self._base_state = PrunerUtils.snapshot_state_dict(backbone)

        blocks, path = self._find_block_container(backbone)
        self._blocks_ref = blocks
        self.container_path = path
        self.block_count = int(len(blocks))

        self.blocks = [TransformerBlockCandidate(block_idx=i) for i in range(len(blocks))]

        print(f"[TBP] Container={path} | blocks={len(blocks)}")

        order = [i for i, b in enumerate(blocks) if not isinstance(b, PassthroughBlock)]
        print(f"[TBP] Prüfreihenfolge: {order}")

        for i in order:
            if isinstance(blocks[i], PassthroughBlock):
                continue

            cand = self.blocks[i]
            original = blocks[i]
            cand.block_params = PrunerUtils.get_current_weights_abs(original)

            blocks[i] = PassthroughBlock(template=original)

            cand.state = PrunerUtils.snapshot_state_dict(backbone)

            try:
                self._eval_and_fill_candidate(self.ctx, self.metric, self.average, cand)
                cand.tested = True

                cand_Q_val = float(cand.snapshot.Q_val) if cand.snapshot is not None else float("-inf")
                cand_t_val = float(cand.snapshot.t_infer_val) if cand.snapshot is not None else 0.0

                if cand_Q_val >= float(self.qt_abs):
                    cand.success = True
                    print(
                        f"[TBP] REMOVE {i} | params={cand.block_params} | "
                        f"{cand.metric.upper()}={cand_Q_val:.4f} >= QT_abs={self.qt_abs:.4f} | t={cand_t_val:.3f}s"
                    )
                else:
                    cand.success = False
                    blocks[i] = original
                    print(
                        f"[TBP] KEEP   {i} | {cand.metric.upper()}={cand_Q_val:.4f} < QT_abs={self.qt_abs:.4f} (Rollback)"
                    )

            except Exception as e:
                blocks[i] = original
                cand.tested = True
                cand.success = False
                cand.snapshot = None
                cand.metric = ""
                cand.state = None
                print(f"[TBP] ERROR  {i}: {type(e).__name__}: {e} (Rollback)")

        state = PrunerUtils.snapshot_state_dict(backbone)
        _, snap = PrunerUtils.evaluate_and_snapshot(
            self.ctx,
            backbone=backbone,
            metric=self.metric,
            average=self.average,
        )
        self._set_last(state=state, snapshot=snap)

        self._blocks_ref = None
        self._base_state = None
        return self

    def run_from_runner(
        self,
        step: PrunerStep,
    ) -> "TransformerBlockPruner":
        if not isinstance(step, TransformerBlockPrunerStep):
            raise TypeError(f"TBP: falscher Step-Typ: {type(step).__name__}")

        removed = sorted({int(i) for i in (step.removed_indices or [])})

        backbone = PrunerUtils.find_backbone_in_classifier(self.ctx.clf)
        self._backbone = backbone
        self._base_state = PrunerUtils.snapshot_state_dict(backbone)

        blocks, path = self._find_block_container(backbone)
        self._blocks_ref = blocks
        self.container_path = path
        self.block_count = int(len(blocks))

        self.blocks = [TransformerBlockCandidate(block_idx=i) for i in range(len(blocks))]

        print(f"[TBP/REPLAY] Container={path} | removed_indices={removed}")

        for i in removed:
            if i < 0 or i >= len(blocks):
                print(f"[TBP/REPLAY] skip invalid idx={i}")
                continue

            cand = self.blocks[i]

            if isinstance(blocks[i], PassthroughBlock):
                cand.block_params = 0
                cand.tested = True
                cand.success = True
                cand.state = PrunerUtils.snapshot_state_dict(backbone)
                self._eval_and_fill_candidate(self.ctx, self.metric, self.average, cand)

                cand_Q_val = float(cand.snapshot.Q_val) if cand.snapshot is not None else float("-inf")
                cand_t_val = float(cand.snapshot.t_infer_val) if cand.snapshot is not None else 0.0
                print(
                    f"[TBP/REPLAY] already-passthrough {i} | params=0 | "
                    f"{cand.metric.upper()}={cand_Q_val:.4f} | t={cand_t_val:.3f}s"
                )
                continue

            cand.block_params = self._apply_passthrough(blocks, i)
            cand.tested = True
            cand.success = True

            self._eval_and_fill_candidate(self.ctx, self.metric, self.average, cand)

            cand_Q_val = float(cand.snapshot.Q_val) if cand.snapshot is not None else float("-inf")
            cand_t_val = float(cand.snapshot.t_infer_val) if cand.snapshot is not None else 0.0

            print(
                f"[TBP/REPLAY] removed {i} | params={cand.block_params} | "
                f"{cand.metric.upper()}={cand_Q_val:.4f} | t={cand_t_val:.3f}s"
            )

        state = PrunerUtils.snapshot_state_dict(backbone)
        _, snap = PrunerUtils.evaluate_and_snapshot(
            self.ctx,
            backbone=backbone,
            metric=self.metric,
            average=self.average,
        )
        self._set_last(state=state, snapshot=snap)

        self._blocks_ref = None
        self._base_state = None
        return self

    def _eval_and_fill_candidate(
        self,
        ctx: TabPFNContext,
        metric: str,
        average: str,
        cand: TransformerBlockCandidate,
    ) -> None:
        backbone = PrunerUtils.find_backbone_in_classifier(ctx.clf)

        q, snap = PrunerUtils.evaluate_and_snapshot(
            ctx,
            backbone=backbone,
            metric=metric,
            average=average,
        )

        cand.metric = str(q.metric_name)
        cand.snapshot = snap

    def _apply_passthrough(self, blocks: Union[nn.Sequential, nn.ModuleList], idx: int) -> int:
        if idx < 0 or idx >= len(blocks):
            return 0
        if isinstance(blocks[idx], PassthroughBlock):
            return 0
        original = blocks[idx]
        p = PrunerUtils.get_current_weights_abs(original)
        blocks[idx] = PassthroughBlock(template=original)
        return int(p)
