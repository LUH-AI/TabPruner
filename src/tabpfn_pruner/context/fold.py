from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, List

import numpy as np
import pandas as pd


@dataclass
class Fold:
    X: pd.DataFrame
    y: np.ndarray


@dataclass
class InnerFold:
    context_folds: List[Fold]
    valid_fold: Fold

    def merged_context_folds(self) -> Fold:
        """Concatenate all context folds into a single Fold by stacking their feature matrices and label arrays."""
        X = pd.concat([fold.X for fold in self.context_folds], ignore_index=True)
        y = np.concatenate([fold.y for fold in self.context_folds], axis=0)
        return Fold(X=X, y=y)


@dataclass
class OuterFold:
    train_fold: Fold
    inner_folds: List[InnerFold]
    test_fold: Fold

@dataclass
class InnerFoldRuntime:
    inner_fold: InnerFold
    model: Any


@dataclass
class OuterFoldRuntime:
    outer_fold: OuterFold
    inner_runtimes: List[InnerFoldRuntime]
    outer_model: Any

    def get_inner_model(self, inner_idx: int) -> Any:
        """Return the fitted model for the inner fold at the given index."""
        return self.inner_runtimes[inner_idx].model
    
    def get_inner_models(self) -> List[Any]:
        """Return a list of fitted models for all inner fold runtimes."""
        models: List[Any] = []
        for inner_fold_runtime in self.inner_runtimes:
            models.append(inner_fold_runtime.model)

        return models

class OuterFoldRuntimeBuilder:
    @staticmethod
    def build(
        *,
        base_model: Any,
        outer_fold: OuterFold,
    ) -> OuterFoldRuntime:
        """Fit deep-copied models for every inner context fold and for the outer training fold, returning the assembled runtime."""
        print(
            f"[BUILD][OUTER] train={len(outer_fold.train_fold.X)} | "
            f"test={len(outer_fold.test_fold.X)} | "
            f"inner_folds={len(outer_fold.inner_folds)}"
        )

        inner_runtimes: List[InnerFoldRuntime] = []

        for idx, inner_fold in enumerate(outer_fold.inner_folds, start=1):
            context_fold = inner_fold.merged_context_folds()

            print(
                f"[BUILD][INNER] {idx}/{len(outer_fold.inner_folds)} | "
                f"context={len(context_fold.X)} | "
                f"valid={len(inner_fold.valid_fold.X)}"
            )

            model = copy.deepcopy(base_model)
            model.fit(context_fold.X, context_fold.y)

            inner_runtimes.append(
                InnerFoldRuntime(
                    inner_fold=inner_fold,
                    model=model,
                )
            )

        print("[BUILD][OUTER] train outer model")

        outer_model = copy.deepcopy(base_model)
        outer_model.fit(outer_fold.train_fold.X, outer_fold.train_fold.y)

        print("[BUILD][OUTER] done")

        return OuterFoldRuntime(
            outer_fold=outer_fold,
            inner_runtimes=inner_runtimes,
            outer_model=outer_model,
        )