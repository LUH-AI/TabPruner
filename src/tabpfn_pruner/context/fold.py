from dataclasses import dataclass
from typing import List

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
        X = pd.concat([fold.X for fold in self.context_folds], ignore_index=True)
        y = np.concatenate([fold.y for fold in self.context_folds], axis=0)
        return Fold(X=X, y=y)


@dataclass
class OuterFold:
    inner_folds: List[InnerFold]
    test_fold: Fold

    def merged_inner_fold(self) -> Fold:
        X_parts: List[pd.DataFrame] = []
        y_parts: List[np.ndarray] = []

        for inner_fold in self.inner_folds:
            merged_context = inner_fold.merged_context_folds()
            X_parts.append(merged_context.X)
            y_parts.append(merged_context.y)

            X_parts.append(inner_fold.valid_fold.X)
            y_parts.append(inner_fold.valid_fold.y)

        X = pd.concat(X_parts, ignore_index=True)
        y = np.concatenate(y_parts, axis=0)

        X = X.drop_duplicates().reset_index(drop=True)

        if len(X) != len(y):
            raise ValueError(
                "Nach dem Mergen der inner folds passt die Länge von X und y nicht mehr zusammen. "
                "Speichere für OuterFold besser direkt den train_fold separat."
            )

        return Fold(X=X, y=y)