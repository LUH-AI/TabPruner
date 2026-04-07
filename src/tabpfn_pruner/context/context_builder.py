from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from tabicl import TabICLClassifier
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion

from constants import ContextName, DatasetType, RunMode
from context.base_context import BaseContext
from context.fold import Fold, InnerFold, OuterFold
from context.tabiclv2_context import TabICLv2_Context
from context.tabpfn_context_2 import TabPFNContext_2
from context.tabpfn_context_2_5 import TabPFNContext_2_5
from context.tabpfn_context_2_6 import TabPFNContext_2_6
from dataset import Dataset
from openml_task import OpenMLTask
from run_config import RunConfig


class ContextBuilder:
    @staticmethod
    def build_context(cfg: RunConfig, task: Optional[OpenMLTask] = None) -> BaseContext:
        t0 = time.perf_counter()
        metric: Optional[str] = None

        if cfg.mode == RunMode.TABARENA:
            if task is None:
                raise ValueError("Task was none. When used with tabarena mode, a task must given")

            metric = cfg.get_task_metric(task)

            dataset = Dataset.load_from_openml(
                dataset_id=cfg.openml_dataset_id,
                target_override=cfg.target_col,
                dataset_type=task.dataset_type,
            )
        else:
            dataset = Dataset.load_from_openml(
                dataset_id=cfg.openml_dataset_id,
                target_override=cfg.target_col,
            )

            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                metric = cfg.metric_cl
            else:
                metric = cfg.metric_reg

        dataset.print()

        outer_folds = ContextBuilder._build_outer_folds(
            dataset=dataset,
            seed=cfg.seed,
            n_outer_folds=cfg.outer_fold,
            n_inner_folds=cfg.inner_fold,
        )

        device = ContextBuilder._resolve_device(None)

        ctx = ContextBuilder._build_model_context(
            context_name=cfg.context,
            dataset=dataset,
            metric=metric,
            outer_folds=outer_folds,
            target_used=dataset.target_name,
            device=device,
        )

        print(f"Gesamtzeit init: {time.perf_counter() - t0:.2f}s")

        return ctx

    @staticmethod
    def _build_outer_folds(
        dataset: Dataset,
        seed: int,
        n_outer_folds: int,
        n_inner_folds: int,
    ) -> list[OuterFold]:
        X = dataset.X.reset_index(drop=True)
        y_series = dataset.y.reset_index(drop=True)
        y = y_series.to_numpy()

        if dataset.dataset_type == DatasetType.CLASSIFICATION:
            outer_splitter = StratifiedKFold(
                n_splits=n_outer_folds,
                shuffle=True,
                random_state=seed,
            )
            outer_splits = list(outer_splitter.split(X, y))
        else:
            outer_splitter = KFold(
                n_splits=n_outer_folds,
                shuffle=True,
                random_state=seed,
            )
            outer_splits = list(outer_splitter.split(X))

        outer_folds: list[OuterFold] = []

        for outer_idx, (trainval_indices, test_indices) in enumerate(outer_splits):
            trainval_indices = np.asarray(trainval_indices, dtype=int)
            test_indices = np.asarray(test_indices, dtype=int)

            X_trainval = X.iloc[trainval_indices].reset_index(drop=True)
            y_trainval = y[trainval_indices]

            X_test = X.iloc[test_indices].reset_index(drop=True)
            y_test = y[test_indices]

            test_fold = Fold(
                X=X_test,
                y=y_test,
            )

            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                inner_splitter = StratifiedKFold(
                    n_splits=n_inner_folds,
                    shuffle=True,
                    random_state=seed + outer_idx + 1,
                )
                inner_splits = list(inner_splitter.split(X_trainval, y_trainval))
            else:
                inner_splitter = KFold(
                    n_splits=n_inner_folds,
                    shuffle=True,
                    random_state=seed + outer_idx + 1,
                )
                inner_splits = list(inner_splitter.split(X_trainval))
            
            inner_folds: list[InnerFold] = []

            for context_indices, valid_indices in inner_splits:
                context_indices = np.asarray(context_indices, dtype=int)
                valid_indices = np.asarray(valid_indices, dtype=int)

                X_context = X_trainval.iloc[context_indices].reset_index(drop=True)
                y_context = y_trainval[context_indices]

                X_valid = X_trainval.iloc[valid_indices].reset_index(drop=True)
                y_valid = y_trainval[valid_indices]

                context_fold = Fold(
                    X=X_context,
                    y=y_context,
                )
                valid_fold = Fold(
                    X=X_valid,
                    y=y_valid,
                )

                inner_folds.append(
                    InnerFold(
                        context_folds=[context_fold],
                        valid_fold=valid_fold,
                    )
                )

            outer_folds.append(
                OuterFold(
                    inner_folds=inner_folds,
                    test_fold=test_fold,
                )
            )

        return outer_folds

    @staticmethod
    def _resolve_device(prefer: Optional[str] = None) -> str:
        if prefer in {"cpu", "cuda"}:
            return prefer
        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _build_model_context(
        context_name: str,
        dataset: Dataset,
        metric: str,
        outer_folds: list[OuterFold],
        target_used: str,
        device: str,
    ) -> BaseContext:
        name = str(context_name).strip()

        if name == ContextName.TABPFN2:
            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                model = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
            elif dataset.dataset_type == DatasetType.REGRESSION:
                raise ValueError(
                    "TabPFN V2 unterstützt keine Regression. "
                    "Nutze ModelVersion.V2_5 oder V2_6."
                )
            else:
                raise ValueError(f"Unbekannter dataset_type: {dataset.dataset_type}")
            model.to(device)
            return TabPFNContext_2(
                model=model,
                dataset=dataset,
                metric=metric,
                outer_folds=outer_folds,
                target_used=target_used,
                device=device,
            )

        if name == ContextName.TABPFN2_5:
            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                model = TabPFNClassifier.create_default_for_version(ModelVersion.V2_5)
            elif dataset.dataset_type == DatasetType.REGRESSION:
                model = TabPFNRegressor.create_default_for_version(ModelVersion.V2_5)
            else:
                raise ValueError(f"Unbekannter dataset_type: {dataset.dataset_type}")
            model.to(device)
            return TabPFNContext_2_5(
                model=model,
                dataset=dataset,
                metric=metric,
                outer_folds=outer_folds,
                target_used=target_used,
                device=device,
            )

        if name == ContextName.TABPFN2_6:
            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                model = TabPFNClassifier.create_default_for_version(ModelVersion.V2_6)
            elif dataset.dataset_type == DatasetType.REGRESSION:
                model = TabPFNRegressor.create_default_for_version(ModelVersion.V2_6)
            else:
                raise ValueError(f"Unbekannter dataset_type: {dataset.dataset_type}")
            model.to(device)
            return TabPFNContext_2_6(
                model=model,
                dataset=dataset,
                metric=metric,
                outer_folds=outer_folds,
                target_used=target_used,
                device=device,
            )

        if name == ContextName.TABICLV2:
            model = TabICLClassifier()
            if hasattr(model, "to"):
                model.to(device)

            return TabICLv2_Context(
                model=model,
                dataset=dataset,
                metric=metric,
                outer_folds=outer_folds,
                target_used=target_used,
                device=device,
            )

        raise ValueError(
            f"Unbekannter Context: {context_name!r}. "
            f"Erlaubt sind aktuell: {sorted(ContextName.ALL)}"
        )