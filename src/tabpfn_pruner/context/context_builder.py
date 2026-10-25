from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from tabicl import TabICLClassifier, TabICLRegressor
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion

from constants import ContextName, DatasetType, RunMode
from context.model_context import ModelContext
from context.baseline_context import BASELINE_CONTEXTS
from context.fold import Fold, InnerFold, OuterFold, OuterFoldRuntime, OuterFoldRuntimeBuilder
from context.tabiclv2_context import TabICLv2_Context
from context.tabpfn_block_context import TabPFN2BlockContext, TabPFN2_5BlockContext
from context.tabpfn_context_2_6 import TabPFNContext_2_6
from context.tabpfn_context_3 import TabPFNContext_3, TabPFNContext_3_5, TabPFNContext_3_5Fast
from dataset import Dataset
from openml_task import OpenMLTask
from run_config import RunConfig


class ContextBuilder:
    @staticmethod
    def build_context(
        cfg: RunConfig,
        task: Optional[OpenMLTask] = None,
        outer_fold_indices: Optional[List[int]] = None,
    ) -> ModelContext:
        """Load the dataset, build outer/inner fold splits, fit models, and return the appropriate context object."""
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

        if cfg.baseline_only or cfg.inner_fold > 1:
            outer_folds = ContextBuilder._build_outer_folds(
                dataset=dataset,
                seed=cfg.seed,
                n_outer_folds=cfg.outer_fold,
                n_inner_folds=0 if cfg.baseline_only else cfg.inner_fold,
            )
        elif cfg.inner_fold == 1:
            outer_folds = ContextBuilder._build_outer_folds_single(
                dataset=dataset,
                seed=cfg.seed,
                n_outer_folds=cfg.outer_fold,
                n_inner_folds=cfg.inner_fold
            )
        else:
            raise ValueError("Inner fold was < 1")

        if outer_fold_indices is not None:
            outer_folds = [outer_folds[idx] for idx in outer_fold_indices]

        device = ContextBuilder._resolve_device(None)

        if cfg.baseline_only:
            return ContextBuilder._build_baseline_context(cfg, dataset, metric, outer_folds, device)

        ctx = ContextBuilder._build_model_context(
            context_name=cfg.context,
            dataset=dataset,
            metric=metric,
            outer_folds=outer_folds,
            target_used=dataset.target_name,
            device=device,
            seed=cfg.seed,
            average=cfg.qt_avg,
        )

        print(f"Total init time: {time.perf_counter() - t0:.2f}s")

        return ctx
    
    @staticmethod
    def _build_baseline_context(
        cfg: RunConfig, dataset: Dataset, metric: str, outer_folds: List[OuterFold], device: str
    ) -> ModelContext:
        """Fit only outer models with explicitly selected baseline checkpoints."""
        context_class = BASELINE_CONTEXTS[cfg.context]
        num_classes = int(dataset.y.nunique()) if dataset.dataset_type == DatasetType.CLASSIFICATION else None
        for fold in outer_folds:
            reason = context_class.unsupported_reason(
                dataset.dataset_type, len(fold.train_fold.X), len(dataset.X.columns), num_classes,
            )
            if reason is not None:
                raise ValueError(f"{cfg.context}: {reason}")
        model = context_class.create_model(dataset.dataset_type, device, cfg.seed)
        return context_class(
            dataset=dataset, metric=metric, target_used=dataset.target_name, device=device,
            average=cfg.qt_avg,
            outer_fold_runtimes=[
                OuterFoldRuntimeBuilder.build(base_model=model, outer_fold=fold) for fold in outer_folds
            ],
        )

    @staticmethod
    def _build_outer_folds_single(
        dataset: Dataset,
        seed: int,
        n_outer_folds: int,
        n_inner_folds: int,
    ) -> list[OuterFold]:
        """Build outer folds with a single inner fold per outer fold using an 80/20 train/validation split."""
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

        for outer_idx, (train_indices, test_indices) in enumerate(outer_splits):
            train_indices = np.asarray(train_indices, dtype=int)
            test_indices = np.asarray(test_indices, dtype=int)

            X_train = X.iloc[train_indices].reset_index(drop=True)
            y_train = y[train_indices]

            X_test = X.iloc[test_indices].reset_index(drop=True)
            y_test = y[test_indices]

            train_fold = Fold(
                X=X_train,
                y=y_train,
            )
            test_fold = Fold(
                X=X_test,
                y=y_test,
            )

            split_seed = seed + outer_idx + 1

            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                X_context, X_valid, y_context, y_valid = train_test_split(
                    X_train,
                    y_train,
                    test_size=0.2,
                    random_state=split_seed,
                    stratify=y_train,
                )
            else:
                X_context, X_valid, y_context, y_valid = train_test_split(
                    X_train,
                    y_train,
                    test_size=0.2,
                    random_state=split_seed,
                )

            context_fold = Fold(
                X=X_context.reset_index(drop=True),
                y=np.asarray(y_context),
            )
            valid_fold = Fold(
                X=X_valid.reset_index(drop=True),
                y=np.asarray(y_valid),
            )

            inner_folds: list[InnerFold] = [
                InnerFold(
                    context_folds=[context_fold],
                    valid_fold=valid_fold,
                )
            ]

            outer_folds.append(
                OuterFold(
                    train_fold=train_fold,
                    inner_folds=inner_folds,
                    test_fold=test_fold,
                )
            )

        return outer_folds

    @staticmethod
    def _build_outer_folds(
        dataset: Dataset,
        seed: int,
        n_outer_folds: int,
        n_inner_folds: int,
    ) -> List[OuterFold]:
        """Build outer folds with multiple inner folds using nested stratified or regular K-Fold splitting."""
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

        outer_folds: List[OuterFold] = []

        for outer_idx, (train_indices, test_indices) in enumerate(outer_splits):
            train_indices = np.asarray(train_indices, dtype=int)
            test_indices = np.asarray(test_indices, dtype=int)

            X_train = X.iloc[train_indices].reset_index(drop=True)
            y_train = y[train_indices]

            X_test = X.iloc[test_indices].reset_index(drop=True)
            y_test = y[test_indices]

            train_fold = Fold(
                X=X_train,
                y=y_train,
            )
            test_fold = Fold(
                X=X_test,
                y=y_test,
            )

            if n_inner_folds == 0:
                outer_folds.append(
                    OuterFold(train_fold=train_fold, inner_folds=[], test_fold=test_fold)
                )
                continue

            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                inner_splitter = StratifiedKFold(
                    n_splits=n_inner_folds,
                    shuffle=True,
                    random_state=seed + outer_idx + 1,
                )
                inner_splits = list(inner_splitter.split(X_train, y_train))
            else:
                inner_splitter = KFold(
                    n_splits=n_inner_folds,
                    shuffle=True,
                    random_state=seed + outer_idx + 1,
                )
                inner_splits = list(inner_splitter.split(X_train))

            inner_fold_parts: List[Fold] = []

            for _, valid_indices in inner_splits:
                valid_indices = np.asarray(valid_indices, dtype=int)

                X_part = X_train.iloc[valid_indices].reset_index(drop=True)
                y_part = y_train[valid_indices]

                inner_fold_parts.append(
                    Fold(
                        X=X_part,
                        y=y_part,
                    )
                )

            inner_folds: List[InnerFold] = []

            for valid_idx, valid_fold in enumerate(inner_fold_parts):
                context_folds: List[Fold] = [
                    fold
                    for part_idx, fold in enumerate(inner_fold_parts)
                    if part_idx != valid_idx
                ]

                inner_folds.append(
                    InnerFold(
                        context_folds=context_folds,
                        valid_fold=valid_fold,
                    )
                )

            outer_folds.append(
                OuterFold(
                    train_fold=train_fold,
                    inner_folds=inner_folds,
                    test_fold=test_fold,
                )
            )

        return outer_folds
    
    @staticmethod
    def _resolve_device(prefer: Optional[str] = None) -> str:
        """Return the preferred device string if valid, otherwise auto-detect CUDA or fall back to CPU."""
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
        seed: int = 0,
        average: str = "macro",
    ) -> ModelContext:
        """Instantiate the correct model and context class for the given context name, dataset type, and outer folds."""
        name = str(context_name).strip()

        if name == ContextName.TABPFN2:
            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                model = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
            elif dataset.dataset_type == DatasetType.REGRESSION:
                raise ValueError(
                    "TabPFN V2 is restricted to classification in these pruning experiments."
                )
            else:
                raise ValueError(f"Unknown dataset_type: {dataset.dataset_type}")
            model.to(device)
            outer_fold_runtimes: List[OuterFoldRuntime] = []
            for outer_fold in outer_folds:
                outer_fold_runtimes.append(OuterFoldRuntimeBuilder.build(base_model=model, outer_fold=outer_fold))
            return TabPFN2BlockContext(
                outer_fold_runtimes=outer_fold_runtimes,
                dataset=dataset,
                metric=metric,
                target_used=target_used,
                device=device,
            )

        if name == ContextName.TABPFN2_5:
            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                model = TabPFNClassifier.create_default_for_version(ModelVersion.V2_5)
                model.ignore_pretraining_limits = True
            elif dataset.dataset_type == DatasetType.REGRESSION:
                model = TabPFNRegressor.create_default_for_version(ModelVersion.V2_5)
                model.ignore_pretraining_limits = True
            else:
                raise ValueError(f"Unknown dataset_type: {dataset.dataset_type}")
            model.to(device)
            outer_fold_runtimes: List[OuterFoldRuntime] = []
            for outer_fold in outer_folds:
                outer_fold_runtimes.append(OuterFoldRuntimeBuilder.build(base_model=model, outer_fold=outer_fold))
            return TabPFN2_5BlockContext(
                outer_fold_runtimes=outer_fold_runtimes,
                dataset=dataset,
                metric=metric,
                target_used=target_used,
                device=device,
            )

        if name == ContextName.TABPFN2_6:
            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                model = TabPFNClassifier.create_default_for_version(ModelVersion.V2_6)
                model.ignore_pretraining_limits = True
            elif dataset.dataset_type == DatasetType.REGRESSION:
                model = TabPFNRegressor.create_default_for_version(ModelVersion.V2_6)
                model.ignore_pretraining_limits = True
            else:
                raise ValueError(f"Unknown dataset_type: {dataset.dataset_type}")
            model.to(device)
            outer_fold_runtimes: List[OuterFoldRuntime] = []
            for outer_fold in outer_folds:
                outer_fold_runtimes.append(OuterFoldRuntimeBuilder.build(base_model=model, outer_fold=outer_fold))
            return TabPFNContext_2_6(
                outer_fold_runtimes=outer_fold_runtimes,
                dataset=dataset,
                metric=metric,
                target_used=target_used,
                device=device,
            )

        if name in {ContextName.TABPFN3, ContextName.TABPFN3_5, ContextName.TABPFN3_5_FAST}:
            model = BASELINE_CONTEXTS[name].create_model(dataset.dataset_type, device, seed)
            # Pruning changes weights/blocks between predictions. Cached training
            # representations would otherwise bypass those changes.
            model.fit_mode = "fit_preprocessors"
            context_class = {
                ContextName.TABPFN3: TabPFNContext_3,
                ContextName.TABPFN3_5: TabPFNContext_3_5,
                ContextName.TABPFN3_5_FAST: TabPFNContext_3_5Fast,
            }[name]
            return context_class(
                outer_fold_runtimes=[
                    OuterFoldRuntimeBuilder.build(base_model=model, outer_fold=fold) for fold in outer_folds
                ],
                dataset=dataset, metric=metric, target_used=target_used, device=device, average=average,
            )

        if name == ContextName.TABICLV2:
            if dataset.dataset_type == DatasetType.CLASSIFICATION:
                model = TabICLClassifier()
            elif dataset.dataset_type == DatasetType.REGRESSION:
                model = TabICLRegressor()
            else:
                raise ValueError(f"Unknown dataset_type: {dataset.dataset_type}")
            if hasattr(model, "to"):
                model.to(device)

            outer_fold_runtimes: List[OuterFoldRuntime] = []
            for outer_fold in outer_folds:
                outer_fold_runtimes.append(OuterFoldRuntimeBuilder.build(base_model=model, outer_fold=outer_fold))
            return TabICLv2_Context(
                outer_fold_runtimes=outer_fold_runtimes,
                dataset=dataset,
                metric=metric,
                target_used=target_used,
                device=device,
            )

        raise ValueError(
            f"Unknown context: {context_name!r}. "
            f"Currently allowed values are: {sorted(ContextName.ALL)}"
        )
