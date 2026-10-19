from __future__ import annotations

from importlib.metadata import version
from typing import Any, ClassVar, Optional

import numpy as np
import pandas as pd
from tabicl import TabICLClassifier, TabICLRegressor
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabpfn.model_loading import prepend_cache_path

from constants import ContextName, DatasetType
from context.model_context import ModelContext


class BaselineContext(ModelContext):
    """Shared prediction interface and supported task limits for fixed baselines."""

    name: ClassVar[str]
    max_rows: ClassVar[int] = 100_000
    max_features: ClassVar[int] = 2_000
    max_classes: ClassVar[Optional[int]] = None
    classification_only: ClassVar[bool] = False

    @property
    def context_name(self) -> str:
        return self.name

    def predict_for_quality(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        if self.dataset.dataset_type == DatasetType.CLASSIFICATION:
            return np.asarray(model.predict_proba(X))
        return np.asarray(model.predict(X))

    def model_metadata(self) -> dict:
        model = self.model
        return {
            "context": self.context_name,
            "checkpoint": str(getattr(model, "checkpoint_version", getattr(model, "model_path", ""))),
            "n_estimators": model.n_estimators,
            "n_estimators_resolved": getattr(model, "n_estimators_", model.n_estimators),
            "random_state": model.random_state,
            "tabpfn_version": version("tabpfn"),
            "tabicl_version": version("tabicl"),
        }

    @classmethod
    def unsupported_reason(
        cls, dataset_type: int, train_rows: int, num_features: int, num_classes: Optional[int]
    ) -> Optional[str]:
        if cls.classification_only and dataset_type != DatasetType.CLASSIFICATION:
            return f"{cls.name} supports classification only"
        if train_rows > cls.max_rows:
            return f"training samples exceed {cls.max_rows} limit"
        if num_features > cls.max_features:
            return f"features exceed {cls.max_features} limit"
        if cls.max_classes is not None and num_classes is not None and num_classes > cls.max_classes:
            return f"classes exceed {cls.max_classes} limit"
        return None


class TabPFNBaselineContext(BaselineContext):
    version: ClassVar[ModelVersion]
    classifier_checkpoint: ClassVar[Optional[str]] = None
    regressor_checkpoint: ClassVar[Optional[str]] = None
    max_classes: ClassVar[Optional[int]] = 10

    @classmethod
    def create_model(cls, dataset_type: int, device: str, seed: int) -> Any:
        if cls.classification_only and dataset_type != DatasetType.CLASSIFICATION:
            raise ValueError(f"{cls.name} supports classification only in these experiments")
        if dataset_type == DatasetType.CLASSIFICATION:
            estimator = TabPFNClassifier
            checkpoint = cls.classifier_checkpoint
        else:
            estimator = TabPFNRegressor
            checkpoint = cls.regressor_checkpoint
        options = {"device": device, "random_state": seed, "ignore_pretraining_limits": True}
        if checkpoint is not None:
            options["model_path"] = prepend_cache_path(checkpoint)
        return estimator.create_default_for_version(cls.version, **options)


class TabPFN2BaselineContext(TabPFNBaselineContext):
    name = ContextName.TABPFN2
    version = ModelVersion.V2
    classification_only = True
    max_rows = 10_000
    max_features = 500


class TabPFN2_5BaselineContext(TabPFNBaselineContext):
    name = ContextName.TABPFN2_5
    version = ModelVersion.V2_5
    classifier_checkpoint = "tabpfn-v2.5-classifier-v2.5_default-2.ckpt"
    regressor_checkpoint = "tabpfn-v2.5-regressor-v2.5_default.ckpt"


class RealTabPFN2_5BaselineContext(TabPFNBaselineContext):
    name = ContextName.REALTABPFN2_5
    version = ModelVersion.V2_5
    classifier_checkpoint = "tabpfn-v2.5-classifier-v2.5_default.ckpt"
    regressor_checkpoint = "tabpfn-v2.5-regressor-v2.5_real.ckpt"


class TabPFN2_6BaselineContext(TabPFNBaselineContext):
    name = ContextName.TABPFN2_6
    version = ModelVersion.V2_6


class TabPFN3BaselineContext(TabPFNBaselineContext):
    name = ContextName.TABPFN3
    version = ModelVersion.V3
    max_rows = 1_000_000
    max_classes = 160


class TabPFN3_5BaselineContext(TabPFN3BaselineContext):
    name = ContextName.TABPFN3_5
    version = ModelVersion.V3_5
    max_features = 20_000


class TabPFN3_5FastBaselineContext(TabPFN3_5BaselineContext):
    name = ContextName.TABPFN3_5_FAST
    version = ModelVersion.V3_5_FAST


class TabICLBaselineContext(BaselineContext):
    name = ContextName.TABICL
    classification_only = True
    max_features = 500
    classifier_checkpoint = "tabicl-classifier-v1-20250208.ckpt"
    regressor_checkpoint = None
    n_estimators = 32

    @classmethod
    def create_model(cls, dataset_type: int, device: str, seed: int) -> Any:
        if cls.classification_only and dataset_type != DatasetType.CLASSIFICATION:
            raise ValueError(f"{cls.name} supports classification only")
        estimator = TabICLClassifier if dataset_type == DatasetType.CLASSIFICATION else TabICLRegressor
        checkpoint = cls.classifier_checkpoint if dataset_type == DatasetType.CLASSIFICATION else cls.regressor_checkpoint
        return estimator(
            checkpoint_version=checkpoint, device=device, random_state=seed, n_estimators=cls.n_estimators,
        )


class TabICLv2BaselineContext(TabICLBaselineContext):
    name = ContextName.TABICLV2
    classification_only = False
    max_features = 2_000
    classifier_checkpoint = "tabicl-classifier-v2-20260212.ckpt"
    regressor_checkpoint = "tabicl-regressor-v2-20260212.ckpt"
    n_estimators = 8


BASELINE_CONTEXTS = {
    cls.name: cls for cls in (
        TabPFN2BaselineContext, TabPFN2_5BaselineContext, RealTabPFN2_5BaselineContext,
        TabPFN2_6BaselineContext, TabPFN3BaselineContext, TabPFN3_5BaselineContext,
        TabPFN3_5FastBaselineContext, TabICLBaselineContext, TabICLv2BaselineContext,
    )
}
