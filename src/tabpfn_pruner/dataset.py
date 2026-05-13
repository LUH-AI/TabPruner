from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import json
import openml
import pandas as pd

from constants import DatasetType
from paths import project_path


@dataclass
class Dataset:
    dataset_id: int
    dataset_name: str
    dataset_type: int
    target_name: str
    data_frame: pd.DataFrame

    @property
    def X(self) -> pd.DataFrame:
        """Return the feature DataFrame with the target column removed."""
        return self.data_frame.drop(columns=[self.target_name])

    @property
    def y(self) -> pd.Series:
        """Return the target column as a Series."""
        return self.data_frame[self.target_name]

    @classmethod
    def load_from_openml(
        cls,
        dataset_id: int,
        target_override: Optional[str] = None,
        dataset_type: Optional[int] = None,
        cache_dir: Optional[Path] = None,
    ) -> "Dataset":
        """Load or download an OpenML dataset, caching it as a parquet file, and return a Dataset instance."""
        base_dir = cls._resolve_cache_dir(cache_dir)
        ds_dir = base_dir / f"openml_{dataset_id}"
        parquet_path = ds_dir / "data.parquet"

        ds_dir.mkdir(parents=True, exist_ok=True)

        meta = cls.get_meta_from_id(dataset_id=dataset_id, cache_dir=cache_dir)

        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)

            target_name = target_override or meta.get("target_name")
            if target_name is None:
                raise ValueError(
                    "No target_name available. Set target_override or store target_name in the cache."
                )

            if target_name not in df.columns:
                raise ValueError(
                    f"Target column {target_name!r} is not present in dataset {dataset_id}."
                )

            resolved_dataset_type = dataset_type
            if resolved_dataset_type is None:
                resolved_dataset_type = cls._infer_dataset_type(df, target_name)

            return cls(
                dataset_id=int(meta["dataset_id"]),
                dataset_name=str(meta["dataset_name"]),
                dataset_type=int(resolved_dataset_type),
                target_name=str(target_name),
                data_frame=df,
            )

        ds = openml.datasets.get_dataset(dataset_id)

        target_name = target_override or meta.get("target_name") or ds.default_target_attribute
        if target_name is None:
            raise ValueError(f"Could not determine target for dataset {dataset_id}.")

        dataset_name = str(meta.get("dataset_name") or ds.name)

        X, y, _, _ = ds.get_data(target=target_name)
        df = pd.concat([X, y.rename(target_name)], axis=1)

        resolved_dataset_type = dataset_type
        if resolved_dataset_type is None:
            resolved_dataset_type = cls._infer_dataset_type(df, target_name)

        df.to_parquet(parquet_path, index=False)

        return cls(
            dataset_id=int(dataset_id),
            dataset_name=dataset_name,
            dataset_type=int(resolved_dataset_type),
            target_name=target_name,
            data_frame=df,
        )

    @staticmethod
    def get_meta_from_id(
        dataset_id: int,
        cache_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Retrieve or fetch and cache the metadata dict (name, target, sample/feature counts) for an OpenML dataset."""
        base_dir = Dataset._resolve_cache_dir(cache_dir)
        ds_dir = base_dir / f"openml_{dataset_id}"
        meta_path = ds_dir / "meta.json"

        ds_dir.mkdir(parents=True, exist_ok=True)

        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)

        ds: openml.OpenMLDataset = openml.datasets.get_dataset(
            dataset_id,
            download_data=False,
            download_qualities=True,
            download_features_meta_data=False,
        )

        num_samples_raw = None
        num_features_raw = None

        if ds.qualities is not None:
            num_samples_raw = ds.qualities.get("NumberOfInstances")
            num_features_raw = ds.qualities.get("NumberOfFeatures")

        if num_samples_raw is None:
            raise ValueError(
                f"Could not determine NumberOfInstances from OpenML metadata for dataset {dataset_id}."
            )

        if num_features_raw is None:
            raise ValueError(
                f"Could not determine NumberOfFeatures from OpenML metadata for dataset {dataset_id}."
            )

        meta: Dict[str, Any] = {
            "dataset_id": int(dataset_id),
            "dataset_name": str(ds.name),
            "target_name": ds.default_target_attribute,
            "num_samples": int(float(num_samples_raw)),
            "num_features": int(float(num_features_raw)),
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return meta

    @staticmethod
    def _resolve_cache_dir(cache_dir: Optional[Path]) -> Path:
        """Return cache_dir if provided, otherwise fall back to the project-level openml/datasets path."""
        if cache_dir is not None:
            return Path(cache_dir)
        return project_path("openml", "datasets")

    @staticmethod
    def _infer_dataset_type(df: pd.DataFrame, target_name: str) -> int:
        """Infer whether the dataset is classification or regression based on the target column's dtype and cardinality."""
        target = df[target_name]

        if not pd.api.types.is_numeric_dtype(target):
            return DatasetType.CLASSIFICATION

        if target.nunique(dropna=True) <= 20:
            return DatasetType.CLASSIFICATION

        return DatasetType.REGRESSION

    def print(self) -> None:
        """Print a summary of the dataset's id, name, and type to stdout."""
        print(
            "Dataset:\n"
            f"  openml_dataset_id: {self.dataset_id}\n"
            f"  openml_dataset_name: {self.dataset_name}\n"
            f"  dataset_type: {self.dataset_type}\n"
        )