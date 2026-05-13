from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion


# ============================================================
# PARAMETERS
# ============================================================

MODEL_PATH = r"artifacts/runs/<run-id>/checkpoints/fold_0/<checkpoint>/pruning_state_sparse_restored_model.pt"
DATASET_PATH = r"openml/datasets/openml_46913/data.parquet"

TARGET_COL = "DonatedBloodInMarch2007"

TASK_TYPE = "classification"      # "classification" | "regression"
MODEL_CONTEXT = "TabPFN2_6"       # "TabPFN2" | "TabPFN2_5" | "TabPFN2_6"
MODEL_STORAGE_KIND = "full"       # "full" | "sparse"
DEVICE = "cpu"                    # "cpu" | "cuda"

SPLIT_TO_EVAL = "test"            # "val" | "test"
METRIC = "auc"                    # classification: "accuracy" | "f1" | "auc" | "log_loss"
                                  # regression: "mse" | "rmse" | "mae"

SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2

F1_AVERAGE = "macro"              # "macro" | "micro" | "weighted"
AUC_AVERAGE = "macro"             # for multiclass
POS_LABEL = 1                     # for binary F1/AUC

CSV_SEP = ","
CSV_ENCODINGS = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
# ============================================================


def load_torch_object(path: Path, map_location: str = "cpu") -> Any:
    """Load a torch-serialized object from a plain .pt file or from a data.pt entry inside a .zip archive."""
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            raw_bytes = zf.read("data.pt")
        return torch.load(io.BytesIO(raw_bytes), map_location=map_location, weights_only=False)

    return torch.load(path, map_location=map_location, weights_only=False)


def load_dataset(path_str: str) -> pd.DataFrame:
    """Load a dataset from a .parquet or .csv file, trying multiple encodings for CSV."""
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".parquet":
        print("Loading parquet file ...")
        return pd.read_parquet(path)

    if suffix == ".csv":
        last_error = None
        for encoding in CSV_ENCODINGS:
            try:
                print(f"Loading CSV file with encoding {encoding} ...")
                return pd.read_csv(path, sep=CSV_SEP, encoding=encoding)
            except UnicodeDecodeError as exc:
                last_error = exc

        raise ValueError(
            f"CSV could not be read with any of the tested encodings: {CSV_ENCODINGS}"
        ) from last_error

    raise ValueError(f"Unsupported file format: {suffix}")


def ensure_numeric_features(x: pd.DataFrame) -> pd.DataFrame:
    """Convert any non-numeric columns to integer category codes and replace infinities and NaNs with zero."""
    x_out = x.copy()

    for col in x_out.columns:
        if not pd.api.types.is_numeric_dtype(x_out[col]):
            x_out[col] = pd.Categorical(x_out[col]).codes

    x_out = x_out.replace([np.inf, -np.inf], np.nan)
    x_out = x_out.fillna(0)

    return x_out


def prepare_target(y: pd.Series, task_type: str) -> pd.Series:
    """Encode the target column as integer codes for classification or as numeric values for regression."""
    if task_type == "classification":
        if not pd.api.types.is_numeric_dtype(y):
            y = pd.Series(pd.Categorical(y).codes, index=y.index)
        return y

    if task_type == "regression":
        return pd.to_numeric(y, errors="raise")

    raise ValueError(f"Unknown TASK_TYPE: {task_type}")


def split_dataset(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split a dataframe into train, validation, and test feature/target arrays using stratified splitting for classification."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    x = df.drop(columns=[target_col])
    y = df[target_col]

    y = prepare_target(y, task_type)

    stratify_1 = y if task_type == "classification" else None

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=stratify_1,
    )

    val_relative = VAL_SIZE / (1.0 - TEST_SIZE)
    stratify_2 = y_train_val if task_type == "classification" else None

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=val_relative,
        random_state=SEED,
        stratify=stratify_2,
    )

    return x_train, x_val, x_test, y_train, y_val, y_test


def build_model(task_type: str, context_name: str, device: str) -> Any:
    """Instantiate the appropriate TabPFN or TabPFN regressor model for the given context name, task type, and device."""
    name = str(context_name).strip()

    if name == "TabPFN2":
        if task_type == "classification":
            model = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
        elif task_type == "regression":
            raise ValueError(
                "TabPFN V2 does not support regression. Use TabPFN2_5 or TabPFN2_6."
            )
        else:
            raise ValueError(f"Unknown TASK_TYPE: {task_type}")

        model.to(device)
        return model

    if name == "TabPFN2_5":
        if task_type == "classification":
            model = TabPFNClassifier.create_default_for_version(ModelVersion.V2_5)
        elif task_type == "regression":
            model = TabPFNRegressor.create_default_for_version(ModelVersion.V2_5)
        else:
            raise ValueError(f"Unknown TASK_TYPE: {task_type}")

        model.to(device)
        return model

    if name == "TabPFN2_6":
        if task_type == "classification":
            model = TabPFNClassifier.create_default_for_version(ModelVersion.V2_6)
        elif task_type == "regression":
            model = TabPFNRegressor.create_default_for_version(ModelVersion.V2_6)
        else:
            raise ValueError(f"Unknown TASK_TYPE: {task_type}")

        model.to(device)
        return model

    raise ValueError(f"Unknown MODEL_CONTEXT: {context_name}")


def load_model_for_testing(
    *,
    model_path: str,
    model_storage_kind: str,
    task_type: str,
    context_name: str,
    device: str,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
) -> Any:
    """Load a full or sparse stored model from disk, fitting a fresh base model first for sparse storage."""
    storage_kind = str(model_storage_kind).strip().lower()
    path = Path(model_path)

    if storage_kind == "full":
        print("Loading full model ...")
        model = load_torch_object(path, map_location=device)

        if hasattr(model, "to"):
            model.to(device)

        return model

    if storage_kind == "sparse":
        print("Sparse model selected ...")

        model = build_model(
            task_type=task_type,
            context_name=context_name,
            device=device,
        )

        print("Initializing base model with fit() ...")
        model.fit(x_fit, y_fit)

        raise NotImplementedError(
            "Sparse models are not yet supported here. "
            "The fast_pruning function from the tabpfn_pruner with the stored "
            "pruning_state needs to be integrated."
        )

    raise ValueError(
        f"Unknown MODEL_STORAGE_KIND: {model_storage_kind}. "
        f"Allowed values are 'full' or 'sparse'."
    )


def compute_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    metric: str,
    task_type: str,
) -> float:
    """Compute a scalar evaluation metric (accuracy, F1, AUC, log_loss, MSE, RMSE, or MAE) for the given predictions."""
    metric_l = metric.lower()

    if task_type == "classification":
        if metric_l == "accuracy":
            return float(accuracy_score(y_true, y_pred))

        if metric_l == "f1":
            unique_classes = np.unique(y_true)
            if len(unique_classes) == 2:
                return float(f1_score(y_true, y_pred, pos_label=POS_LABEL))
            return float(f1_score(y_true, y_pred, average=F1_AVERAGE))

        if metric_l == "auc":
            if y_proba is None:
                raise ValueError("AUC requires predict_proba().")

            unique_classes = np.unique(y_true)
            if len(unique_classes) == 2:
                if y_proba.ndim != 2 or y_proba.shape[1] < 2:
                    raise ValueError("Binary AUC requires class probabilities.")
                return float(roc_auc_score(y_true, y_proba[:, 1]))

            return float(
                roc_auc_score(
                    y_true,
                    y_proba,
                    multi_class="ovr",
                    average=AUC_AVERAGE,
                )
            )

        if metric_l == "log_loss":
            if y_proba is None:
                raise ValueError("Log loss requires predict_proba().")
            return float(log_loss(y_true, y_proba))

    if task_type == "regression":
        if metric_l == "mse":
            return float(mean_squared_error(y_true, y_pred))

        if metric_l == "rmse":
            return float(np.sqrt(mean_squared_error(y_true, y_pred)))

        if metric_l == "mae":
            return float(mean_absolute_error(y_true, y_pred))

    raise ValueError(f"Invalid combination of TASK_TYPE='{task_type}' and METRIC='{metric}'")


def main() -> None:
    """Load a dataset, prepare splits, load the stored model, run inference, and print the evaluation score."""
    print("Loading dataset ...")
    df = load_dataset(DATASET_PATH)

    print("Creating splits ...")
    x_train, x_val, x_test, y_train, y_val, y_test = split_dataset(
        df=df,
        target_col=TARGET_COL,
        task_type=TASK_TYPE,
    )

    x_train = ensure_numeric_features(x_train)
    x_val = ensure_numeric_features(x_val)
    x_test = ensure_numeric_features(x_test)

    if SPLIT_TO_EVAL == "val":
        x_fit = x_train
        y_fit = y_train
        x_eval = x_val
        y_eval = y_val
    elif SPLIT_TO_EVAL == "test":
        x_fit = pd.concat([x_train, x_val], axis=0)
        y_fit = pd.concat([y_train, y_val], axis=0)
        x_eval = x_test
        y_eval = y_test
    else:
        raise ValueError("SPLIT_TO_EVAL must be 'val' or 'test'.")

    print("Loading model for testing ...")
    model = load_model_for_testing(
        model_path=MODEL_PATH,
        model_storage_kind=MODEL_STORAGE_KIND,
        task_type=TASK_TYPE,
        context_name=MODEL_CONTEXT,
        device=DEVICE,
        x_fit=x_fit,
        y_fit=y_fit,
    )

    print(f"Evaluating on split '{SPLIT_TO_EVAL}' ...")
    y_pred = model.predict(x_eval)

    y_proba = None
    if TASK_TYPE == "classification" and hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(x_eval)

    score = compute_metric(
        y_true=np.asarray(y_eval),
        y_pred=np.asarray(y_pred),
        y_proba=None if y_proba is None else np.asarray(y_proba),
        metric=METRIC,
        task_type=TASK_TYPE,
    )

    print()
    print("=" * 80)
    print("RESULT")
    print("=" * 80)
    print(f"Model:      {MODEL_PATH}")
    print(f"Storage:    {MODEL_STORAGE_KIND}")
    print(f"Dataset:    {DATASET_PATH}")
    print(f"Target:     {TARGET_COL}")
    print(f"Task:       {TASK_TYPE}")
    print(f"Context:    {MODEL_CONTEXT}")
    print(f"Split:      {SPLIT_TO_EVAL}")
    print(f"Metric:     {METRIC}")
    print(f"Score:      {score:.8f}")
    print("=" * 80)


if __name__ == "__main__":
    main()