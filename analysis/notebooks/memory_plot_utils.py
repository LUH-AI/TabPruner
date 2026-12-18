"""Summarize storage trajectories and expose contributing run counts."""
import numpy as np
import pandas as pd


def save_memory_figure(figure, path, **kwargs):
    """Render in memory before overwriting the exported image."""
    from io import BytesIO
    from pathlib import Path

    target = Path(path)
    buffer = BytesIO()
    figure.savefig(buffer, format=target.suffix.lstrip("."), **kwargs)
    target.write_bytes(buffer.getvalue())


def aggregate_memory_steps(frame, bins, group_columns, min_samples=1):
    """Keep the original step-weighted median/IQR with unique-run support."""
    data = frame.copy()
    bin_index = pd.cut(data.sparsity, bins=bins, include_lowest=True, labels=False)
    centers = (np.asarray(bins[:-1]) + np.asarray(bins[1:])) / 2
    data["bin_mid"] = bin_index.map(dict(enumerate(centers)))
    data = data.dropna(subset=["bin_mid", "memory_ratio", "experiment_id"])
    summary = data.groupby(group_columns + ["bin_mid"], observed=True).agg(
        median_memory_ratio=("memory_ratio", "median"),
        q25_memory_ratio=("memory_ratio", lambda s: s.quantile(.25)),
        q75_memory_ratio=("memory_ratio", lambda s: s.quantile(.75)),
        n_runs=("experiment_id", "nunique"),
        n_samples=("memory_ratio", "size"),
        n_datasets=("openml_id", "nunique"),
    ).reset_index()
    return summary.loc[summary.n_samples.ge(min_samples)].sort_values(group_columns + ["bin_mid"])


def aggregate_memory_runs(frame, bins, group_columns, min_runs=1):
    data = frame.copy()
    bin_index = pd.cut(data.sparsity, bins=bins, include_lowest=True, labels=False)
    centers = (np.asarray(bins[:-1]) + np.asarray(bins[1:])) / 2
    data["bin_mid"] = bin_index.map(dict(enumerate(centers)))
    data = data.dropna(subset=["bin_mid", "memory_ratio", "experiment_id"])
    run_keys = group_columns + ["bin_mid", "experiment_id"]
    per_run = data.groupby(run_keys, observed=True).agg(
        memory_ratio=("memory_ratio", "median"),
        n_steps=("memory_ratio", "size"),
        openml_id=("openml_id", "first"),
    ).reset_index()
    summary = per_run.groupby(group_columns + ["bin_mid"], observed=True).agg(
        median_memory_ratio=("memory_ratio", "median"),
        q25_memory_ratio=("memory_ratio", lambda s: s.quantile(.25)),
        q75_memory_ratio=("memory_ratio", lambda s: s.quantile(.75)),
        n_runs=("experiment_id", "nunique"),
        n_samples=("n_steps", "sum"),
        n_datasets=("openml_id", "nunique"),
    ).reset_index()
    return summary.loc[summary.n_runs.ge(min_runs)].sort_values(group_columns + ["bin_mid"])


def memory_curve_with_gaps(curve, bins):
    """Keep empty bins empty in the upper panel; show zero support below."""
    centers = (np.asarray(bins[:-1]) + np.asarray(bins[1:])) / 2
    return curve.set_index("bin_mid").reindex(centers).rename_axis("bin_mid").reset_index()
