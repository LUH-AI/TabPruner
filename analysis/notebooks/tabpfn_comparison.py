"""Matched, task-balanced comparisons of recorded pruning trajectories."""
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_CONTEXTS = ["TabICLv2", "TabPFN2_5", "TabPFN2_6", "TabPFN3_5"]
MODEL_LABELS = dict(zip(MODEL_CONTEXTS, ["TabICLv2", "TabPFN 2.5", "TabPFN 2.6", "TabPFN 3.5"]))


def common_qt_models(frame, qts):
    """Avoid changing the model mixture between pooled QT curves."""
    present = [q for q in qts if frame.qt_pct.eq(q).any()]
    shared = set(frame.context.dropna())
    for q in present:
        shared &= set(frame.loc[frame.qt_pct.eq(q), "context"])
    return frame.loc[frame.context.isin(shared)].copy()


def resolve_metadata(runs):
    """Recover only unambiguous task metadata, never outcomes or status."""
    result = runs.copy()
    for col in ["final_task_type", "final_openml_dataset_id", "final_openml_dataset_name",
                "final_metric_cl", "final_metric_reg"]:
        if col not in result:
            continue
        known = result.groupby("openml_task_id")[col].agg(
            lambda s: s.dropna().iloc[0] if s.dropna().nunique() == 1 else np.nan)
        result[col] = result[col].fillna(result.openml_task_id.map(known))
    return result


def comparison_curves(runs, steps, min_tasks=5):
    """Pair each bin and metric across all four models and both TBP settings.

    Recorded steps are reduced to one median per run/bin; folds, then seeds,
    are averaged within tasks. Curves show the median and IQR across tasks.
    A metric missing in one member removes that pair for all eight groups.
    """
    runs = resolve_metadata(runs)
    mask = (pd.to_numeric(runs.qt_pct, errors="coerce").eq(1)
            & runs.iterator.astype(str).str.lower().eq("fixed")
            & runs.pruners.astype(str).str.upper().eq("_EXE_FIXED_")
            & runs.machine.astype(str).str.lower().str.startswith("gpu")
            & pd.to_numeric(runs.seed, errors="coerce").between(1, 9)
            & runs.context.isin(MODEL_CONTEXTS))
    r = runs.loc[mask].copy()
    r["tbp"] = r.prepruner.astype(str).str.upper().eq("TBP")
    keys = [c for c in ["openml_task_id", "seed", "outer_fold", "inner_fold",
            "runner_outer_fold", "pipeline_order", "iterations", "qt_avg",
            "explorer_min_intervals", "explorer_max_depth", "up_attempts_per_width",
            "sp_attempts_per_width", "metric_cl", "metric_reg"] if c in r]
    # JSON-like tuples with a stable null sentinel make null configuration fields match.
    r["pair"] = list(r[keys].astype("string").fillna("<null>").itertuples(index=False, name=None))
    duplicated = r.duplicated(["context", "tbp", "pair"], keep=False)
    if duplicated.any():
        raise ValueError("Duplicate configurations in comparison; resolve repeats explicitly first.")
    cols = ["experiment_id", "step", "kind", "Q_test", "t_infer_test", "memory_bytes_raw_fixed"]
    weight_col = "weights_prunable_active" if "weights_prunable_active" in steps else "weights_prunable"
    s = steps[cols + [weight_col]].copy()
    for col in ["step", "Q_test", "t_infer_test", "memory_bytes_raw_fixed", weight_col]:
        s[col] = pd.to_numeric(s[col], errors="coerce")
    s = s.merge(r[["ID", "context", "tbp", "pair", "openml_task_id", "seed",
                    "final_metric_cl", "final_metric_reg"]], left_on="experiment_id", right_on="ID")
    base = s.loc[s.kind.astype(str).str.upper().eq("BASE")].sort_values("step").drop_duplicates("ID")
    base = base[["ID", "Q_test", "t_infer_test", "memory_bytes_raw_fixed", weight_col]]
    s = s.merge(base, on="ID", suffixes=("", "_base"), validate="many_to_one")
    s["sparsity"] = 1 - s[weight_col] / s[weight_col + "_base"].where(s[weight_col + "_base"].gt(0))
    s = s.loc[s.sparsity.between(-1e-8, 1 + 1e-8)].copy()
    s["bin"] = np.minimum((s.sparsity.clip(0, 1) * 10).astype(int), 9)
    metric = s.final_metric_cl.fillna(s.final_metric_reg).astype(str).str.upper()
    loss = metric.str.contains("LOSS|RMSE|MAE|MSE|ERROR", regex=True)
    known = loss | metric.str.contains("AUC|AREA_UNDER_ROC_CURVE|ACCURACY|F1|R2|R²|PRECISION|RECALL", regex=True)
    s["Quality loss (%)"] = ((s.Q_test - s.Q_test_base) / s.Q_test_base.abs().where(s.Q_test_base.ne(0))
                              * np.where(loss, 100, -100)).where(known)
    s["Inference time / BASE"] = s.t_infer_test.where(s.t_infer_test.gt(0)) / s.t_infer_test_base.where(s.t_infer_test_base.gt(0))
    s["Raw memory / BASE"] = s.memory_bytes_raw_fixed.where(s.memory_bytes_raw_fixed.gt(0)) / s.memory_bytes_raw_fixed_base.where(s.memory_bytes_raw_fixed_base.gt(0))
    measures = ["Quality loss (%)", "Inference time / BASE", "Raw memory / BASE"]
    s[measures] = s[measures].replace([np.inf, -np.inf], np.nan)
    run_bins = s.groupby(["ID", "context", "tbp", "pair", "openml_task_id", "seed", "bin"], dropna=False)[measures].median().reset_index()
    curves, coverage = [], []
    for measure in measures:
        valid = run_bins.dropna(subset=[measure]).copy()
        # Require the same model/TBP membership, even if an entire model is absent.
        counts = valid.groupby(["pair", "bin"], dropna=False).size()
        matched = counts[counts.eq(len(MODEL_CONTEXTS) * 2)].reset_index()[["pair", "bin"]]
        valid = valid.merge(matched, on=["pair", "bin"])
        for b in range(10):
            v = valid.loc[valid.bin.eq(b)]
            coverage.append(dict(metric=measure, bin=b, n_pairs=v.pair.nunique(), n_tasks=v.openml_task_id.nunique()))
        seed_values = valid.groupby(["context", "tbp", "bin", "openml_task_id", "seed"])[measure].mean()
        task_values = seed_values.groupby(["context", "tbp", "bin", "openml_task_id"]).mean()
        for (model, tbp, b), vals in task_values.groupby(level=["context", "tbp", "bin"]):
            if len(vals) >= min_tasks:
                curves.append(dict(context=model, tbp=tbp, bin=b, metric=measure,
                                   median=vals.median(), q25=vals.quantile(.25), q75=vals.quantile(.75), n_tasks=len(vals)))
    return pd.DataFrame(curves), pd.DataFrame(coverage), run_bins


def plot_comparison(curves, coverage, directory):
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if curves.empty:
        raise ValueError("No matched bins with sufficient tasks for a four-model comparison.")
    metrics = ["Quality loss (%)", "Inference time / BASE", "Raw memory / BASE"]
    with plt.rc_context({"font.size": 11, "axes.titlesize": 12}):
        fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True, sharey="row")
        colors = dict(zip(MODEL_CONTEXTS, ["#7570b3", "#1b9e77", "#d95f02", "#e7298a"]))
        for row, metric in enumerate(metrics):
            for col, tbp in enumerate([False, True]):
                ax = axes[row, col]
                for model in MODEL_CONTEXTS:
                    d = curves.loc[(curves.context == model) & (curves.tbp == tbp) & (curves.metric == metric)].set_index("bin").reindex(range(10))
                    x = (np.arange(10) + .5) * 10
                    ax.plot(x, d["median"], marker="o", ms=3, label=MODEL_LABELS[model], color=colors[model])
                    ax.fill_between(x, d.q25, d.q75, color=colors[model], alpha=.10)
                ax.axhline(0 if row == 0 else 1, color="grey", ls="--", lw=.8)
                ax.grid(alpha=.2)
                if col == 0:
                    ax.set_ylabel(metric)
                if row == 0:
                    ax.set_title("With TBP" if tbp else "Without TBP")
                if row == 2:
                    ax.set_xlabel("Prunable-weight sparsity (10 percentage-point bins)")
                ax.set_xlim(0, 100)
        fig.suptitle("Matched model comparison: QT=1%, fixed pruning, PC2", fontsize=16)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .95), ncol=4)
        fig.text(.5, .025, "Median and IQR across equally weighted tasks; common task/seed/fold configurations in each bin.\n"
                 "Support varies by bin and metric (see CSV). Recorded cutoff steps included; no extrapolation.\n"
                 "TabICLv2 raw memory uses existing corrections; unresolved values excluded. PC2 hosts can differ.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .09, 1, .91))
        for ext in ["png", "pdf"]:
            fig.savefig(directory / f"matched_model_comparison_qt1_fixed.{ext}", dpi=180)
    curves.to_csv(directory / "matched_curves.csv", index=False)
    coverage.to_csv(directory / "matched_coverage.csv", index=False)
    return fig
