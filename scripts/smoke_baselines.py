"""Run small real predictions for the fixed baseline models, without pruning."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "tabpfn_pruner"))
os.environ.setdefault("SKB_DATA_DIRECTORY", str(ROOT / "artifacts" / "skrub_data"))
os.environ.setdefault("TABPFN_NO_BROWSER", "true")
os.environ.setdefault("ANALYTICS_DISABLED", "true")

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_classification, make_regression

from context.baseline_context import BASELINE_CONTEXTS
from context.context_builder import ContextBuilder
from pruner_pipeline import PrunerPipeline
from run_config import RunConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=sorted(BASELINE_CONTEXTS), default=sorted(BASELINE_CONTEXTS))
    parser.add_argument("--offline", action="store_true", help="Use cached weights only.")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "baseline_smoke_results.json")
    args = parser.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(2)
    outcomes = []
    for name in args.models:
        for task_type in (1, 2):
            cls = BASELINE_CONTEXTS[name]
            if task_type == 2 and cls.classification_only:
                outcomes.append({"model": name, "task_type": task_type, "status": "unsupported"})
                continue
            if task_type == 1:
                X, y = make_classification(n_samples=60, n_features=4, n_redundant=0, random_state=7)
            else:
                X, y = make_regression(n_samples=60, n_features=4, random_state=7)
            dataset = SimpleNamespace(
                X=pd.DataFrame(X), y=pd.Series(y), dataset_type=task_type,
                target_name="target", print=lambda: None,
            )
            cfg = RunConfig(qt_pct=5, seed=7, outer_fold=3, inner_fold=1, mode="dataset", iterator="search",
                            context=name, baseline_only=True, openml_dataset_id=0, runner_outer_fold=0)
            try:
                if args.offline:
                    estimator = cls.create_model(task_type, "cpu", 7)
                    checkpoint = getattr(estimator, "checkpoint_version", None)
                    if checkpoint is not None:
                        from huggingface_hub import try_to_load_from_cache
                        cached = try_to_load_from_cache("jingang/TabICL", checkpoint)
                        available = isinstance(cached, str) and Path(cached).is_file()
                    else:
                        available = Path(estimator.model_path).is_file()
                    if not available:
                        raise FileNotFoundError("Checkpoint is not cached; rerun without --offline after access setup.")
                folds = ContextBuilder._build_outer_folds(dataset, 7, 3, 0)
                device = ContextBuilder._resolve_device()
                metric = "predictive_accuracy" if task_type == 1 else "root_mean_squared_error"
                ctx = ContextBuilder._build_baseline_context(cfg, dataset, metric, [folds[0]], device)
                pipeline = PrunerPipeline(None)
                pipeline.run(ctx, 0, baseline_only=True)
                snap = pipeline.final_snap
                if not np.isfinite(snap.Q_test):
                    raise ValueError("Non-finite quality result")
                outcome = {"model": name, "task_type": task_type, "status": "ok", "quality": snap.Q_test,
                           "inference_seconds": snap.t_infer_test, "metadata": ctx.model_metadata()}
                pipeline.clear_models()
                del ctx
            except Exception as exc:
                outcome = {"model": name, "task_type": task_type, "status": "error",
                           "error": f"{type(exc).__name__}: {exc}"}
            outcomes.append(outcome)
            print(json.dumps(outcome), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(outcomes, indent=2), encoding="utf-8")
    raise SystemExit(any(row["status"] == "error" for row in outcomes))


if __name__ == "__main__":
    main()
