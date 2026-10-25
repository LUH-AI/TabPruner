"""Bounded CPU checks on cached, fully pretrained TabPFN-3/3.5 models.

Use small dataset samples and one estimator; never substitutes model weights,
predictions, pruning operations or counters. Results are separate from experiments.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["TabPFN3", "TabPFN3_5", "TabPFN3_5_Fast"],
                        default=["TabPFN3", "TabPFN3_5", "TabPFN3_5_Fast"])
    parser.add_argument("--max-task-rows", type=int, default=2500)
    parser.add_argument("--max-train-rows", type=int, default=48)
    parser.add_argument("--eval-rows", type=int, default=8)
    parser.add_argument("--task-ids", nargs="+", type=int)
    parser.add_argument("--case-timeout", type=int, default=120)
    parser.add_argument("--model-timeout", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def project_root():
    return Path(__file__).resolve().parents[1]


def tasks_for_run(root, args):
    tasks = json.loads((root / "openml/tasks/tasks.json").read_text(encoding="utf-8"))
    selected = []
    for task in tasks.values():
        if args.task_ids and int(task["openml_task_id"]) not in args.task_ids:
            continue
        meta_path = root / f"openml/datasets/openml_{task['openml_dataset_id']}/meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        selected.append(task | {"rows": int(meta["num_samples"]), "features": int(meta["num_features"]) - 1})
    # Interleave small classification/regression tasks so both are exercised early.
    groups = [sorted((t for t in selected if t["dataset_type"] == kind), key=lambda t: t["rows"]) for kind in (1, 2)]
    return [group[i] for i in range(max(map(len, groups), default=0)) for group in groups if i < len(group)]


def write_result(output, result):
    with (output / "results.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=True), flush=True)


def check_task(root, task, version, args):
    from unittest.mock import patch

    import numpy as np
    import torch
    from context.base_context import StructView, WeightView
    from context.baseline_context import BASELINE_CONTEXTS
    from context.context_builder import ContextBuilder
    from context.fold import Fold, InnerFold, InnerFoldRuntime, OuterFold
    from dataset import Dataset
    from pruner.explorer import Interval
    from pruner.passthrough_bock import PassthroughBlockTabPFN3
    from pruner.structured_interval_pruner import StructuredIntervalPruner
    from pruner.unstructured_interval_pruner import UnstructuredIntervalPruner
    from sklearn.model_selection import train_test_split

    dataset = Dataset.load_from_openml(
        task["openml_dataset_id"], target_override=task["target_col"], dataset_type=task["dataset_type"])
    n_classes = dataset.y.nunique() if task["dataset_type"] == 1 else 1
    train_idx, eval_idx = train_test_split(
        np.arange(len(dataset.y)), train_size=max(args.max_train_rows, n_classes * 2),
        test_size=max(args.eval_rows, n_classes), random_state=7,
        stratify=dataset.y if task["dataset_type"] == 1 else None,
    )
    train = Fold(dataset.X.iloc[train_idx], dataset.y.iloc[train_idx].to_numpy())
    evaluation = Fold(dataset.X.iloc[eval_idx], dataset.y.iloc[eval_idx].to_numpy())
    factory = BASELINE_CONTEXTS[version].create_model
    checkpoint = None

    def cpu_model(*factory_args):
        nonlocal checkpoint
        estimator = factory(*factory_args)
        checkpoint = str(estimator.model_path)
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Pretrained checkpoint is not cached: {checkpoint}")
        estimator.n_estimators = 1
        estimator.n_preprocessing_jobs = 1
        return estimator

    metric = "predictive_accuracy" if task["dataset_type"] == 1 else "root_mean_squared_error"
    # Only CPU ensemble size is overridden; the production builder selects and
    # fits the real checkpoint and context, with no prediction/counter substitutes.
    with patch.object(BASELINE_CONTEXTS[version], "create_model", side_effect=cpu_model):
        ctx = ContextBuilder._build_model_context(
            version, dataset, metric, [OuterFold(train, [], evaluation)], dataset.target_name, "cpu", seed=7,
        )
    # Release the original fitted model retained by the dataclass; its complete
    # copied runtime is already owned by base_state. Use that one model for this
    # function check's validation/test passes, not a full nested-CV experiment.
    ctx.outer_fold_runtimes = ctx.base_state.outer_fold_runtimes
    runtime = ctx.active_outer_fold_runtime
    runtime.inner_runtimes = [InnerFoldRuntime(InnerFold([train], evaluation), ctx.model)]
    gc.collect()
    backbone = ctx.find_backbone()
    expected_backbone = "TabPFNV3" if version == "TabPFN3" else "TabPFNV3p5"
    assert type(backbone).__name__ == expected_backbone, type(backbone).__name__
    assert ctx.context_name == version
    assert ctx.get_transformer_blocks().path == "icl_blocks"
    assert len(ctx.current_pruning_state.blocks) == len(backbone.icl_blocks)
    expected_mlps = [block.mlp[i] for block in backbone.icl_blocks for i in (0, 2)]
    assert {id(m) for m in ctx.iter_prunable_linear_modules()} == {id(m) for m in expected_mlps}

    def actual_counts():
        weights = sum(int(torch.count_nonzero(p).item()) for p in backbone.parameters())
        modules = set(backbone.modules())
        prunable = sum(int(torch.count_nonzero(m.weight).item()) for m in expected_mlps if m in modules)
        return weights, prunable

    def active_rows(module):
        rows = torch.any(module.weight != 0, dim=1)
        if module.bias is not None:
            rows |= module.bias != 0
        return int(rows.sum().item())

    def verify_counts(snapshot):
        weights, prunable = actual_counts()
        assert snapshot.weights_active_abs == weights, (snapshot.weights_active_abs, weights)
        assert snapshot.weights_prunable == prunable, (snapshot.weights_prunable, prunable)
        modules = set(backbone.modules())
        assert snapshot.structs_active_abs == sum(active_rows(m) for m in modules if isinstance(m, torch.nn.Linear))
        assert snapshot.structs_prunable == sum(active_rows(m) for m in expected_mlps if m in modules)
        return weights, prunable

    baseline = ctx._measure_snapshot_for_current_working_state()
    before = verify_counts(baseline)
    assert np.isfinite([baseline.Q_test, baseline.t_infer_test]).all()
    probes = []
    first_mlp = ctx.current_pruning_state.blocks[0].mlps[0]
    first_linear = ctx._get_module_by_path(first_mlp.path)
    original_weight = first_linear.weight.detach().clone()
    # Limit the view to 256 real nonzero weights in one genuine ICL MLP.
    # A full-model shuffled view would unnecessarily allocate gigabytes on CPU.
    indices = first_mlp.mask.reshape(-1).nonzero().reshape(-1)[:256].cpu()
    weight_view = WeightView([first_mlp.path], [first_mlp.mask.numel()], indices)
    operations = [
        ("UP-INT", lambda state: UnstructuredIntervalPruner(ctx=ctx, qt_abs=0).apply_interval(
            state, weight_view, Interval(0, 100))),
        ("SP-INT", lambda state: StructuredIntervalPruner(ctx=ctx, qt_abs=0).apply_interval(
            state, StructView([(first_mlp.path, 0)]), Interval(0, 100))),
        ("TBP", lambda state: setattr(state.blocks[0], "removed", True)),
    ]
    for name, apply in operations:
        ctx.reset_working_to_base()
        snapshot = ctx.prune(apply)
        backup = ctx.backup_materialization(ctx.current_pruning_state)
        try:
            ctx.run_fast_pruning()
            after = verify_counts(snapshot)
            assert after[0] < before[0] and after[1] < before[1], (name, before, after)
            if name == "UP-INT":
                expected = original_weight.clone().reshape(-1)
                expected[indices] = 0
                torch.testing.assert_close(first_linear.weight.reshape(-1), expected, rtol=0, atol=0)
                assert before[1] - after[1] == len(indices)
            elif name == "SP-INT":
                assert torch.count_nonzero(first_linear.weight[0]).item() == 0
                if first_linear.bias is not None:
                    assert first_linear.bias[0].item() == 0
            else:
                assert isinstance(backbone.icl_blocks[0], PassthroughBlockTabPFN3)
                assert len(backbone.icl_blocks) == len(ctx.current_pruning_state.blocks)
            measured_start = time.perf_counter()
            measured = ctx.compute_quality_on_fold_runtime(evaluation, ctx.model)
            elapsed = time.perf_counter() - measured_start
            assert 0 <= measured.duration_time <= elapsed
            assert np.isfinite(measured.metric_value)
            np.testing.assert_allclose(snapshot.Q_test, measured.metric_value, rtol=1e-5, atol=1e-6)
            probes.append({"pruner": name, "active_after": after[0], "prunable_after": after[1],
                           "pruned_weights": before[1] - after[1], "quality": measured.metric_value,
                           "inference_seconds": measured.duration_time})
        finally:
            ctx.restore_materialization(backup)
        assert actual_counts() == before
        torch.testing.assert_close(first_linear.weight, original_weight, rtol=0, atol=0)
    ctx.reset_working_to_base()
    return {"checkpoint": checkpoint, "backbone": expected_backbone, "blocks": len(backbone.icl_blocks),
            "parameters": sum(p.numel() for p in backbone.parameters()), "active_before": before[0],
            "prunable_before": before[1], "train_rows": len(train.X), "eval_rows": len(evaluation.X),
            "n_estimators": 1, "probes": probes}


def worker(args):
    os.environ.setdefault("SKB_DATA_DIRECTORY", str(args.output / "skrub-cache"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
    root = project_root()
    sys.path.insert(0, str(root / "src/tabpfn_pruner"))
    import torch
    torch.set_num_threads(2)
    version = args.models[0]
    for task in tasks_for_run(root, args):
        base = {"model": version, "task_id": task["openml_task_id"], "dataset": task["openml_dataset_name"],
                "task_type": "classification" if task["dataset_type"] == 1 else "regression",
                "dataset_rows": task["rows"], "features": task["features"]}
        if task["rows"] > args.max_task_rows:
            write_result(args.output, base | {"status": "deferred_cpu_size"})
            continue
        pending = args.output / "current.tmp"
        pending.write_text(json.dumps(base | {"started": time.time()}), encoding="utf-8")
        pending.replace(args.output / "current.json")
        started = time.perf_counter()
        try:
            details = check_task(root, task, version, args)
            result = base | details | {"status": "passed", "seconds": time.perf_counter() - started}
        except Exception as error:
            traceback.print_exc()
            result = base | {"status": "failed", "error": f"{type(error).__name__}: {error}",
                             "seconds": time.perf_counter() - started}
        write_result(args.output, result)
        (args.output / "current.json").unlink(missing_ok=True)
        gc.collect()


def main(args):
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    for version in args.models:
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", "--models", version,
                   "--output", str(args.output), "--max-task-rows", str(args.max_task_rows),
                   "--max-train-rows", str(args.max_train_rows), "--eval-rows", str(args.eval_rows)]
        if args.task_ids:
            command += ["--task-ids", *map(str, args.task_ids)]
        with (args.output / f"{version}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            started = time.monotonic()
            timed_out = False
            while process.poll() is None:
                current_path = args.output / "current.json"
                try:
                    current = json.loads(current_path.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    current = None
                task_timed_out = current and time.time() - current["started"] > args.case_timeout
                if task_timed_out or time.monotonic() - started > args.model_timeout:
                    process.kill()
                    process.wait()
                    write_result(args.output, (current or {"model": version}) | {"status": "cpu_timeout"})
                    timed_out = True
                    current_path.unlink(missing_ok=True)
                    break
                time.sleep(1)
        if process.returncode != 0 and not timed_out:
            write_result(args.output, {"model": version, "status": "worker_failed",
                                       "exit_code": process.returncode})
        print(f"Finished {version}, exit code {process.returncode}", flush=True)
    import pandas as pd
    results = pd.read_json(args.output / "results.jsonl", lines=True)
    results.to_csv(args.output / "results.csv", index=False)
    print(results.groupby(["model", "task_type", "status"]).size().to_string(), flush=True)
    return int(results["status"].isin(["failed", "cpu_timeout", "worker_failed"]).any())


if __name__ == "__main__":
    options = arguments()
    if options.worker:
        worker(options)
    else:
        sys.exit(main(options))
