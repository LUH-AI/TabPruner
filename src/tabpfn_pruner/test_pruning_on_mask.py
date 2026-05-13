from __future__ import annotations

import copy
import re
import statistics
import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

from constants import ClassificationMetric, DatasetType, QTAverage
from context.base_context import QualityResult
from context.fold import Fold, InnerFold, OuterFold, OuterFoldRuntimeBuilder
from context.tabpfn_context_2_6 import TabPFNContext_2_6
from dataset import Dataset


PRUNABLE_PATTERN = re.compile(r"blocks\.\d+\.mlp\.(0|2)")


@dataclass
class TimingResult:
    deepcopy_seconds: float
    mask_backup_seconds: float
    mask_apply_seconds: float
    mask_restore_seconds: float


@dataclass
class EvalResult:
    val_quality: float
    test_quality: float
    val_time_reported: float
    test_time_reported: float
    wall_time_seconds: float
    weights_prunable: int


@dataclass
class SeedRunResult:
    seed: int
    baseline: EvalResult
    no_bake: EvalResult
    restored: EvalResult
    baked: EvalResult
    timing: TimingResult


def suppress_tabpfn_cpu_warning() -> None:
    """Suppress the TabPFN warning about running on CPU with more than 200 samples."""
    warnings.filterwarnings(
        "ignore",
        message="Running on CPU with more than 200 samples may be slow.",
    )


def timed_call(fn):
    """Call fn with no arguments, measure its wall-clock duration, and return (result, elapsed_seconds)."""
    t0 = time.perf_counter()
    result = fn()
    dt = time.perf_counter() - t0
    return result, dt


def build_context_single_inner_fold(
    *,
    dataset_id: int,
    target_name: Optional[str],
    metric: str,
    seed: int,
    device: Optional[str] = None,
) -> TabPFNContext_2_6:
    """Build a TabPFNContext_2_6 with a single outer fold and one inner fold for the given dataset and seed."""
    dataset = Dataset.load_from_openml(
        dataset_id=dataset_id,
        target_override=target_name,
    )

    print(dataset.dataset_type)

    if dataset.dataset_type != DatasetType.CLASSIFICATION:
        raise ValueError(
            f"This test script is intended for TabPFN 2.6 classification. "
            f"ID={dataset_id}, dataset_type={dataset.dataset_type}"
        )

    X = dataset.X.reset_index(drop=True)
    y = dataset.y.reset_index(drop=True).to_numpy()

    outer_splitter = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=seed,
    )
    outer_splits = list(outer_splitter.split(X, y))
    train_indices, test_indices = outer_splits[0]

    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)

    X_train = X.iloc[train_indices].reset_index(drop=True)
    y_train = y[train_indices]

    X_test = X.iloc[test_indices].reset_index(drop=True)
    y_test = y[test_indices]

    split_seed = seed + 1

    X_context, X_valid, y_context, y_valid = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=split_seed,
        stratify=y_train,
    )

    train_fold = Fold(
        X=X_train,
        y=y_train,
    )
    test_fold = Fold(
        X=X_test,
        y=y_test,
    )
    context_fold = Fold(
        X=X_context.reset_index(drop=True),
        y=np.asarray(y_context),
    )
    valid_fold = Fold(
        X=X_valid.reset_index(drop=True),
        y=np.asarray(y_valid),
    )

    outer_fold = OuterFold(
        train_fold=train_fold,
        inner_folds=[
            InnerFold(
                context_folds=[context_fold],
                valid_fold=valid_fold,
            )
        ],
        test_fold=test_fold,
    )

    resolved_device = device
    if resolved_device is None:
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    base_model = TabPFNClassifier.create_default_for_version(ModelVersion.V2_6)
    base_model.to(resolved_device)

    outer_runtime = OuterFoldRuntimeBuilder.build(
        base_model=base_model,
        outer_fold=outer_fold,
    )

    ctx = TabPFNContext_2_6(
        outer_fold_runtimes=[outer_runtime],
        dataset=dataset,
        metric=metric,
        target_used=dataset.target_name,
        device=resolved_device,
        average=QTAverage.MACRO,
    )

    return ctx


def get_all_models(ctx: TabPFNContext_2_6) -> List[Any]:
    """Return all inner models and the outer model from the active working fold runtime."""
    runtime = ctx.active_working_outer_fold_runtime
    models: List[Any] = [inner_runtime.model for inner_runtime in runtime.inner_runtimes]
    models.append(runtime.outer_model)
    return models


def get_prunable_modules(model: Any) -> List[Tuple[str, nn.Linear]]:
    """Return all named Linear modules in the model backbone that match the prunable MLP pattern."""
    modules: List[Tuple[str, nn.Linear]] = []
    backbone = model.model_

    for name, module in backbone.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not PRUNABLE_PATTERN.fullmatch(name):
            continue
        modules.append((name, module))

    return modules


def create_fixed_masks(
    *,
    model: Any,
    prune_fraction: float,
    seed: int,
) -> Dict[str, torch.Tensor]:
    """Create random binary masks that zero out prune_fraction of currently active weights in each prunable module."""
    if prune_fraction < 0.0 or prune_fraction > 1.0:
        raise ValueError("prune_fraction must be between 0.0 and 1.0.")

    generator = torch.Generator().manual_seed(seed)
    masks: Dict[str, torch.Tensor] = {}

    for name, module in get_prunable_modules(model):
        weight = module.weight.detach()
        mask = torch.ones_like(weight)

        active_indices = (weight != 0).view(-1).nonzero(as_tuple=False).view(-1)
        n_prune = int(active_indices.numel() * prune_fraction)

        if n_prune > 0:
            perm = torch.randperm(active_indices.numel(), generator=generator)
            chosen = active_indices[perm[:n_prune]]
            flat_mask = mask.view(-1)
            flat_mask[chosen] = 0

        masks[name] = mask.detach().cpu().clone()

    return masks


def backup_prunable_weights(model: Any) -> Dict[str, Dict[str, torch.Tensor]]:
    """Clone the current weight (and bias) tensors of every prunable module and return them keyed by module name."""
    backups: Dict[str, Dict[str, torch.Tensor]] = {}

    for name, module in get_prunable_modules(model):
        saved: Dict[str, torch.Tensor] = {
            "weight": module.weight.detach().clone()
        }
        if module.bias is not None:
            saved["bias"] = module.bias.detach().clone()
        backups[name] = saved

    return backups


def apply_masks_to_model(
    model: Any,
    masks: Dict[str, torch.Tensor],
) -> None:
    """Multiply each prunable module's weight (and conditionally its bias) in-place by the corresponding mask."""
    for name, module in get_prunable_modules(model):
        if name not in masks:
            continue

        mask = masks[name].to(
            device=module.weight.device,
            dtype=module.weight.dtype,
        )

        with torch.no_grad():
            module.weight.mul_(mask)

            if module.bias is not None:
                row_active = (mask != 0).any(dim=1).to(
                    device=module.bias.device,
                    dtype=module.bias.dtype,
                )
                module.bias.mul_(row_active)


def restore_prunable_weights(
    model: Any,
    backups: Dict[str, Dict[str, torch.Tensor]],
) -> None:
    """Copy previously backed-up weight and bias tensors back into each prunable module."""
    module_map = dict(get_prunable_modules(model))

    for name, saved in backups.items():
        module = module_map[name]
        with torch.no_grad():
            module.weight.copy_(saved["weight"])
            if module.bias is not None and "bias" in saved:
                module.bias.copy_(saved["bias"])


def measure_deepcopy_vs_mask_ops(
    ctx: TabPFNContext_2_6,
    masks: Dict[str, torch.Tensor],
    repeats: int = 3,
) -> TimingResult:
    """Benchmark deepcopy of the context state versus mask backup, apply, and restore operations over multiple repeats."""
    deepcopy_times: List[float] = []
    backup_times: List[float] = []
    apply_times: List[float] = []
    restore_times: List[float] = []

    for _ in range(repeats):
        _, dt = timed_call(lambda: ctx.capture_working_state())
        deepcopy_times.append(dt)

        models = get_all_models(ctx)

        all_backups: List[Tuple[Any, Dict[str, Dict[str, torch.Tensor]]]] = []

        t0 = time.perf_counter()
        for model in models:
            all_backups.append((model, backup_prunable_weights(model)))
        backup_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        for model in models:
            apply_masks_to_model(model, masks)
        apply_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        for model, backups in all_backups:
            restore_prunable_weights(model, backups)
        restore_times.append(time.perf_counter() - t0)

    return TimingResult(
        deepcopy_seconds=float(statistics.mean(deepcopy_times)),
        mask_backup_seconds=float(statistics.mean(backup_times)),
        mask_apply_seconds=float(statistics.mean(apply_times)),
        mask_restore_seconds=float(statistics.mean(restore_times)),
    )


def evaluate_current_state(ctx: TabPFNContext_2_6) -> EvalResult:
    """Compute validation and test quality metrics for the context in its current model state."""
    t0 = time.perf_counter()
    val_result = ctx.compute_quality(split="val")
    test_result = ctx.compute_quality(split="test")
    wall_time = time.perf_counter() - t0

    return EvalResult(
        val_quality=float(val_result.metric_value),
        test_quality=float(test_result.metric_value),
        val_time_reported=float(val_result.duration_time),
        test_time_reported=float(test_result.duration_time),
        wall_time_seconds=float(wall_time),
        weights_prunable=int(ctx.get_current_weights_prunable()),
    )


def evaluate_without_baking(
    ctx: TabPFNContext_2_6,
    masks: Dict[str, torch.Tensor],
) -> EvalResult:
    """Apply masks temporarily, evaluate the model quality, and then restore the original weights."""
    models = get_all_models(ctx)
    all_backups: List[Tuple[Any, Dict[str, Dict[str, torch.Tensor]]]] = []

    try:
        for model in models:
            all_backups.append((model, backup_prunable_weights(model)))

        for model in models:
            apply_masks_to_model(model, masks)

        return evaluate_current_state(ctx)

    finally:
        for model, backups in all_backups:
            restore_prunable_weights(model, backups)


def evaluate_with_baking(
    ctx: TabPFNContext_2_6,
    masks: Dict[str, torch.Tensor],
) -> EvalResult:
    """Permanently apply masks to all models, capture the resulting pruning state, and evaluate quality."""
    for model in get_all_models(ctx):
        apply_masks_to_model(model, masks)

    ctx.current_pruning_state = ctx.capture_current_pruning_state(model=ctx.model)
    return evaluate_current_state(ctx)


def run_single_seed(
    *,
    dataset_id: int,
    target_name: Optional[str],
    metric: str,
    prune_fraction: float,
    seed: int,
    device: Optional[str],
) -> SeedRunResult:
    """Run baseline, no-bake, restored, and baked evaluations for a single seed and return aggregated results."""
    print("\n" + "=" * 100)
    print(f"SEED {seed}")
    print("=" * 100)

    ctx = build_context_single_inner_fold(
        dataset_id=dataset_id,
        target_name=target_name,
        metric=metric,
        seed=seed,
        device=device,
    )

    masks = create_fixed_masks(
        model=ctx.model,
        prune_fraction=prune_fraction,
        seed=seed,
    )

    baseline = evaluate_current_state(ctx)
    no_bake = evaluate_without_baking(ctx, masks)
    restored = evaluate_current_state(ctx)

    baked_ctx = build_context_single_inner_fold(
        dataset_id=dataset_id,
        target_name=target_name,
        metric=metric,
        seed=seed,
        device=device,
    )
    baked_masks = create_fixed_masks(
        model=baked_ctx.model,
        prune_fraction=prune_fraction,
        seed=seed,
    )
    baked = evaluate_with_baking(baked_ctx, baked_masks)

    timing = measure_deepcopy_vs_mask_ops(ctx, masks)

    return SeedRunResult(
        seed=seed,
        baseline=baseline,
        no_bake=no_bake,
        restored=restored,
        baked=baked,
        timing=timing,
    )


def print_eval(label: str, result: EvalResult) -> None:
    """Print a formatted one-line summary of an EvalResult with its label."""
    print(
        f"{label:<12} | "
        f"val_q={result.val_quality:.6f} | "
        f"test_q={result.test_quality:.6f} | "
        f"val_t={result.val_time_reported:.4f}s | "
        f"test_t={result.test_time_reported:.4f}s | "
        f"wall={result.wall_time_seconds:.4f}s | "
        f"weights_prunable={result.weights_prunable}"
    )


def print_seed_result(result: SeedRunResult) -> None:
    """Print all four evaluation variants and timing information for a single seed run."""
    print(f"\nSeed {result.seed}")
    print_eval("baseline", result.baseline)
    print_eval("no_bake", result.no_bake)
    print_eval("restored", result.restored)
    print_eval("baked", result.baked)

    print(
        f"timing       | "
        f"deepcopy={result.timing.deepcopy_seconds:.4f}s | "
        f"mask_backup={result.timing.mask_backup_seconds:.4f}s | "
        f"mask_apply={result.timing.mask_apply_seconds:.4f}s | "
        f"mask_restore={result.timing.mask_restore_seconds:.4f}s"
    )


def summarize_results(results: List[SeedRunResult]) -> None:
    """Print an aggregated summary of quality, timing, and restore-correctness statistics across all seed runs."""
    def mean_of(values: List[float]) -> float:
        """Return the arithmetic mean of a list of floats."""
        return float(statistics.mean(values))

    no_bake_wall = [r.no_bake.wall_time_seconds for r in results]
    baked_wall = [r.baked.wall_time_seconds for r in results]

    no_bake_val = [r.no_bake.val_quality for r in results]
    baked_val = [r.baked.val_quality for r in results]

    no_bake_test = [r.no_bake.test_quality for r in results]
    baked_test = [r.baked.test_quality for r in results]

    deepcopy_times = [r.timing.deepcopy_seconds for r in results]
    mask_total_times = [
        r.timing.mask_backup_seconds +
        r.timing.mask_apply_seconds +
        r.timing.mask_restore_seconds
        for r in results
    ]

    same_val_count = sum(
        1 for r in results
        if abs(r.no_bake.val_quality - r.baked.val_quality) < 1e-12
    )
    same_test_count = sum(
        1 for r in results
        if abs(r.no_bake.test_quality - r.baked.test_quality) < 1e-12
    )

    restore_ok_count = sum(
        1 for r in results
        if abs(r.baseline.val_quality - r.restored.val_quality) < 1e-12
        and abs(r.baseline.test_quality - r.restored.test_quality) < 1e-12
    )

    print("\n" + "=" * 100)
    print("SUMMARY OVER ALL SEEDS")
    print("=" * 100)
    print(f"Seeds: {[r.seed for r in results]}")
    print(f"mean no_bake wall time : {mean_of(no_bake_wall):.4f}s")
    print(f"mean baked wall time   : {mean_of(baked_wall):.4f}s")
    print(f"mean no_bake val       : {mean_of(no_bake_val):.6f}")
    print(f"mean baked val         : {mean_of(baked_val):.6f}")
    print(f"mean no_bake test      : {mean_of(no_bake_test):.6f}")
    print(f"mean baked test        : {mean_of(baked_test):.6f}")
    print(f"mean deepcopy time     : {mean_of(deepcopy_times):.4f}s")
    print(f"mean mask total time   : {mean_of(mask_total_times):.4f}s")
    print(f"same val count         : {same_val_count}/{len(results)}")
    print(f"same test count        : {same_test_count}/{len(results)}")
    print(f"restore exact count    : {restore_ok_count}/{len(results)}")


def main() -> None:
    """Run the mask-based pruning evaluation across multiple seeds and print per-seed and summary results."""
    suppress_tabpfn_cpu_warning()

    dataset_id = 15
    target_name = None
    metric = ClassificationMetric.ACCURACY
    prune_fraction = 0.10
    device = None

    seeds = list(range(10))

    results: List[SeedRunResult] = []

    for seed in seeds:
        result = run_single_seed(
            dataset_id=dataset_id,
            target_name=target_name,
            metric=metric,
            prune_fraction=prune_fraction,
            seed=seed,
            device=device,
        )
        results.append(result)
        print_seed_result(result)

    summarize_results(results)


if __name__ == "__main__":
    main()