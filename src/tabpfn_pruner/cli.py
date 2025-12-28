from __future__ import annotations

import os
import shutil
import sys
import time
import json
from dataclasses import asdict
from datetime import datetime
from contextlib import contextmanager

import torch
import torch.nn as nn

from cli_config import parse_args_to_config, RunConfig
from pruner_pipeline import PipelineResult, PrunerPipeline
from pruner_utils import PrunerUtils, QualityResult, TabPFNContext
from cli_utils import CLI, Tee


def get_project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def create_run_dir(project_root: str) -> tuple[str, str, str]:
    base_dir = os.path.join(project_root, "artifacts", "runs")
    os.makedirs(base_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir = os.path.join(base_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    log_path = os.path.join(run_dir, f"tabpfn_prune_log_{timestamp}.txt")
    return run_dir, log_path, timestamp



@contextmanager
def logging_to_file(log_path: str):
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_file = open(log_path, "w", encoding="utf-8")

    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    try:
        yield
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()


def print_run_header(cfg: RunConfig, timestamp: str, run_dir: str, log_path: str) -> None:
    print("=== TabPFN Pruning Run ===")
    print(f"Timestamp: {timestamp}")
    print(f"Run-Verzeichnis: {run_dir}")
    print(f"Log-Datei: {log_path}")

    if cfg.runner is not None:
        print(f"Runner-JSON: {cfg.runner}")
        if cfg.has_explicit_pipeline:
            print("Modus: Runner (explizite Pipeline / pruned_transformer_blocks aktiv)")
        else:
            print("Modus: Runner (keine explizite Pipeline, nur Parameter aus JSON)")
    else:
        print("Modus: CLI-Parameter (kein Runner)")

    print("RunConfig:")
    for k, v in asdict(cfg).items():
        print(f"  {k} = {v}")
    print("=" * 60)


def prepare_context(cfg: RunConfig) -> tuple[TabPFNContext, int]:
    ctx: TabPFNContext = PrunerUtils.init_tabpfn(
        openml_id=cfg.openml_id,
        target_col=cfg.target_col,
        test_size=cfg.test_size,
        random_state=42,
        device=None,
    )

    backbone = PrunerUtils.find_backbone_in_classifier(ctx.clf)
    base_nonzero = PrunerUtils.count_nonzero_params(backbone)

    print(f"Ausgangszustand: nonzero_total={base_nonzero}")
    print("=" * 60)

    PrunerUtils.print_prunable_weights(backbone)
    print("=" * 60)

    return ctx, base_nonzero


def evaluate_baseline(ctx: TabPFNContext, cfg: RunConfig) -> tuple[QualityResult, float, dict]:
    backbone = PrunerUtils.find_backbone_in_classifier(ctx.clf)

    t0 = time.perf_counter()
    base: QualityResult = PrunerUtils.compute_quality(
        ctx,
        metric=cfg.metric,
        average=cfg.qt_avg,
    )
    base_time = time.perf_counter() - t0

    base_snapshot = {
        "weights_abs": PrunerUtils.get_current_weights_abs(backbone),
        "weights_prunable": PrunerUtils.get_current_weights_prunable(backbone),
        "structs_abs": PrunerUtils.get_current_structures_abs(backbone),
        "structs_prunable": PrunerUtils.get_current_structures_prunable(backbone),
        "weights_active_abs": PrunerUtils.get_current_weights_active_abs(backbone),
        "structs_active_abs": PrunerUtils.get_current_structures_active_abs(backbone),
        "t_infer": float(base_time),
        "Q": float(base.metric_value),
    }

    qt_abs = base.metric_value * (1.0 - cfg.qt_pct / 100.0)
    print(
        f"{base.metric_name.upper()}0={base.metric_value:.4f} | "
        f"{base.metric_name.upper()}_abs={qt_abs:.4f} | "
        f"t_infer_base={base_time:.3f}s | "
        f"w_abs={base_snapshot['weights_abs']} | "
        f"w_prunable={base_snapshot['weights_prunable']} | "
        f"s_abs={base_snapshot['structs_abs']} | "
        f"s_prunable={base_snapshot['structs_prunable']}"
    )

    return base, qt_abs, base_snapshot


def run_pruning_pipeline(
    cfg: RunConfig,
    ctx: TabPFNContext,
    qt_abs: float,
) -> tuple[PrunerPipeline, PipelineResult]:
    pipeline_runner = PrunerPipeline(cfg=cfg)

    CLI.start_keyboard_monitor(
        lambda: (
            pipeline_runner.request_stop()
            if hasattr(pipeline_runner, "request_stop")
            else setattr(pipeline_runner, "stop_requested", True)
        )
    )

    print("Pipeline gestartet. Zum Abbrechen 'q' + Enter eingeben (Bestätigung mit 'y').")

    pipeline: PipelineResult = pipeline_runner.run(
        ctx=ctx,
        qt_abs=qt_abs,
    )

    return pipeline_runner, pipeline


def summarize_pipeline(pipeline: PipelineResult, base: QualityResult) -> None:
    if pipeline.transformer_pruner is not None:
        tb = pipeline.transformer_pruner
        removed = getattr(tb, "removed_indices", None)
        block_count = getattr(tb, "block_count", None)
        print("\nTransformer-Block-Pruning:")
        print(f"  entfernte Blöcke: {removed} / {block_count}")

    print(f"\nPipeline beendet nach {pipeline.iterations} Iterationen.")
    print("Pfad:")

    checkpoints = pipeline.checkpoints

    if not checkpoints:
        print("  (keine Schritte)")
    else:
        base_cp = checkpoints[0]
        print(
            f"  BASE: {base.metric_name.upper()}={base_cp['Q']:.4f}, "
            f"t={base_cp['t_infer']:.3f}s, nonzero={base_cp['nonzero']}"
        )

        for i, cp in enumerate(checkpoints[1:], start=1):
            kind = cp.get("kind", "?")
            label = cp.get("label", f"STEP-{i}")
            Q = cp.get("Q", float("nan"))
            t = cp.get("t_infer", float("nan"))
            nonzero = cp.get("nonzero", 0)
            pruned_step = cp.get("pruned_step", 0)
            pruned_total = cp.get("pruned_total", 0)

            meta = cp.get("meta") or {}
            runner_meta = meta.get("runner") if isinstance(meta, dict) else None

            seed_str = ""
            intervals_str = ""
            if runner_meta:
                seed = runner_meta.get("seed", None)
                intervals = runner_meta.get("intervals") or []
                if seed is not None:
                    seed_str = f", seed={seed}"
                if intervals:
                    intervals_str = f", intervals={intervals}"

            print(
                f"  {i}. {kind}: {base.metric_name.upper()}={Q:.4f}, "
                f"t={t:.3f}s, nonzero={nonzero}, "
                f"pruned_step={pruned_step}, pruned_total={pruned_total}"
                f"{seed_str}{intervals_str}"
            )

    print()
    print(
        f"Final {base.metric_name.upper()}={pipeline.final_Q:.4f} | "
        f"t_infer_final={pipeline.final_infer_time_s:.3f}s"
    )


def save_runner_config_if_needed(
    cfg: RunConfig,
    pipeline_runner: PrunerPipeline,
    run_dir: str,
    timestamp: str,
) -> None:
    if cfg.runner is not None:
        src = cfg.runner

        if not os.path.isfile(src):
            print(f"Warnung: Runner-JSON '{src}' existiert nicht und kann nicht kopiert werden.")
            return

        dst_name = os.path.basename(src)
        dst_path = os.path.join(run_dir, dst_name)

        try:
            shutil.copy2(src, dst_path)
            print(f"Runner-JSON aus vorherigem Lauf kopiert: {dst_path}")
        except Exception as e:
            print(f"Warnung: Konnte Runner-JSON '{src}' nicht nach '{dst_path}' kopieren: {e}")
        return

    runner_info = pipeline_runner.get_runner_json()
    runner_filename = f"runner_config_{timestamp}.json"
    runner_path = os.path.join(run_dir, runner_filename)

    with open(runner_path, "w", encoding="utf-8") as f:
        json.dump(runner_info, f, indent=2)

    print(f"Runner-JSON gespeichert: {runner_path}")


def save_checkpoints(
    pipeline: PipelineResult,
    run_dir: str,
    base_nonzero: int,
    base_metric_name: str,
) -> None:
    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    for i, cp in enumerate(pipeline.checkpoints, start=1):
        state = cp["state"]

        nonzero_cp = cp["nonzero"]
        if base_nonzero > 0:
            pct_pruned = 100.0 * (base_nonzero - nonzero_cp) / base_nonzero
        else:
            pct_pruned = 0.0

        quality_pct = cp["Q"] * 100.0

        fname = (
            f"checkpoint{i}_"
            f"ParameterPruned={pct_pruned:.2f}_"
            f"Quality={quality_pct:.2f}.pt"
        )

        checkpoint_path = os.path.join(checkpoints_dir, fname)

        torch.save(state, checkpoint_path)

        sparse_fname = fname.replace(".pt", "_sparse.pt")
        sparse_path = os.path.join(checkpoints_dir, sparse_fname)

        sparse_ckpt = PrunerUtils.state_dict_to_sparse_checkpoint(state)
        torch.save(sparse_ckpt, sparse_path)

        print(
            f"Checkpoint gespeichert: {checkpoint_path} | "
            f"{base_metric_name.upper()}={cp['Q']:.4f} "
            f"({quality_pct:.2f}%) | "
            f"t_infer={cp['t_infer']:.3f}s | "
            f"nonzero={nonzero_cp}\n"
            f"  -> Sparsity-Checkpoint: {sparse_path}"
        )


def save_final_model(pipeline: PipelineResult, run_dir: str) -> str:
    final_path = os.path.join(run_dir, "pruned_tab_pfn_final.pt")
    torch.save(pipeline.final_state, final_path)
    print(f"Final gespeichert: {final_path}")
    return final_path


def main() -> None:
    cfg: RunConfig = parse_args_to_config()
    project_root = get_project_root()
    run_dir, log_path, timestamp = create_run_dir(project_root)

    CLI.configure(verbose=True)

    with logging_to_file(log_path):
        print_run_header(cfg, timestamp, run_dir, log_path)

        ctx, base_nonzero = prepare_context(cfg)
        base, qt_abs, _ = evaluate_baseline(ctx, cfg)

        pipeline_runner, pipeline = run_pruning_pipeline(cfg, ctx, qt_abs)
        summarize_pipeline(pipeline, base)

        save_runner_config_if_needed(cfg, pipeline_runner, run_dir, timestamp)
        save_checkpoints(pipeline, run_dir, base_nonzero, base.metric_name)
        save_final_model(pipeline, run_dir)

    print(f"Log-Datei erstellt: {log_path}")
    print(f"Alle Artefakte liegen in: {run_dir}")


if __name__ == "__main__":
    main()
