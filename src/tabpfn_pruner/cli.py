from __future__ import annotations

import io
import os
import sys
import time
import json
from dataclasses import asdict
from datetime import datetime

import torch

from cli_config import parse_args_to_config, RunConfig
from tabpfn_runtime import (
    init_tabpfn,
    compute_quality,
    TabPFNContext,
    QualityResult,
)
from pruner_pipeline import PipelineResult, PrunerPipeline
from pruner_utils import PrunerUtils  # NEU


class Tee(io.TextIOBase):
    def __init__(self, *streams: io.TextIOBase) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for s in self.streams:
            s.write(data)
        for s in self.streams:
            s.flush()
        return len(data)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def main() -> None:
    cfg: RunConfig = parse_args_to_config()

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    base_dir = os.path.join(project_root, "runs")
    os.makedirs(base_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir_name = f"run_{timestamp}"
    run_dir = os.path.join(base_dir, run_dir_name)
    os.makedirs(run_dir, exist_ok=True)

    log_filename = f"tabpfn_prune_log_{timestamp}.txt"
    log_path = os.path.join(run_dir, log_filename)

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    try:
        print("=== TabPFN Pruning Run ===")
        print(f"Timestamp: {timestamp}")
        print(f"Run-Verzeichnis: {run_dir}")
        print(f"Log-Datei: {log_path}")

        if cfg.runner is not None:
            print(f"Runner-JSON: {cfg.runner}")
            if cfg.has_explicit_pipeline:
                print(
                    "Modus: Runner (explizite Pipeline / pruned_transformer_blocks aktiv)"
                )
            else:
                print(
                    "Modus: Runner (keine explizite Pipeline, nur Parameter aus JSON)"
                )
        else:
            print("Modus: CLI-Parameter (kein Runner)")

        print("RunConfig:")
        for k, v in asdict(cfg).items():
            print(f"  {k} = {v}")
        print("=" * 60)

        ctx: TabPFNContext = init_tabpfn(
            openml_id=cfg.openml_id,
            target_col=cfg.target_col,
            test_size=cfg.test_size,
            random_state=42,
            device=None,
            n_passes=None,
            verbose=True,
        )

        backbone_initial = PrunerUtils.find_backbone_in_classifier(ctx.clf)
        base_nonzero_all = PrunerUtils.count_nonzero_params(backbone_initial)
        print(f"Ausgangszustand: nonzero_total={base_nonzero_all}")
        print("=" * 60)

        t0: float = time.perf_counter()
        base: QualityResult = compute_quality(
            ctx,
            metric=cfg.metric,
            average=cfg.qt_avg,
            verbose=True,
        )
        base_time: float = time.perf_counter() - t0

        qt_abs: float = base.metric_value * (1.0 - cfg.qt_pct / 100.0)
        print(
            f"{base.metric_name.upper()}0={base.metric_value:.4f} | "
            f"{base.metric_name.upper()}_abs={qt_abs:.4f} | "
            f"t_infer_base={base_time:.3f}s"
        )

        pipeline_runner: PrunerPipeline = PrunerPipeline(cfg=cfg)

        pipeline: PipelineResult = pipeline_runner.run(
            ctx=ctx,
            qt_abs=qt_abs,
            metric=cfg.metric,
            average=cfg.qt_avg,
            max_outer_loops=10,
            verbose=True,
        )

        if pipeline.transformer_pruner is not None:
            tb = pipeline.transformer_pruner
            removed = getattr(tb, "removed_indices", None)
            block_count = getattr(tb, "block_count", None)
            print("\nTransformer-Block-Pruning:")
            print(f"  entfernte Blöcke: {removed} / {block_count}")

        print(f"\nPipeline beendet nach {pipeline.iterations} Iterationen.")
        print("Pfad:", " -> ".join(pipeline.path) + "\n")
        print(
            f"Final {base.metric_name.upper()}={pipeline.final_Q:.4f} | "
            f"t_infer_final={pipeline.final_infer_time_s:.3f}s"
        )

        base_nonzero = base_nonzero_all

        if cfg.runner is None:
            runner_info = pipeline_runner.get_runner_json()
            runner_filename = f"runner_config_{timestamp}.json"
            runner_path = os.path.join(run_dir, runner_filename)
            with open(runner_path, "w", encoding="utf-8") as f:
                json.dump(runner_info, f, indent=2)
            print(f"Runner-JSON gespeichert: {runner_path}")

        for i, cp in enumerate(pipeline.checkpoints, start=1):
            nonzero_cp = cp["nonzero"]
            if base_nonzero > 0:
                pct_pruned = 100.0 * (base_nonzero - nonzero_cp) / base_nonzero
            else:
                pct_pruned = 0.0

            quality_pct = cp["Q"] * 100.0

            fname: str = (
                f"checkpoint{i}_"
                f"ParameterPruned={pct_pruned:.2f}_"
                f"Quality={quality_pct:.2f}.pt"
            )

            checkpoint_path = os.path.join(run_dir, fname)
            torch.save(cp["state"], checkpoint_path)
            print(
                f"Checkpoint gespeichert: {checkpoint_path} | "
                f"{base.metric_name.upper()}={cp['Q']:.4f} "
                f"({quality_pct:.2f}%) | "
                f"t_infer={cp['t_infer']:.3f}s | "
                f"nonzero={nonzero_cp}"
            )

        final_path = os.path.join(run_dir, "pruned_tab_pfn_final.pt")
        torch.save(pipeline.final_state, final_path)
        print(f"Final gespeichert: {final_path}")

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()
        print(f"Log-Datei erstellt: {log_path}")
        print(f"Alle Artefakte liegen in: {run_dir}")


if __name__ == "__main__":
    main()
