from __future__ import annotations

import io
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
import torch

from cli_config import parse_args_to_config, RunConfig
from tabpfn_runtime import init_tabpfn, compute_quality, TabPFNContext, QualityResult
from transformer_pruning import prune_transformer_blocks
from pruner_pipeline import PrunerPipeline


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

    os.makedirs("log", exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    log_filename = f"tabpfn_prune_log_{timestamp}.txt"
    log_path = os.path.join("log", log_filename)

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    try:
        print("=== TabPFN Pruning Run ===")
        print(f"Timestamp: {timestamp}")
        print(f"Log-Datei: {log_path}")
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

        report = prune_transformer_blocks(
            ctx=ctx,
            qt_abs=qt_abs,
            metric=cfg.metric,
            average=cfg.qt_avg,
            verbose=True,
        )
        print(
            f"Entfernte Blöcke: {report.removed_indices} / {report.block_count} | "
            f"final {report.metric_name.upper()}={report.final_metric_value:.4f} | "
            f"t_infer_pruned={report.infer_time_s:.3f}s | "
            f"nonzero_params={report.nonzero_params}"
        )

        pipeline_runner: PrunerPipeline = PrunerPipeline(cfg=cfg)

        pipeline = pipeline_runner.run(
            ctx=ctx,
            qt_abs=qt_abs,
            epsilon=cfg.epsilon,
            metric=cfg.metric,
            average=cfg.qt_avg,
            max_outer_loops=10,
            verbose=True,
        )

        print(f"\nPipeline beendet nach {pipeline.iterations} Iterationen.")
        print("Pfad:", " -> ".join(pipeline.path))
        print(
            f"Final {base.metric_name.upper()}={pipeline.final_Q:.4f} | "
            f"t_infer_final={pipeline.final_infer_time_s:.3f}s"
        )

        for i, cp in enumerate(pipeline.checkpoints):
            fname: str = (
                f"checkpoint_{i}_"
                f"{cp['label'].replace('(', '').replace(')', '').replace(' ', '_')}.pt"
            )
            torch.save(cp["state"], fname)
            print(
                f"Checkpoint gespeichert: {fname} | "
                f"{base.metric_name.upper()}={cp['Q']:.4f} | "
                f"t_infer={cp['t_infer']:.3f}s | "
                f"nonzero={cp['nonzero']}"
            )

        torch.save(pipeline.final_state, "pruned_tab_pfn_final.pt")
        print("Final gespeichert: pruned_tab_pfn_final.pt")

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()
        print(f"Log-Datei erstellt: {log_path}")


if __name__ == "__main__":
    main()
