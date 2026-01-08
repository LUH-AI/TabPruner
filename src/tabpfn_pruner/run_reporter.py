from __future__ import annotations

from dataclasses import asdict
from typing import Optional

from cli_config import RunConfig
from pruner.pruner_step import IntervalPrunerStep, PrunerStep, TransformerBlockPrunerStep
from pruner_pipeline import PrunerPipeline
from pruner_utils import QualityResult


class RunReporter:
    def print_run_header(self, cfg: RunConfig, timestamp: str, run_dir: str, log_path: str) -> None:
        print("=== TabPFN Pruning Run ===")
        print(f"Timestamp: {timestamp}")
        print(f"Run-Verzeichnis: {run_dir}")
        print(f"Log-Datei: {log_path}")

        if cfg.runner is not None:
            print(f"Runner-JSON: {cfg.runner}")
            if cfg.has_explicit_pipeline:
                print("Modus: Runner (explizite Pipeline)")
            else:
                print("Modus: Runner (keine explizite Pipeline)")
        else:
            print("Modus: CLI-Parameter (kein Runner)")

        print("RunConfig:")
        for k, v in asdict(cfg).items():
            print(f"  {k} = {v}")
        print("=" * 60)

    def summarize_pipeline(self, pipeline: PrunerPipeline, base: QualityResult) -> None:
        metric = base.metric_name.upper()
        steps = pipeline.steps

        print(f"\nPipeline beendet nach {pipeline.iterations} Iterationen.")
        print("Pfad:")

        if not steps:
            print("  (keine Schritte)")
        else:
            base_Q = float(pipeline.base_Q_val) if pipeline.base_Q_val is not None else float("nan")
            base_t = float(pipeline.base_t_val) if pipeline.base_t_val is not None else float("nan")
            base_nz = int(pipeline.base_nonzero) if pipeline.base_nonzero is not None else 0

            print(f"  BASE: {metric}={base_Q:.4f}, t={base_t:.3f}s, nonzero={base_nz}")

            prev_nz: Optional[int] = base_nz if pipeline.base_nonzero is not None else None

            for i, pruner in enumerate(steps, start=1):
                kind = pruner.shortname

                snap = pruner.last_snapshot
                if snap is None:
                    Q = float("nan")
                    t = float("nan")
                    nonzero = 0
                else:
                    Q = float(snap.Q)
                    t = float(snap.t_infer)
                    nonzero = int(snap.weights_active_abs)

                pruned_step = 0
                if prev_nz is not None and prev_nz >= nonzero:
                    pruned_step = int(prev_nz - nonzero)

                pruned_total = 0
                if pipeline.base_nonzero is not None and pipeline.base_nonzero >= nonzero:
                    pruned_total = int(pipeline.base_nonzero - nonzero)

                prev_nz = nonzero

                step_obj: PrunerStep = pruner.get_pruner_step(step_index=i)

                seed_str = ""
                intervals_str = ""
                tbp_str = ""

                if isinstance(step_obj, IntervalPrunerStep):
                    seed_str = f", seed={int(step_obj.seed)}"
                    if step_obj.intervals:
                        intervals_str = f", intervals={step_obj.intervals}"
                elif isinstance(step_obj, TransformerBlockPrunerStep):
                    if step_obj.removed_indices:
                        tbp_str = f", removed_indices={step_obj.removed_indices}"

                print(
                    f"  {i}. {kind}: {metric}={Q:.4f}, "
                    f"t={t:.3f}s, nonzero={nonzero}, "
                    f"pruned_step={pruned_step}, pruned_total={pruned_total}"
                    f"{seed_str}{intervals_str}{tbp_str}"
                )

        print()
        final_Q = float(pipeline.final_Q_test) if pipeline.final_Q_test is not None else float("nan")
        final_t = float(pipeline.final_t_test) if pipeline.final_t_test is not None else float("nan")
        print(f"Final {metric}={final_Q:.4f} | t_infer_final={final_t:.3f}s")
