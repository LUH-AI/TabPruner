from __future__ import annotations

import os

from cli_config import parse_args_to_config, RunConfig
from cli_utils import CLI

from run_io import RunIO
from run_reporter import RunReporter
from run_orchestrator import RunOrchestrator


def get_project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main() -> None:
    cfg: RunConfig = parse_args_to_config()
    project_root = get_project_root()

    io = RunIO(project_root)
    reporter = RunReporter()
    orchestrator = RunOrchestrator(cfg)

    run_dir, log_path, timestamp = io.create_run_dir()

    CLI.configure(verbose=True)

    with io.logging_to_file(log_path):
        reporter.print_run_header(cfg, timestamp, run_dir, log_path)

        ctx, base_nonzero = orchestrator.prepare_context()
        base, qt_abs, _ = orchestrator.evaluate_baseline(ctx)

        pipeline = orchestrator.run_pipeline(ctx, qt_abs)
        reporter.summarize_pipeline(pipeline, base)

        io.save_runner_config_if_needed(cfg, pipeline, run_dir, timestamp)
        for step_idx, pruner in enumerate(pipeline.steps, start=1):
            state = getattr(pruner, "last_state", None)
            if state is None:
                continue

            io.save_checkpoint(
                state=state,
                run_dir=run_dir,
                checkpoint_name=f"checkpoint{step_idx:03d}_{pruner.shortname}_{timestamp}",
            )
        io.save_final_model(pipeline, run_dir)

    print(f"Log-Datei erstellt: {log_path}")
    print(f"Alle Artefakte liegen in: {run_dir}")


if __name__ == "__main__":
    main()
