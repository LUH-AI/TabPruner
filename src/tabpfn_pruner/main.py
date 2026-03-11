from __future__ import annotations

from run_config import RunConfig
from pruner_pipeline import PrunerPipeline
from run_executer import RunExecuter
from run_io import RunIO


def _save_checkpoints(io: RunIO, pipeline: PrunerPipeline) -> None:
    """
    This function is given to the run executer to save the checkpoint
    """
    io.save_checkpoint(
        state=pipeline.base_state,
        checkpoint_name=f"checkpoint000_BASE_{io.timestamp}",
    )

    for step_idx, pruner in enumerate(pipeline.steps, start=1):
        state = pruner.last_state
        if state is None:
            continue

        io.save_checkpoint(
            state=state,
            checkpoint_name=f"checkpoint{step_idx:03d}_{pruner.shortname}_{io.timestamp}",
        )


def main() -> None:
    cfg: RunConfig = RunConfig.from_args()
    
    run_executer: RunExecuter = RunExecuter()
    run_executer.run(cfg, _save_checkpoints)


if __name__ == "__main__":
    main()