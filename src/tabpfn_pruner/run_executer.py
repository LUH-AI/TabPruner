from typing import Callable
from cli import CLI
from run_config import RunConfig
from pipeline_builder import PipelineBuilder
from pruner_pipeline import PrunerPipeline
from pruner_utils import PrunerUtils, QualityResult, TabPFNContext
from run_io import RunIO


class RunExecuter:
    """
    Is used as main entry point to start a pipeline
    """

    def __init__(self) -> None:
            self.pipeline: PrunerPipeline
            self.io: RunIO

    def run(self, cfg: RunConfig, save_checkpoints:  Callable[[RunIO, PrunerPipeline], None]) -> None:
        """
        The generals set up function for pruning pipeline

        Creates all necessary objects for the pipeline and then creates the pipeline.
        Also counduct the pipeline after creation.

        Args:
            cfg: The runtime config
            save_checkpoints: A function the save the checkpoints
        """
        
        CLI.configure(verbose=cfg.debug_print)
        
        print(cfg)

        self.io = RunIO()
        self.io.create_run_dir()

        with self.io.logging_to_file():
            ctx: TabPFNContext = PrunerUtils.init_tabpfn(
                openml_id=cfg.openml_id,
                target_col=cfg.target_col,
                split_pct=cfg.split_pct,
                random_state=42,
                device=None,
            )

            quality_result: QualityResult = PrunerUtils.compute_quality(ctx, cfg.metric, cfg.qt_avg, "val")
            qt_abs = quality_result.metric_value * (1.0 - cfg.qt_pct / 100.0)
            self.pipeline = PipelineBuilder().build(cfg, ctx=ctx, qt_abs=qt_abs)

            self.pipeline.run(ctx=ctx)

            self.io.save_runner_config_if_needed(cfg, self.pipeline)
            save_checkpoints(self.io, self.pipeline)
            self.io.save_final_model(self.pipeline)