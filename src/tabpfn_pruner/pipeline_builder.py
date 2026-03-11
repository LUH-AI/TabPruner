from __future__ import annotations

from run_config import RunConfig
from iterator.fixed_steps_iterator import FixedStepsIterator
from iterator.search_iterator import SearchIterator
from iterator.runner_iterator import RunnerIterator
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner_pipeline import PrunerPipeline
from pruner_utils import TabPFNContext


class PipelineBuilder:
    """
    This class is used to build the pipline from run config
    """
    def build(self, cfg: RunConfig, *, ctx: TabPFNContext, qt_abs: float) -> PrunerPipeline:
        """
        Builds a fully pruner pipeline with the run config
        """

        width_schedule = [10, 20, 50]
        attempts_per_width_by_shortname = {
            "UP": int(cfg.up_attempts_per_width),
            "SP": int(cfg.sp_attempts_per_width),
        }

        state_manager = PrunerStateManager(
            min_intervals=cfg.explorer_min_intervals,
            max_depth=cfg.explorer_max_depth,
            width_schedule=width_schedule,
            attempts_per_width_by_shortname=attempts_per_width_by_shortname,
        )

        factory = PrunerFactoryRegistry(
            ctx=ctx,
            qt_abs=float(qt_abs),
            metric=cfg.metric,
            average=cfg.qt_avg,
        )
        
        if cfg.runner is not None:
            iterator = RunnerIterator(
                qt_abs=float(qt_abs),
                metric=cfg.metric,
                average=cfg.qt_avg,
                steps=cfg.pipeline_steps,
                pruner_factory_registry=factory,
                pruner_state_manager=state_manager,
            )
        elif cfg.iterator == "fixed":
            iterator = FixedStepsIterator(
                qt_abs=float(qt_abs),
                metric=cfg.metric,
                average=cfg.qt_avg,
                pruner_factory_registry=factory,
                pruner_state_manager=state_manager,
                order=cfg.pipeline_order,
                cycle=True,
                max_iterations=cfg.iterations,
            )
        elif cfg.iterator == "search":
            iterator = SearchIterator(
                qt_abs=float(qt_abs),
                metric=cfg.metric,
                average=cfg.qt_avg,
                pruner_factory_registry=factory,
                pruner_state_manager=state_manager,
                candidates=cfg.pruners,
                max_iterations=cfg.iterations
            )

        if iterator is None:
            raise Exception(f"No suitable iterator found. The pipeline needs an iterator: {cfg.iterator}")

        prepruner = factory.create(cfg.prepruner) if cfg.prepruner and not isinstance(iterator, RunnerIterator) else None

        return PrunerPipeline(iterator=iterator, prepruner = prepruner)
