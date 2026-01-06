from __future__ import annotations
from typing import List

from cli_config import RunConfig
from iterator.fixed_steps_iterator import FixedStepsIterator
from iterator.search_iterator import SearchIterator
from iterator.runner_iterator import RunnerIterator
from pruner.pruner_state_manager import PrunerStateManager
from pruner.pruner_factory_registry import PrunerFactoryRegistry
from pruner_pipeline import PrunerPipeline
from pruner_utils import TabPFNContext


class PipelineBuilder:
    def build(self, cfg: RunConfig, *, ctx: TabPFNContext, qt_abs: float) -> PrunerPipeline:
        metric = str(cfg.metric)
        average = str(cfg.qt_avg)
        mode = str(getattr(cfg, "iterator", "search")).strip().lower()

        if getattr(cfg, "runner", None) is not None or (getattr(cfg, "pipeline_steps", None) not in (None, [])):
            mode = "runner"

        prepruner = cfg.prepruner
        pruners = list(cfg.pruners or [])

        width_schedule = [10, 20, 50]
        attempts_per_width_by_shortname = {
            "UP": int(cfg.up_attempts_per_width),
            "SP": int(cfg.sp_attempts_per_width),
        }

        state_manager = PrunerStateManager(
            min_intervals=int(cfg.explorer_min_intervals),
            max_depth=int(cfg.explorer_max_depth),
            width_schedule=width_schedule,
            attempts_per_width_by_shortname=attempts_per_width_by_shortname,
        )

        factory = PrunerFactoryRegistry(
            ctx=ctx,
            qt_abs=float(qt_abs),
            metric=metric,
            average=average,
        )

        if mode == "runner":
            steps = list(cfg.pipeline_steps or [])
            it = RunnerIterator(
                qt_abs=float(qt_abs),
                metric=metric,
                average=average,
                steps=steps,
                pruner_factory_registry=factory,
                pruner_state_manager=state_manager,
            )
            return PrunerPipeline(iterator=it)

        if mode == "fixed":
            order = list(cfg.pipeline_order or ["UP", "SP"])
            order = [str(x).upper() for x in order]

            if prepruner is not None:
                pre = str(prepruner).upper()
                order = [x for x in order if x != pre]

            it = FixedStepsIterator(
                qt_abs=float(qt_abs),
                metric=metric,
                average=average,
                pruner_factory_registry=factory,
                pruner_state_manager=state_manager,
                order=order,
                prepruner=prepruner,
                cycle=True,
                max_iterations=cfg.iterations,
            )
            return PrunerPipeline(iterator=it)

        candidates: List[str] = []
        if "UP" in pruners:
            candidates.append("UP")
        if "SP" in pruners:
            candidates.append("SP")

        if prepruner is not None:
            pre = str(prepruner).upper()
            candidates = [c for c in candidates if c != pre]

        it = SearchIterator(
            qt_abs=float(qt_abs),
            metric=metric,
            average=average,
            pruner_factory_registry=factory,
            pruner_state_manager=state_manager,
            candidates=candidates,
            prepruner=prepruner,
            max_iterations=cfg.iterations,
            reset_kl_after_prepruner=False,
        )
        return PrunerPipeline(iterator=it)
