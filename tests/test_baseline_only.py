"""Baseline execution tests without model downloads or database access."""

import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "tabpfn_pruner"))

from app_config import AppConfigLoader
from config_resolver import ConfigResolver
from context.base_context import BaseContext, QualityResult
from context.model_context import ModelContext
from context.context_builder import ContextBuilder
from context.baseline_context import TabPFN2BaselineContext
from context.fold import OuterFoldRuntimeBuilder
from experimenter_builder import ExperimenterBuilder
from pruner_pipeline import PrunerPipeline
from run_config import RunConfig
from run_executer import RunExecuter


class BaselineOnlyTests(unittest.TestCase):
    def config(self, **overrides):
        values = dict(
            qt_pct=5, seed=0, outer_fold=3, inner_fold=8,
            mode="dataset", iterator="fixed", openml_dataset_id=15,
            baseline_only=True, runner_outer_fold=2,
        )
        return RunConfig(**(values | overrides))

    def context(self):
        ctx = Mock(spec=BaseContext)
        ctx.outer_fold_runtimes = [Mock()]
        ctx.compute_quality_on_fold_runtime.return_value = QualityResult("predictive_accuracy", 0.9, 0.1)
        ctx.measure_baseline_snapshot.side_effect = lambda: ModelContext.measure_baseline_snapshot(ctx)
        for name in (
            "get_current_weights_abs", "get_current_weights_prunable",
            "get_current_structures_abs", "get_current_structures_prunable",
            "get_current_weights_active_abs", "get_current_structures_active_abs",
        ):
            getattr(ctx, name).return_value = 10
        return ctx

    def test_default_and_experimenter_override(self):
        root = Path(__file__).resolve().parents[1]
        app = AppConfigLoader.load(str(root / "config" / "config.yml"))
        self.assertTrue(app.run.baseline_only)
        app.run.baseline_only = False
        app.start.mode = "dataset"
        effective = ExperimenterBuilder().build_effective_app_cfg(app, {"baseline_only": "1"})
        self.assertTrue(ConfigResolver().resolve(effective).baseline_only)
        self.assertFalse(app.run.baseline_only)

    def test_baseline_ignores_pruning_validation(self):
        self.config().validate()
        with self.assertRaises(ValueError):
            self.config(baseline_only=False).validate()
        with self.assertRaises(ValueError):
            self.config(mode="restore").validate()

    def test_single_test_evaluation_and_log(self):
        ctx = self.context()
        prepruner = Mock()
        iterator = Mock()
        callback = Mock()
        pipeline = PrunerPipeline(iterator, prepruner)
        pipeline.run(ctx, 2, callback, baseline_only=True)
        ctx.compute_quality_on_fold_runtime.assert_called_once_with(
            ctx.active_outer_fold_runtime.outer_fold.test_fold,
            ctx.active_outer_fold_runtime.outer_model,
        )
        ctx.compute_quality.assert_not_called()
        iterator.next.assert_not_called()
        prepruner.run.assert_not_called()
        callback.assert_called_once_with(pipeline, None, 0, 2)
        self.assertIs(pipeline.base_snap, pipeline.final_snap)
        self.assertEqual(pipeline.final_snap.Q_test, 0.9)
        self.assertIsNone(pipeline.final_snap.Q_val)
        self.assertEqual(pipeline.steps, [])

    def test_outer_splits_match_pruning(self):
        for task_type in (1, 2):
            dataset = SimpleNamespace(
                X=pd.DataFrame({"x": np.arange(90)}),
                y=pd.Series(np.tile([0, 1, 2], 30)), dataset_type=task_type,
            )
            baseline = ContextBuilder._build_outer_folds(dataset, 7, 3, 0)
            pruning = ContextBuilder._build_outer_folds(dataset, 7, 3, 3)
            for base, prune in zip(baseline, pruning):
                pd.testing.assert_frame_equal(base.train_fold.X, prune.train_fold.X)
                pd.testing.assert_frame_equal(base.test_fold.X, prune.test_fold.X)
                self.assertEqual(base.inner_folds, [])
            model = Mock()
            runtime = OuterFoldRuntimeBuilder.build(base_model=model, outer_fold=baseline[2])
            runtime.outer_model.fit.assert_called_once()
            self.assertEqual(runtime.inner_runtimes, [])

    def test_selected_fold_is_filtered_before_model_creation(self):
        dataset = SimpleNamespace(
            X=pd.DataFrame({"x": np.arange(90)}),
            y=pd.Series(np.tile([0, 1, 2], 30)), dataset_type=1,
            target_name="target", print=Mock(),
        )
        with patch("context.context_builder.Dataset.load_from_openml", return_value=dataset), \
             patch.object(TabPFN2BaselineContext, "create_model", return_value=Mock()):
            ctx = ContextBuilder.build_context(self.config(), outer_fold_indices=[2])
        folds = [runtime.outer_fold for runtime in ctx.outer_fold_runtimes]
        self.assertEqual(len(folds), 1)
        expected = ContextBuilder._build_outer_folds(dataset, 0, 3, 0)[2]
        pd.testing.assert_frame_equal(folds[0].test_fold.X, expected.test_fold.X)
        self.assertEqual(folds[0].inner_folds, [])

    def test_executor_preserves_original_fold_number(self):
        ctx = self.context()
        io = Mock()
        io.logging_to_file.return_value = nullcontext()
        callback = Mock()
        with patch("run_executer.ContextBuilder.build_context", return_value=ctx) as build, \
             patch("run_executer.RunIO", return_value=io), \
             patch("run_executer.PipelineBuilder") as pruning_builder:
            executor = RunExecuter()
            executor.run(self.config(), on_step_finished=callback)
        self.assertEqual(build.call_args.kwargs["outer_fold_indices"], [2])
        self.assertEqual(ctx.active_outer_fold_idx, 0)
        self.assertEqual(executor.pipelines[0][0], 2)
        ctx.compute_quality_on_fold_runtime.assert_called_once()
        pruning_builder.assert_not_called()
        io.save_runner_config.assert_not_called()
        self.assertEqual(callback.call_args.kwargs["outer_fold_idx"], 2)

    def test_all_outer_folds_are_evaluated_once(self):
        ctx = self.context()
        ctx.outer_fold_runtimes = [Mock(), Mock(), Mock()]
        io = Mock()
        io.logging_to_file.return_value = nullcontext()
        callback = Mock()
        with patch("run_executer.ContextBuilder.build_context", return_value=ctx), \
             patch("run_executer.RunIO", return_value=io):
            executor = RunExecuter()
            executor.run(self.config(runner_outer_fold=-1), on_step_finished=callback)
        self.assertEqual(ctx.compute_quality_on_fold_runtime.call_count, 3)
        self.assertEqual([idx for idx, _ in executor.pipelines], [0, 1, 2])
        self.assertEqual([call.kwargs["outer_fold_idx"] for call in callback.call_args_list], [0, 1, 2])

    def test_default_pipeline_keeps_validation_and_final_evaluation(self):
        ctx = self.context()
        snapshot = Mock(Q_val=0.9, t_infer_val=0.1, Q_test=0.9, t_infer_test=0.1,
                        weights_abs=10, weights_active_abs=10)
        ctx._measure_snapshot_for_current_working_state.return_value = snapshot
        iterator = Mock(step_index=0)
        iterator.next.return_value = None
        pipeline = PrunerPipeline(iterator)
        pipeline.run(ctx, 0)
        self.assertEqual(ctx._measure_snapshot_for_current_working_state.call_count, 2)
        ctx.compute_quality_on_fold_runtime.assert_not_called()
        iterator.next.assert_called_once_with(ctx)


if __name__ == "__main__":
    unittest.main()
