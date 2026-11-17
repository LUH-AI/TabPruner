"""Exercise common evaluation and pruning isolation with small local models."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "tabpfn_pruner"))

from context.base_context import BaseContext
from context.fold import Fold, InnerFold, InnerFoldRuntime, OuterFold, OuterFoldRuntime
from context.model_context import ModelContext, QualityResult
from context.tabpfn_context_2 import TabPFNContext_2
from context.tabpfn_context_2_5 import TabPFNContext_2_5
from context.tabpfn_context_2_6 import TabPFNContext_2_6
from context.tabiclv2_context import TabICLv2_Context
from experimenter_runner import ExperimenterRunner
from pipeline_builder import PipelineBuilder
from pruner_pipeline import PrunerPipeline
from run_config import RunConfig
from run_executer import RunExecuter
from run_io import RunIO


class EvaluationContext(ModelContext):
    @property
    def context_name(self):
        return "test_model"

    def predict_for_quality(self, model, X):
        if self.dataset.dataset_type == 1:
            return model.predict_proba(X)
        return model.predict(X)


class ModelContextTests(unittest.TestCase):
    def context(self, classification=False):
        X = pd.DataFrame({"x": np.arange(12, dtype=float)})
        y = np.where(X.x < 6, "low", "high") if classification else 2 * X.x.to_numpy() + 1
        fold = Fold(X, y)
        model = LogisticRegression().fit(X, y) if classification else LinearRegression().fit(X, y)
        outer = OuterFold(fold, [], fold)
        runtime = OuterFoldRuntime(outer, [], model)
        return EvaluationContext(
            dataset=SimpleNamespace(dataset_type=1 if classification else 2, dataset_id=15, dataset_name="test"),
            metric="predictive_accuracy" if classification else "root_mean_squared_error",
            target_used="target", device="cpu", outer_fold_runtimes=[runtime],
        )

    def config(self, **overrides):
        values = dict(qt_pct=5, seed=0, outer_fold=3, inner_fold=8,
                      mode="dataset", iterator="fixed", openml_dataset_id=15,
                      baseline_only=True, runner_outer_fold=0, context="test_model")
        return RunConfig(**(values | overrides))

    def test_model_context_requires_only_name_and_prediction(self):
        self.assertEqual(ModelContext.__abstractmethods__, {"context_name", "predict_for_quality"})
        ctx = self.context()
        self.assertFalse(isinstance(ctx, BaseContext))
        self.assertFalse(hasattr(ctx, "current_pruning_state"))
        self.assertFalse(hasattr(ctx, "find_backbone"))
        self.assertIs(ctx.model, ctx.outer_fold_runtimes[0].outer_model)

    def test_real_classification_and_regression_prediction_once(self):
        for classification in (False, True):
            with self.subTest(classification=classification):
                ctx = self.context(classification)
                with patch.object(ctx, "predict_for_quality", wraps=ctx.predict_for_quality) as predict:
                    pipeline = PrunerPipeline(None)
                    pipeline.run(ctx, 0, baseline_only=True)
                predict.assert_called_once()
                expected = 1.0 if classification else 0.0
                self.assertAlmostEqual(pipeline.final_snap.Q_test, expected)
                self.assertIsNone(pipeline.final_snap.weights_abs)
                self.assertIsNone(pipeline.final_snap.structs_prunable)
                self.assertIsNone(pipeline.final_pruning_state)
                pipeline.final_snap.print(log_label="BASE")

    def test_validation_uses_shared_metric_code(self):
        ctx = self.context()
        runtime = ctx.active_outer_fold_runtime
        runtime.inner_runtimes = [InnerFoldRuntime(InnerFold([], runtime.outer_fold.test_fold), ctx.model)]
        self.assertAlmostEqual(ctx.compute_quality("val").metric_value, 0)

    def test_log_loss_handles_classes_missing_from_validation_fold(self):
        ctx = self.context(classification=True)
        ctx.metric = "log_loss"
        probabilities = np.array([[0.1, 0.8, 0.1], [0.2, 0.6, 0.2]])
        for classes, targets in (
            (np.array(["rare", "common", "other"]), np.array(["common", "common"])),
            (np.array([10, 20, 30]), np.array([20, 20])),
        ):
            with self.subTest(classes=classes):
                model = SimpleNamespace(classes_=classes, predict_proba=Mock(return_value=probabilities))
                fold = Fold(pd.DataFrame({"x": [0, 1]}), targets)
                result = ctx.compute_quality_on_fold_runtime(fold, model)
                self.assertAlmostEqual(result.metric_value, -np.log([0.8, 0.6]).mean())
                self.assertTrue(np.isfinite(result.metric_value))

    def test_invalid_log_loss_is_not_hidden_as_infinity(self):
        ctx = self.context(classification=True)
        ctx.metric = "log_loss"
        with patch("context.model_context.log_loss", side_effect=ValueError("invalid predictions")):
            with self.assertRaisesRegex(ValueError, "invalid predictions"):
                ctx.compute_quality("test")

    def test_log_loss_with_all_classes_matches_previous_calculation(self):
        ctx = self.context(classification=True)
        ctx.metric = "log_loss"
        for probabilities in (
            np.array([[0.8, 0.2], [0.3, 0.7]]),
            np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]]),
        ):
            with self.subTest(classes=probabilities.shape[1]):
                targets = np.arange(probabilities.shape[1])
                model = SimpleNamespace(classes_=targets, predict_proba=Mock(return_value=probabilities))
                fold = Fold(pd.DataFrame({"x": targets}), targets)
                result = ctx.compute_quality_on_fold_runtime(fold, model)
                self.assertAlmostEqual(result.metric_value, log_loss(targets, probabilities))

    def test_pipeline_logging_failure_propagates(self):
        processor = Mock()
        processor.process_logs.side_effect = ValueError("inf can not be used with MySQL")
        runner = ExperimenterRunner(Mock(), processor)
        runner.cfg = self.config()
        ctx = self.context()
        runner.run_executer = SimpleNamespace(ctx=ctx)
        pipeline = PrunerPipeline(None)
        with self.assertRaisesRegex(ValueError, "inf can not be used with MySQL"):
            pipeline.run(ctx, 0, baseline_only=True,
                         on_step_finished=lambda pipe, pruner, step, fold: runner._on_pipeline_step_finished(
                             pipeline=pipe, pruner=pruner, global_step=step, outer_fold_idx=fold,
                         ))
        processor.process_logs.assert_called_once()
        processor.process_results.assert_not_called()

    def test_database_retries_then_propagates_failure(self):
        runner = ExperimenterRunner(Mock(), Mock())
        write = Mock(side_effect=RuntimeError("lost connection"))
        with patch("experimenter_runner.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "lost connection"):
                runner._retry_db_call(write, label="test")
        self.assertEqual(write.call_count, 5)
        self.assertEqual(sleep.call_count, 4)

    def test_database_retry_can_recover(self):
        runner = ExperimenterRunner(Mock(), Mock())
        write = Mock(side_effect=[RuntimeError("lost connection"), None])
        with patch("experimenter_runner.time.sleep"):
            self.assertTrue(runner._retry_db_call(write, label="test"))
        self.assertEqual(write.call_count, 2)

    def test_pruning_entry_points_reject_model_context(self):
        ctx = self.context()
        with self.assertRaisesRegex(ValueError, "does not support pruning"):
            PrunerPipeline(Mock()).run(ctx, 0)
        with self.assertRaisesRegex(ValueError, "does not support pruning"):
            PipelineBuilder().build(self.config(), ctx=ctx, qt_abs=0.1)
        with patch("run_executer.ContextBuilder.build_context", return_value=ctx), \
             patch("run_executer.RunIO") as io:
            with self.assertRaisesRegex(ValueError, "does not support pruning"):
                RunExecuter().run(self.config(baseline_only=False))

    def test_baseline_executor_and_database_log_without_pruning_methods(self):
        ctx = self.context()
        with tempfile.TemporaryDirectory() as directory:
            def create_run_dir(io):
                io.run_dir = Path(directory)
                io.timestamp = "test"
                io.log_path = io.run_dir / "run.log"

            with patch("run_executer.ContextBuilder.build_context", return_value=ctx), \
                 patch.object(RunIO, "create_run_dir", create_run_dir), \
                 patch.object(ctx, "predict_for_quality", wraps=ctx.predict_for_quality) as predict:
                processor = Mock()
                runner = ExperimenterRunner(Mock(), processor)
                cfg = self.config(storage_mode=["normal", "zipped"])
                with patch.object(runner, "_build_run_config", return_value=cfg):
                    runner.run({})
            predict.assert_called_once()
            log = processor.process_logs.call_args.args[0]["pipeline_steps"]
            self.assertIsNone(log["weights_abs"])
            self.assertIsNone(log["memory_bytes_sparsity"])
            self.assertAlmostEqual(log["Q_test"], 0)
            result = processor.process_results.call_args.args[0]
            self.assertEqual(result["final_iterations_done"], 0)
            files = list(Path(directory).rglob("*"))
            self.assertTrue(any(p.name == "model.pt" for p in files))
            self.assertTrue(any(p.name == "model_fold_0.pt.zip" for p in files))
            self.assertFalse(any("pruning_state" in p.name for p in files))

    def test_existing_contexts_keep_pruning_inheritance(self):
        for cls in (TabPFNContext_2, TabPFNContext_2_5, TabPFNContext_2_6, TabICLv2_Context):
            self.assertTrue(issubclass(cls, BaseContext))
            self.assertTrue(issubclass(cls, ModelContext))
            self.assertFalse(cls.__abstractmethods__)

    def pruning_context(self):
        ctx = self.context()
        backbone = torch.nn.Module()
        backbone.transformer_encoder = torch.nn.Module()
        backbone.transformer_encoder.layers = torch.nn.ModuleList([])
        runtime = ctx.active_outer_fold_runtime
        runtime.outer_model = SimpleNamespace(model_=backbone)
        return TabPFNContext_2_5(
            dataset=ctx.dataset, metric=ctx.metric, target_used="target",
            device="cpu", outer_fold_runtimes=[runtime],
        )

    def test_pruning_evaluation_materializes_and_restores_state(self):
        ctx = self.pruning_context()
        with patch.object(ctx, "compute_quality_on_fold_runtime", return_value=SimpleNamespace(metric_value=0.5)), \
             patch.object(ctx, "backup_materialization", return_value={}) as backup, \
             patch.object(ctx, "run_fast_pruning") as apply, \
             patch.object(ctx, "restore_materialization") as restore:
            self.assertEqual(ctx.compute_quality("test").metric_value, 0.5)
        backup.assert_called_once()
        apply.assert_called_once()
        restore.assert_called_once()

    def test_pruning_evaluation_restores_state_on_failure(self):
        ctx = self.pruning_context()
        with patch.object(ctx, "compute_quality_on_fold_runtime", side_effect=RuntimeError("prediction failed")), \
             patch.object(ctx, "backup_materialization", return_value={}), \
             patch.object(ctx, "run_fast_pruning"), \
             patch.object(ctx, "restore_materialization") as restore:
            with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                ctx.compute_quality("test")
        restore.assert_called_once()

    def test_prunable_baseline_keeps_statistics_and_mask_artifacts(self):
        ctx = self.pruning_context()
        pipeline = PrunerPipeline(None)
        with patch.object(ctx, "compute_quality_on_fold_runtime", return_value=QualityResult("rmse", 0.5, 0.1)) as evaluate:
            pipeline.run(ctx, 0, baseline_only=True)
        evaluate.assert_called_once()
        self.assertEqual(pipeline.final_snap.weights_abs, 0)
        self.assertIsNotNone(pipeline.final_pruning_state)
        with tempfile.TemporaryDirectory() as directory:
            io = RunIO(self.config(storage_mode=["normal", "zipped"]))
            io.run_dir = Path(directory)
            io.timestamp = "test"
            io.save_pipeline_step(pipeline=pipeline, pruner=None, global_step=0, outer_fold_idx=0)
            io.save_final_model(pipeline, 0)
            self.assertGreater(pipeline.final_snap.bytes_sparsity, 0)
            self.assertTrue(any("pruning_state" in p.name for p in Path(directory).rglob("*")))


if __name__ == "__main__":
    unittest.main()
