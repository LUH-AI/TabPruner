"""Check model lifetimes, fold selection and persisted historical snapshots."""
# ruff: noqa: E402

import copy
import gc
import json
import sys
import tempfile
import threading
import unittest
import weakref
import zipfile
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "tabpfn_pruner"))

from config_resolver import ConfigResolver
from context.context_builder import ContextBuilder
from pipeline_builder import PipelineBuilder
from pruner.transformer_block_pruner import TransformerBlockPruner
from restore_executer import RestoreExecuter
from run_executer import RunExecuter
from run_io import RunIO

from tests import test_tabpfn3_pruning as fixtures


class PruningMemoryTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = fixtures.TabPFN3PruningTests()

    def make_context(self, version="TabPFN3_5", regression=False, extra_inner=False):
        ctx = self.fixtures.make_context(version, regression)
        if extra_inner:
            ctx.active_outer_fold_runtime.inner_runtimes.append(
                copy.deepcopy(ctx.active_outer_fold_runtime.inner_runtimes[0])
            )
        return ctx

    def test_context_keeps_only_its_isolated_runtime_copy(self):
        original = self.make_context()
        runtime = original.active_outer_fold_runtime
        original_model = weakref.ref(runtime.outer_model)
        ctx = type(original)(
            dataset=original.dataset, metric=original.metric, target_used="target",
            device="cpu", outer_fold_runtimes=[runtime],
        )
        self.assertIsNot(ctx.model, runtime.outer_model)
        self.assertIs(ctx.outer_fold_runtimes, ctx.base_state.outer_fold_runtimes)
        del original, runtime
        gc.collect()
        self.assertIsNone(original_model())
        self.assertTrue(np.isfinite(ctx.compute_quality("test").metric_value))

    def test_pruning_builder_filters_before_fitting_and_preserves_splits(self):
        for regression in (False, True):
            dataset = Mock()
            dataset.X = pd.DataFrame({"x": np.arange(90)})
            dataset.y = pd.Series(np.tile([0, 1], 45))
            dataset.dataset_type = 2 if regression else 1
            dataset.target_name = "target"
            cfg = self.fixtures.config("TabPFN3", inner_fold=8, runner_outer_fold=2)
            expected = ContextBuilder._build_outer_folds(dataset, cfg.seed, 3, 8)[2]
            with (
                patch("context.context_builder.Dataset.load_from_openml", return_value=dataset),
                patch.object(ContextBuilder, "_build_model_context") as build,
            ):
                ContextBuilder.build_context(cfg, outer_fold_indices=[2])
            selected = build.call_args.kwargs["outer_folds"]
            self.assertEqual(len(selected), 1)
            pd.testing.assert_frame_equal(selected[0].train_fold.X, expected.train_fold.X)
            pd.testing.assert_frame_equal(selected[0].test_fold.X, expected.test_fold.X)
            self.assertEqual(len(selected[0].inner_folds), 8)
            for actual, reference in zip(selected[0].inner_folds, expected.inner_folds, strict=True):
                pd.testing.assert_frame_equal(actual.valid_fold.X, reference.valid_fold.X)

    def check_serial_materialization(self, ctx, operation):
        models = ctx._iter_eval_models()
        originals = {id(model): copy.deepcopy(model.model_.state_dict()) for model in models}
        state = ctx.current_pruning_state.blocks[0].mlps[0]
        state.mask.reshape(-1)[0] = 0
        active = set()
        visited = []
        backup_original = ctx.backup_materialization
        restore_original = ctx.restore_materialization
        predict_original = ctx.predict_for_quality

        def backup(*args, **kwargs):
            self.assertEqual(active, set())
            model = kwargs["model"]
            active.add(id(model))
            visited.append(id(model))
            return backup_original(*args, **kwargs)

        def restore(*args, **kwargs):
            result = restore_original(*args, **kwargs)
            active.remove(id(kwargs["model"]))
            return result

        def predict(model, X):
            self.assertEqual(active, {id(model)})
            for other in models:
                if other is not model:
                    for key, value in other.model_.state_dict().items():
                        torch.testing.assert_close(value, originals[id(other)][key], rtol=0, atol=0)
            linear = ctx._get_module_by_path(state.path, model=model)
            self.assertEqual(linear.weight.reshape(-1)[0].item(), 0)
            return predict_original(model, X)

        with (
            patch.object(ctx, "backup_materialization", side_effect=backup),
            patch.object(ctx, "restore_materialization", side_effect=restore),
            patch.object(ctx, "predict_for_quality", side_effect=predict),
        ):
            operation()
        self.assertEqual(active, set())
        for model in models:
            for key, value in model.model_.state_dict().items():
                torch.testing.assert_close(value, originals[id(model)][key], rtol=0, atol=0)
        return visited

    def test_validation_test_and_search_predictions_only_backup_the_current_model(self):
        for version in fixtures.VERSION_CONTEXTS:
            for regression in (False, True):
                with self.subTest(version=version, regression=regression):
                    ctx = self.make_context(version, regression, extra_inner=True)
                    inner_ids = [id(runtime.model) for runtime in ctx.active_outer_fold_runtime.inner_runtimes]
                    visited = self.check_serial_materialization(ctx, lambda ctx=ctx: ctx.compute_quality("val"))
                    self.assertEqual(visited, inner_ids)
                    visited = self.check_serial_materialization(ctx, lambda ctx=ctx: ctx.compute_quality("test"))
                    self.assertEqual(visited, [id(ctx.model)])
                    visited = self.check_serial_materialization(ctx, ctx.predict_all_inner_val_outputs)
                    self.assertEqual(visited, inner_ids)

    def test_prediction_failure_restores_weights_before_next_evaluation(self):
        ctx = self.make_context(extra_inner=True)
        before = [copy.deepcopy(model.model_.state_dict()) for model in ctx._iter_eval_models()]
        ctx.current_pruning_state.blocks[0].mlps[0].mask.reshape(-1)[0] = 0
        predict = ctx.predict_for_quality
        calls = 0

        def fail_second(model, X):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("prediction failed")
            return predict(model, X)

        with patch.object(ctx, "predict_for_quality", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                ctx.compute_quality("val")
        for model, original in zip(ctx._iter_eval_models(), before, strict=True):
            for key, value in model.model_.state_dict().items():
                torch.testing.assert_close(value, original[key], rtol=0, atol=0)
        self.assertTrue(np.isfinite(ctx.compute_quality("test").metric_value))

    def test_materialization_failure_also_restores_modified_weights(self):
        ctx = self.make_context()
        before = copy.deepcopy(ctx.model.model_.state_dict())
        ctx.current_pruning_state.blocks[0].mlps[0].mask.reshape(-1)[0] = 0
        apply = ctx.run_fast_pruning

        def fail_after_apply(*args, **kwargs):
            apply(*args, **kwargs)
            raise RuntimeError("apply failed")

        with patch.object(ctx, "run_fast_pruning", side_effect=fail_after_apply):
            with self.assertRaisesRegex(RuntimeError, "apply failed"):
                ctx.compute_quality("test")
        for key, value in ctx.model.model_.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def prepare_io(self, cfg, directory):
        io = RunIO(cfg)
        io.run_dir = Path(directory)
        io.log_path = io.run_dir / "log.txt"
        io.timestamp = "fixture"
        return io

    def test_saved_history_final_model_sparse_restore_and_runner_replay(self):
        for version in fixtures.VERSION_CONTEXTS:
            for regression in (False, True):
                with self.subTest(version=version, regression=regression), tempfile.TemporaryDirectory() as directory:
                    ctx = self.make_context(version, regression)
                    # Exercise a retained TBP snapshot followed by two later mutations.
                    ctx.satisfy_qt = (
                        lambda q, qt, ctx=ctx: sum(b.removed for b in ctx.current_pruning_state.blocks) <= 1
                    )
                    cfg = self.fixtures.config(
                        version, iterator="fixed", pipeline_order=["SP-INT"], prepruner="TBP",
                        iterations=2, inner_fold=1, runner_outer_fold=2, storage_mode=["normal", "zipped"],
                        explorer_min_intervals=1, explorer_max_depth=0,
                    )
                    io = self.prepare_io(cfg, directory)
                    expected = {}
                    baseline_ref = None

                    def on_step(pipeline, pruner, global_step, outer_fold_idx, *, expected=expected):
                        nonlocal baseline_ref
                        self.assertEqual(outer_fold_idx, 2)
                        if pruner is None:
                            model = pipeline.base_model
                            baseline_ref = weakref.ref(model)
                        elif isinstance(pruner, TransformerBlockPruner):
                            model = next(block.model for block in pruner.blocks if block.success)
                        else:
                            model = pruner.last_model
                        self.assertIsNotNone(model)
                        expected[global_step] = copy.deepcopy(model.model_.state_dict())

                    with (
                        patch("run_executer.ContextBuilder.build_context", return_value=ctx) as build,
                        patch("run_executer.RunIO", return_value=io),
                        patch.object(io, "create_run_dir"),
                        patch.object(io, "logging_to_file", return_value=nullcontext()),
                    ):
                        executor = RunExecuter()
                        executor.run(cfg, on_step_finished=on_step)
                    self.assertEqual(build.call_args.kwargs["outer_fold_indices"], [2])
                    self.assertEqual(ctx.active_outer_fold_idx, 0)
                    self.assertEqual(executor.pipelines[0][0], 2)
                    self.assertEqual(set(expected), {0, 1, 2, 3})
                    self.assertIsNone(baseline_ref())
                    checkpoints = sorted((Path(directory) / "checkpoints/fold_2").iterdir())
                    self.assertEqual(len(checkpoints), 4)
                    for step, checkpoint in enumerate(checkpoints):
                        for zipped in (False, True):
                            model, state = io.load_checkpoint(checkpoint_dir=checkpoint, zipped=zipped)
                            self.assertEqual(set(model.model_.state_dict()), set(expected[step]))
                            for key, value in model.model_.state_dict().items():
                                torch.testing.assert_close(value, expected[step][key], rtol=0, atol=0)
                            fresh = self.make_context(version, regression)
                            fresh.run_fast_pruning(state)
                            for key, value in fresh.model.model_.state_dict().items():
                                torch.testing.assert_close(value, expected[step][key], rtol=0, atol=0)
                    final_dir = Path(directory) / "final/fold_2"
                    for zipped in (False, True):
                        if zipped:
                            with zipfile.ZipFile(final_dir / "model_fold_2.pt.zip") as archive:
                                final = torch.load(BytesIO(archive.read("data.pt")), weights_only=False)
                        else:
                            final = torch.load(final_dir / "model_fold_2.pt", weights_only=False)
                        for key, value in final.model_.state_dict().items():
                            torch.testing.assert_close(value, expected[3][key], rtol=0, atol=0)
                        suffix = ".pt.zip" if zipped else ".pt"
                        state = RestoreExecuter(cfg)._load_sparse_pruning_state(
                            final_dir / ("pruning_state_sparse_fold_2" + suffix)
                        )
                        fresh = self.make_context(version, regression)
                        fresh.run_fast_pruning(state)
                        for key, value in fresh.model.model_.state_dict().items():
                            torch.testing.assert_close(value, expected[3][key], rtol=0, atol=0)
                    runner_path = next(Path(directory).glob("runner_config_fold_2_*.json"))
                    self.assertEqual(json.loads(runner_path.read_text())["parameters"]["runner_outer_fold"], 2)
                    replay_cfg = ConfigResolver().resolve_runner_from_path(str(runner_path))
                    fresh = self.make_context(version, regression)
                    replay = PipelineBuilder().build(replay_cfg, ctx=fresh, qt_abs=0)
                    replay.run(fresh, 0)
                    for key, value in fresh.model.model_.state_dict().items():
                        torch.testing.assert_close(value, expected[3][key], rtol=0, atol=0)

    def test_background_save_failure_is_propagated_and_snapshot_is_retained(self):
        ctx = self.make_context()
        cfg = self.fixtures.config(
            "TabPFN3_5", iterator="fixed", pipeline_order=["SP-INT"], iterations=1,
            qt_pct=100, runner_outer_fold=2, explorer_min_intervals=1, explorer_max_depth=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            io = self.prepare_io(cfg, directory)
            original = io.save_pipeline_step
            failed_pruner = []

            def save(**kwargs):
                if kwargs["global_step"] == 1:
                    failed_pruner.append(kwargs["pruner"])
                    raise OSError("disk full")
                return original(**kwargs)

            with (
                patch("run_executer.ContextBuilder.build_context", return_value=ctx),
                patch("run_executer.RunIO", return_value=io),
                patch.object(io, "create_run_dir"),
                patch.object(io, "logging_to_file", return_value=nullcontext()),
                patch.object(io, "save_pipeline_step", side_effect=save),
                patch.object(io, "save_final_model") as final_save,
            ):
                with self.assertRaisesRegex(RuntimeError, "snapshot") as caught:
                    RunExecuter().run(cfg)
            self.assertIsInstance(caught.exception.__cause__, OSError)
            self.assertIsNotNone(failed_pruner[0].last_model)
            final_save.assert_not_called()

    def test_result_callback_failure_retains_the_already_saved_snapshot(self):
        ctx = self.make_context()
        cfg = self.fixtures.config(
            "TabPFN3_5", iterator="fixed", pipeline_order=["SP-INT"], iterations=1,
            qt_pct=100, runner_outer_fold=2, storage_mode=["normal"],
            explorer_min_intervals=1, explorer_max_depth=0,
        )
        failed_pruner = []

        def callback(pipeline, pruner, global_step, outer_fold_idx):
            if pruner is not None:
                failed_pruner.append(pruner)
                raise OSError("result callback failed")

        with tempfile.TemporaryDirectory() as directory:
            io = self.prepare_io(cfg, directory)
            with (
                patch("run_executer.ContextBuilder.build_context", return_value=ctx),
                patch("run_executer.RunIO", return_value=io),
                patch.object(io, "create_run_dir"),
                patch.object(io, "logging_to_file", return_value=nullcontext()),
            ):
                with self.assertRaisesRegex(RuntimeError, "snapshot"):
                    RunExecuter().run(cfg, on_step_finished=callback)
            self.assertIsNotNone(failed_pruner[0].last_model)
            checkpoint = next((Path(directory) / "checkpoints/fold_2").glob("checkpoint001*"))
            loaded, _ = io.load_checkpoint(checkpoint_dir=checkpoint)
            for key, value in loaded.model_.state_dict().items():
                torch.testing.assert_close(value, failed_pruner[0].last_model.model_.state_dict()[key], rtol=0, atol=0)

    def test_all_selected_pruning_folds_keep_their_original_output_indices(self):
        ctx = self.make_context()
        for _ in range(2):
            ctx.outer_fold_runtimes.append(copy.deepcopy(ctx.outer_fold_runtimes[0]))
            ctx.base_state.pruning_state.append(copy.deepcopy(ctx.base_state.pruning_state[0]))
        cfg = self.fixtures.config(
            "TabPFN3_5", iterator="fixed", pipeline_order=["SP-INT"], iterations=1,
            qt_pct=100, runner_outer_fold=-1, storage_mode=["normal"],
            explorer_min_intervals=1, explorer_max_depth=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            io = self.prepare_io(cfg, directory)
            callback = Mock()
            with (
                patch("run_executer.ContextBuilder.build_context", return_value=ctx) as build,
                patch("run_executer.RunIO", return_value=io),
                patch.object(io, "create_run_dir"),
                patch.object(io, "logging_to_file", return_value=nullcontext()),
            ):
                executor = RunExecuter()
                executor.run(cfg, on_step_finished=callback)
            self.assertEqual(build.call_args.kwargs["outer_fold_indices"], [0, 1, 2])
            self.assertEqual([index for index, _ in executor.pipelines], [0, 1, 2])
            self.assertEqual([call.kwargs["outer_fold_idx"] for call in callback.call_args_list], [0, 0, 1, 1, 2, 2])
            for index in range(3):
                self.assertTrue((Path(directory) / f"final/fold_{index}/model_fold_{index}.pt").is_file())

    def test_only_one_writer_is_active_and_callback_finishes_before_release(self):
        ctx = self.make_context()
        cfg = self.fixtures.config(
            "TabPFN3_5", iterator="fixed", pipeline_order=["SP-INT"], iterations=2,
            qt_pct=100, runner_outer_fold=2, explorer_min_intervals=1, explorer_max_depth=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            io = self.prepare_io(cfg, directory)
            original = io.save_pipeline_step
            pending = set()
            callback_steps = []
            lock = threading.Lock()

            def save(**kwargs):
                step = kwargs["global_step"]
                with lock:
                    self.assertEqual(pending, set())
                    pending.add(step)
                return original(**kwargs)

            def callback(pipeline, pruner, global_step, outer_fold_idx):
                with lock:
                    self.assertEqual(pending, {global_step})
                    self.assertIsNotNone(pipeline.base_model if pruner is None else pruner.last_model)
                    callback_steps.append(global_step)
                    pending.remove(global_step)

            with (
                patch("run_executer.ContextBuilder.build_context", return_value=ctx),
                patch("run_executer.RunIO", return_value=io),
                patch.object(io, "create_run_dir"),
                patch.object(io, "logging_to_file", return_value=nullcontext()),
                patch.object(io, "save_pipeline_step", side_effect=save),
            ):
                RunExecuter().run(cfg, on_step_finished=callback)
            self.assertEqual(callback_steps, [0, 1, 2])
            self.assertEqual(pending, set())


if __name__ == "__main__":
    unittest.main()
