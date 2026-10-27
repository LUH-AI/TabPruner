"""Exercise real v3/v3.5 blocks and PyExperimenter writes without downloading weights."""
# ruff: noqa: E402

import copy
import json
import logging
import sqlite3
import sys
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from py_experimenter.config import DatabaseCfg
from py_experimenter.database_connector_lite import DatabaseConnectorLITE
from py_experimenter.result_processor import ResultProcessor
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.architectures.tabpfn_v3 import TabPFNV3, TabPFNV3Config
from tabpfn.architectures.tabpfn_v3_5 import TabPFNV3p5, TabPFNV3p5Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "tabpfn_pruner"))

from constants import ContextName, PrunerName
from context.baseline_context import BASELINE_CONTEXTS
from context.context_builder import ContextBuilder
from context.fold import Fold, InnerFold, InnerFoldRuntime, OuterFold, OuterFoldRuntime
from context.tabpfn_block_context import TabPFN2_5BlockContext
from context.tabpfn_context_2_6 import TabPFNContext_2_6
from context.tabpfn_context_3 import TabPFNContext_3, TabPFNContext_3_5, TabPFNContext_3_5Fast
from experimenter_runner import ExperimenterRunner
from pipeline_builder import PipelineBuilder
from pruner.explorer import Interval
from pruner.passthrough_bock import PassthroughBlockTabPFN3
from pruner.pruner_step import IntervalPrunerStep, TransformerBlockPrunerStep
from pruner.structured_interval_pruner import StructuredIntervalPruner
from pruner.transformer_block_pruner import TransformerBlockPruner
from pruner.unstructured_interval_pruner import UnstructuredIntervalPruner
from run_config import RunConfig
from run_io import RunIO

VERSION_CONTEXTS = {
    ContextName.TABPFN3: TabPFNContext_3,
    ContextName.TABPFN3_5: TabPFNContext_3_5,
    ContextName.TABPFN3_5_FAST: TabPFNContext_3_5Fast,
}


def small_backbone(version, task_type="multiclass"):
    torch.manual_seed(7)
    options = dict(
        embed_dim=8,
        dist_embed_num_blocks=1,
        dist_embed_num_heads=2,
        dist_embed_num_inducing_points=2,
        feat_agg_num_blocks=1,
        feat_agg_num_heads=2,
        feat_agg_num_cls_tokens=2,
        nlayers=2,
        icl_num_heads=2,
        decoder_num_heads=2,
        decoder_head_dim=4,
        softmax_scaling_mlp_hidden_dim=4,
        max_num_classes=3,
        num_buckets=4,
    )
    if version == "TabPFN3":
        model = TabPFNV3(
            config=TabPFNV3Config(**options), task_type=task_type, n_out=3 if task_type == "multiclass" else 4
        )
    else:
        model = TabPFNV3p5(config=TabPFNV3p5Config(**options, cell_ecdf_num_buckets=8))
    # Library constructors zero-initialize residual projections. Populate them so
    # pruning tests exercise meaningful forward changes in both MLP projections.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.normal_(module.weight, std=0.1)
    return model.eval()


class TinyClassifier(TabPFNClassifier):
    """Use a real architecture's forward pass with a fixed, tiny training context."""

    def __init__(self, backbone):
        self.models_ = [backbone]

    def predict_proba(self, X):
        x = torch.cat((torch.arange(12).reshape(4, 3).float() / 10, torch.tensor(X.to_numpy(), dtype=torch.float32)))
        with torch.inference_mode():
            output = self.model_(x[:, None, :], torch.tensor([0.0, 1.0, 0.0, 1.0])[:, None], task_type="multiclass")
        return output[:, 0, :2].softmax(-1).float().numpy()


class TinyRegressor(TabPFNRegressor):
    def __init__(self, backbone):
        self.models_ = [backbone]

    def predict(self, X):
        x = torch.cat((torch.arange(12).reshape(4, 3).float() / 10, torch.tensor(X.to_numpy(), dtype=torch.float32)))
        with torch.inference_mode():
            output = self.model_(x[:, None, :], torch.tensor([0.0, 1.0, 0.0, 1.0])[:, None], task_type="regression")
        return output[:, 0].mean(-1).float().numpy()


class TabPFN3PruningTests(unittest.TestCase):
    def test_new_versions_are_supported_for_pruning(self):
        self.assertTrue(set(VERSION_CONTEXTS) <= ContextName.PRUNING)

    def test_pruning_grid_selects_supported_contexts(self):
        config = OmegaConf.load(ROOT / "config" / "tabpfn_pruning.yml")
        contexts = set(config.PY_EXPERIMENTER.Database.table.keyfields.context["values"])
        self.assertTrue(contexts)
        self.assertTrue(contexts <= ContextName.PRUNING)

    def make_context(self, version, regression=False):
        X = pd.DataFrame([[0.1, 0.2, 0.5], [0.3, 0.4, 0.2]])
        y = np.array([0.0, 1.0]) if regression else np.array([0, 1])
        task_type = "regression" if regression else "multiclass"
        estimator = TinyRegressor if regression else TinyClassifier
        model = estimator(small_backbone(version, task_type))
        fold = Fold(X, y)
        inner = InnerFold([fold], fold)
        runtime = OuterFoldRuntime(
            OuterFold(fold, [inner], fold), [InnerFoldRuntime(inner, copy.deepcopy(model))], model
        )
        cls = VERSION_CONTEXTS[version]
        return cls(
            dataset=SimpleNamespace(dataset_type=2 if regression else 1, dataset_id=15, dataset_name="tiny"),
            metric="root_mean_squared_error" if regression else "predictive_accuracy",
            target_used="target",
            device="cpu",
            outer_fold_runtimes=[runtime],
        )

    def config(self, version, **overrides):
        values = dict(
            qt_pct=5,
            seed=1,
            outer_fold=3,
            inner_fold=1,
            mode="dataset",
            iterator="search",
            context=version,
            openml_dataset_id=15,
            pruners=[PrunerName.UP_INT, PrunerName.SP_INT],
        )
        return RunConfig(**(values | overrides))

    def test_model_selection_and_pruning_validation(self):
        for version, cls in VERSION_CONTEXTS.items():
            for task_type in (1, 2):
                with self.subTest(version=version, task_type=task_type):
                    self.config(version).validate()
                    model = BASELINE_CONTEXTS[version].create_model(task_type, "cpu", 11)
                    self.assertIn("v3-" if version == "TabPFN3" else "v3.5", str(model.model_path))
                    if version == ContextName.TABPFN3_5_FAST:
                        self.assertEqual(Path(model.model_path).name, "tabpfn-v3.5-fast-20260909.safetensors")
                    dataset = SimpleNamespace(dataset_type=task_type)
                    runtime = self.make_context(version, regression=task_type == 2).active_outer_fold_runtime
                    with (
                        patch.object(BASELINE_CONTEXTS[version], "create_model", return_value=model) as create,
                        patch("context.context_builder.OuterFoldRuntimeBuilder.build", return_value=runtime),
                    ):
                        context = ContextBuilder._build_model_context(
                            version,
                            dataset,
                            "predictive_accuracy",
                            [runtime.outer_fold],
                            "target",
                            "cpu",
                            seed=11,
                        )
                    create.assert_called_once_with(task_type, "cpu", 11)
                    self.assertIsInstance(context, cls)
                    self.assertEqual(model.fit_mode, "fit_preprocessors")
                    self.assertEqual(context.context_name, version)

    def test_only_icl_mlps_are_prunable_and_restoration_is_exact(self):
        for version in VERSION_CONTEXTS:
            with self.subTest(version=version):
                ctx = self.make_context(version)
                view = ctx.get_active_weights(seed=7)
                self.assertEqual(len(view.params_to_prune), 4)
                self.assertTrue(all(path.startswith("icl_blocks.") for path in view.params_to_prune))
                before = copy.deepcopy(ctx.snapshot_state_dict())
                baseline = ctx.predict_for_quality(ctx.model, ctx.active_outer_fold_runtime.outer_fold.test_fold.X)
                pruner = UnstructuredIntervalPruner(ctx=ctx, qt_abs=0)
                removed = pruner.apply_interval(None, view, Interval(0, 25))
                self.assertEqual(removed, view.active_indices.numel() // 4)
                ctx.current_pruning_state.blocks[1].removed = True
                backup = ctx.backup_materialization(ctx.current_pruning_state)
                ctx.run_fast_pruning()
                self.assertIsInstance(ctx.model.model_.icl_blocks[1], PassthroughBlockTabPFN3)
                self.assertEqual(
                    ctx.get_current_weights_active_abs(),
                    sum(int((p != 0).sum()) for p in ctx.model.model_.parameters()),
                )
                pruned_output = ctx.predict_for_quality(ctx.model, ctx.active_outer_fold_runtime.outer_fold.test_fold.X)
                self.assertTrue(np.isfinite(pruned_output).all())
                self.assertFalse(np.allclose(pruned_output, baseline))
                for path, tensor in before.items():
                    if not path.startswith("icl_blocks."):
                        torch.testing.assert_close(ctx.snapshot_state_dict()[path], tensor, rtol=0, atol=0)
                ctx.restore_materialization(backup)
                for path, tensor in before.items():
                    torch.testing.assert_close(ctx.snapshot_state_dict()[path], tensor, rtol=0, atol=0)
                np.testing.assert_array_equal(
                    ctx.predict_for_quality(ctx.model, ctx.active_outer_fold_runtime.outer_fold.test_fold.X), baseline
                )

    def test_structured_pruning_zeros_weights_and_bias_and_commits_to_all_folds(self):
        for version in VERSION_CONTEXTS:
            with self.subTest(version=version):
                ctx = self.make_context(version)
                view = ctx.get_active_structs(seed=4)
                selected = view.active_structs[: len(view.active_structs) // 2]
                removed = StructuredIntervalPruner(ctx=ctx, qt_abs=0).apply_interval(None, view, Interval(0, 50))
                self.assertEqual(removed, len(selected))
                ctx.commit()
                for model in ctx._iter_eval_models():
                    for path, row in selected:
                        linear = ctx._get_module_by_path(path, model=model)
                        self.assertEqual(int(torch.count_nonzero(linear.weight[row])), 0)
                        if linear.bias is not None:
                            self.assertEqual(linear.bias[row].item(), 0)

    def test_fixed_and_search_accept_pruning_on_real_backbones(self):
        for version in VERSION_CONTEXTS:
            for iterator in ("fixed", "search"):
                with self.subTest(version=version, iterator=iterator):
                    ctx = self.make_context(version)
                    before = ctx.get_current_weights_prunable()
                    cfg = self.config(
                        version,
                        iterator=iterator,
                        iterations=1,
                        pipeline_order=[PrunerName.UP_INT, PrunerName.SP_INT],
                        explorer_min_intervals=1,
                        explorer_max_depth=1,
                    )
                    pipeline = PipelineBuilder().build(cfg, ctx=ctx, qt_abs=0)
                    pipeline.run(ctx, 0)
                    self.assertEqual(len(pipeline.steps), 1)
                    self.assertLess(pipeline.final_snap.weights_prunable, before)
                    self.assertGreaterEqual(pipeline.final_snap.Q_val, 0)

    def test_sparse_state_round_trip_restores_both_weights_and_block_removals(self):
        for version in VERSION_CONTEXTS:
            with self.subTest(version=version):
                ctx = self.make_context(version)
                fresh = self.make_context(version)
                view = ctx.get_active_weights(seed=2)
                UnstructuredIntervalPruner(ctx=ctx, qt_abs=0).apply_interval(None, view, Interval(0, 25))
                ctx.current_pruning_state.blocks[0].removed = True
                ctx.commit()
                io = RunIO(self.config(version))
                checkpoint = io._pruning_state_to_sparse_checkpoint(ctx.current_pruning_state)
                fresh.current_pruning_state = io.dense_pruning_state_from_sparse(checkpoint)
                fresh.commit()
                self.assertIsInstance(fresh.model.model_.icl_blocks[0], PassthroughBlockTabPFN3)
                self.assertEqual(ctx.get_current_weights_prunable(), fresh.get_current_weights_prunable())
                for path, tensor in ctx.snapshot_state_dict().items():
                    torch.testing.assert_close(fresh.snapshot_state_dict()[path], tensor, rtol=0, atol=0)

    def test_sequential_tbp_rejects_incompatible_combination_and_restores_on_error(self):
        for version in VERSION_CONTEXTS:
            with self.subTest(version=version):
                ctx = self.make_context(version)
                real_measure = ctx._measure_snapshot_for_current_working_state
                evaluated = []

                def measure(ctx=ctx, evaluated=evaluated, real_measure=real_measure, **kwargs):
                    evaluated.append([b.removed for b in ctx.current_pruning_state.blocks])
                    snapshot = real_measure(**kwargs)
                    snapshot.Q_val = 1.0 if sum(evaluated[-1]) <= 1 else 0.0
                    return snapshot

                with patch.object(ctx, "_measure_snapshot_for_current_working_state", side_effect=measure):
                    tbp = TransformerBlockPruner(ctx=ctx, qt_abs=0.9).run()
                self.assertEqual([b.success for b in tbp.blocks], [True, False])
                self.assertEqual(evaluated[:2], [[True, False], [True, True]])
                first_snapshot = tbp.blocks[0].snapshot
                self.assertEqual(
                    first_snapshot.weights_active_abs,
                    sum(int((p != 0).sum()) for p in tbp.blocks[0].model.model_.parameters()),
                )
                saved = ctx.snapshot_state_dict()
                with patch.object(ctx, "predict_for_quality", side_effect=RuntimeError("prediction failed")):
                    with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                        ctx.compute_quality("test")
                for key, tensor in saved.items():
                    torch.testing.assert_close(ctx.snapshot_state_dict()[key], tensor)

    def test_old_block_layout_still_works(self):
        for cls in (TabPFNContext_2_6, TabPFN2_5BlockContext):
            backbone = torch.nn.Module()
            backbone.blocks = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {"mlp": torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.GELU(), torch.nn.Linear(8, 4))}
                    )
                ]
            )
            base = self.make_context("TabPFN3")
            runtime = base.active_outer_fold_runtime
            runtime.outer_model = SimpleNamespace(model_=backbone)
            ctx = cls(
                dataset=base.dataset,
                metric=base.metric,
                target_used="target",
                device="cpu",
                outer_fold_runtimes=[runtime],
            )
            self.assertEqual(ctx.current_pruning_state.blocks[0].path, "blocks.0")
            ctx.current_pruning_state.blocks[0].removed = True
            backup = ctx.backup_materialization(ctx.current_pruning_state)
            ctx.run_fast_pruning()
            self.assertEqual(ctx.get_current_weights_prunable(), 0)
            ctx.restore_materialization(backup)
            self.assertEqual(len(ctx.iter_prunable_linear_modules()), 2)

    def test_skip_rules_for_new_models(self):
        for version in VERSION_CONTEXTS:
            runner = ExperimenterRunner(Mock(), Mock())
            runner.cfg = self.config(version, mode="tabarena", openml_task_id=363691, tabarena_suite_id=457)
            task = SimpleNamespace(dataset_type=1, num_classes=2)
            with (
                patch("experimenter_runner.OpenMLTaskBuilder.build_task", return_value=task),
                patch(
                    "experimenter_runner.Dataset.get_meta_from_id", return_value={"num_samples": 100, "num_features": 4}
                ),
            ):
                self.assertEqual(runner._should_skip_run(), (False, None))
                runner.cfg.iterator = "fixed"
                self.assertTrue(runner._should_skip_run()[0])
            runner.cfg.seed = 3
            with (
                patch("experimenter_runner.OpenMLTaskBuilder.build_task", return_value=task),
                patch(
                    "experimenter_runner.Dataset.get_meta_from_id",
                    return_value={"num_samples": 3000, "num_features": 4},
                ),
            ):
                self.assertIn("additional seeds", runner._should_skip_run()[1])

    def test_model_limits_are_applied_to_pruning(self):
        for version in VERSION_CONTEXTS:
            limit = BASELINE_CONTEXTS[version].max_features
            cases = (
                (1_500_000, limit, 160, None),
                (1_500_001, limit, 160, "training samples"),
                (100, limit + 1, 2, "features"),
                (100, 4, 161, "classes"),
            )
            for rows, features, classes, expected_reason in cases:
                with self.subTest(version=version, rows=rows, features=features, classes=classes):
                    runner = ExperimenterRunner(Mock(), Mock())
                    runner.cfg = self.config(version, mode="tabarena", openml_task_id=123, tabarena_suite_id=457)
                    task = SimpleNamespace(dataset_type=1, num_classes=classes)
                    with (
                        patch("experimenter_runner.OpenMLTaskBuilder.build_task", return_value=task),
                        patch("experimenter_runner.Dataset.get_meta_from_id",
                              return_value={"num_samples": rows, "num_features": features}),
                    ):
                        skipped, reason = runner._should_skip_run()
                    self.assertEqual(skipped, expected_reason is not None)
                    if expected_reason:
                        self.assertIn(expected_reason, reason)

    def test_pipeline_values_are_written_to_real_database(self):
        for version in VERSION_CONTEXTS:
            for regression in (False, True):
                with (
                    self.subTest(version=version, regression=regression),
                    tempfile.TemporaryDirectory() as directory,
                    ExitStack() as connections,
                ):
                    logger = logging.getLogger("tabpfn3-database-test")
                    cfg_yaml = OmegaConf.load(ROOT / "config" / "tabpfn_pruning.yml")
                    cfg_yaml.PY_EXPERIMENTER.Database.provider = "sqlite"
                    cfg_yaml.PY_EXPERIMENTER.Database.database = str(Path(directory) / "experiments")
                    db_config = DatabaseCfg.extract_config(cfg_yaml, logger)
                    connector = DatabaseConnectorLITE(db_config, False, logger)
                    connect = connector.connect

                    def connect_tracked(connect=connect, connections=connections):
                        # PyExperimenter's existing-row lookup leaves a connection
                        # open. Own its lifetime so Windows can remove the test DB.
                        connection = connect()
                        connections.callback(connection.close)
                        return connection

                    connector.connect = connect_tracked
                    connector.create_table_if_not_existing()
                    keys = {name: field.values[0] for name, field in db_config.keyfields.items()}
                    connector.add_experiment(keys | {"context": version})
                    processor = ResultProcessor(db_config, connector, 1, logger)
                    runner = ExperimenterRunner(Mock(), processor)
                    ctx = self.make_context(version, regression)
                    runner.cfg = self.config(
                        version,
                        runner="fixture",
                        pipeline_steps=[
                            TransformerBlockPrunerStep(1, PrunerName.TBP, [0]),
                            IntervalPrunerStep(2, PrunerName.UP_INT, 3, ["0,25"]),
                            IntervalPrunerStep(3, PrunerName.SP_INT, 4, ["0,25"]),
                        ],
                    )
                    pipeline = PipelineBuilder().build(runner.cfg, ctx=ctx, qt_abs=0)
                    run_io = RunIO(runner.cfg)
                    run_io.run_dir = Path(directory)
                    run_io.timestamp = "fixture"
                    expected = []

                    def on_step(
                        pipeline_obj, pruner, step, fold, *, run_io=run_io, runner=runner, expected=expected, ctx=ctx
                    ):
                        run_io.save_pipeline_step(
                            pipeline=pipeline_obj, pruner=pruner, global_step=step, outer_fold_idx=fold
                        )
                        runner._on_pipeline_step_finished(
                            pipeline=pipeline_obj, pruner=pruner, global_step=step, outer_fold_idx=fold
                        )
                        snapshot = (
                            pipeline_obj.base_snap
                            if pruner is None
                            else (
                                pruner.blocks[0].snapshot
                                if isinstance(pruner, TransformerBlockPruner)
                                else pruner.last_snapshot
                            )
                        )
                        actual_active = sum(int((p != 0).sum()) for p in ctx.model.model_.parameters())
                        self.assertEqual(snapshot.weights_active_abs, actual_active)
                        self.assertEqual(
                            snapshot.structs_active_abs, ctx.get_current_structures_active_abs(model=ctx.model)
                        )
                        expected.append(snapshot)

                    runner.run_executer = SimpleNamespace(ctx=ctx, pipelines=[(0, pipeline)])
                    pipeline.run(ctx, 0, on_step_finished=on_step)
                    runner._save_run_results()
                    with closing(sqlite3.connect(f"{db_config.database_name}.db")) as database:
                        database.row_factory = sqlite3.Row
                        logs = database.execute(
                            f"SELECT * FROM {db_config.table_name}__pipeline_steps ORDER BY step"
                        ).fetchall()
                        final = database.execute(f"SELECT * FROM {db_config.table_name}").fetchone()
                    self.assertEqual([row["kind"] for row in logs], ["BASE", "TBP", "UP-INT", "SP-INT"])
                    self.assertEqual([row["step"] for row in logs], [0, 1, 2, 3])
                    self.assertEqual(json.loads(logs[1]["meta"])["block_idx"], 0)
                    for row, snap in zip(logs, expected, strict=True):
                        self.assertEqual(row["experiment_id"], 1)
                        self.assertEqual(row["weights_prunable"], snap.weights_prunable)
                        self.assertEqual(row["weights_active_abs"], snap.weights_active_abs)
                        self.assertEqual(row["structs_prunable"], snap.structs_prunable)
                        self.assertAlmostEqual(row["Q_test"], snap.Q_test)
                        self.assertAlmostEqual(row["t_infer_test"], snap.t_infer_test)
                        self.assertGreater(row["memory_bytes_raw"], 0)
                        self.assertGreater(row["memory_bytes_sparsity"], 0)
                    self.assertEqual(final["context"], version)
                    self.assertEqual(final["final_skipped"], 0)
                    self.assertEqual(final["final_task_type"], 2 if regression else 1)
                    self.assertEqual(final["final_iterations_done"], 3)
                    self.assertAlmostEqual(final["final_Q_test"], pipeline.final_snap.Q_test)
                    self.assertLess(logs[-1]["weights_prunable"], logs[0]["weights_prunable"])

                    # Invalid iterator/pruner combinations must be persisted as
                    # skipped and must not start model fitting or log pruning steps.
                    connector.add_experiment(
                        keys
                        | {
                            "context": version,
                            "run_id": "invalid",
                            "iterator": "search",
                            "pruners": "_EXE_FIXED_",
                        }
                    )
                    skipped_runner = ExperimenterRunner(Mock(), ResultProcessor(db_config, connector, 2, logger))
                    invalid_cfg = self.config(version, pruners=["_EXE_FIXED_"])
                    with (
                        patch.object(skipped_runner, "_build_run_config", return_value=invalid_cfg),
                        patch("experimenter_runner.Dataset.get_meta_from_id", return_value={"dataset_name": "tiny"}),
                        patch("experimenter_runner.RunExecuter") as executor,
                    ):
                        skipped_runner.run({})
                    executor.assert_not_called()
                    with closing(sqlite3.connect(f"{db_config.database_name}.db")) as database:
                        skip = database.execute(
                            f"SELECT final_skipped, final_skipped_message FROM {db_config.table_name} WHERE ID=2"
                        ).fetchone()
                        skip_steps = database.execute(
                            f"SELECT COUNT(*) FROM {db_config.table_name}__pipeline_steps WHERE experiment_id=2"
                        ).fetchone()[0]
                    self.assertEqual(skip, (1, "fixed marker not allowed in search"))
                    self.assertEqual(skip_steps, 0)


if __name__ == "__main__":
    unittest.main()
