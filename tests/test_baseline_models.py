"""Verify model/checkpoint selection without downloading pretrained weights."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "tabpfn_pruner"))

from constants import ContextName
from context.baseline_context import BASELINE_CONTEXTS
from context.context_builder import ContextBuilder
from context.model_context import ModelContext
from context.base_context import BaseContext
from experimenter_runner import ExperimenterRunner
from run_config import RunConfig


class BaselineModelTests(unittest.TestCase):
    def config(self, **overrides):
        return RunConfig(**(dict(qt_pct=5, seed=7, outer_fold=3, inner_fold=1,
                                 mode="dataset", iterator="search", baseline_only=True,
                                 context="TabPFN2", openml_dataset_id=15) | overrides))

    def test_all_nine_models_are_baseline_contexts(self):
        self.assertEqual(set(BASELINE_CONTEXTS), ContextName.ALL)
        self.assertEqual(len(BASELINE_CONTEXTS), 9)
        for name, cls in BASELINE_CONTEXTS.items():
            with self.subTest(name=name):
                self.assertTrue(issubclass(cls, ModelContext))
                self.assertFalse(issubclass(cls, BaseContext))
                self.assertFalse(cls.__abstractmethods__)
                model = cls.create_model(1, "cpu", 7)
                self.assertEqual(model.random_state, 7)
                if not cls.classification_only:
                    self.assertIsNotNone(cls.create_model(2, "cpu", 7))

    def test_synthetic_and_real_25_checkpoints_differ(self):
        synthetic = BASELINE_CONTEXTS["TabPFN2_5"]
        real = BASELINE_CONTEXTS["RealTabPFN2_5"]
        self.assertEqual(Path(synthetic.create_model(1, "cpu", 0).model_path).name,
                         "tabpfn-v2.5-classifier-v2.5_default-2.ckpt")
        self.assertEqual(Path(real.create_model(1, "cpu", 0).model_path).name,
                         "tabpfn-v2.5-classifier-v2.5_default.ckpt")
        self.assertEqual(Path(real.create_model(2, "cpu", 0).model_path).name,
                         "tabpfn-v2.5-regressor-v2.5_real.ckpt")
        self.assertNotEqual(synthetic.regressor_checkpoint, real.regressor_checkpoint)

    def test_new_versions_select_their_own_weights(self):
        expected = {
            "TabPFN3": "tabpfn-v3-classifier-v3_default.ckpt",
            "TabPFN3_5": "tabpfn-v3.5-20260909.safetensors",
            "TabPFN3_5_Fast": "tabpfn-v3.5-fast-20260909.safetensors",
        }
        for name, filename in expected.items():
            self.assertEqual(Path(BASELINE_CONTEXTS[name].create_model(1, "cpu", 0).model_path).name, filename)

    def test_tabicl_v1_is_explicit_and_classification_only(self):
        cls = BASELINE_CONTEXTS["TabICL"]
        model = cls.create_model(1, "cpu", 0)
        self.assertEqual(model.checkpoint_version, "tabicl-classifier-v1-20250208.ckpt")
        self.assertEqual(model.n_estimators, 32)
        self.assertIsNotNone(cls.unsupported_reason(2, 100, 4, None))
        with self.assertRaisesRegex(ValueError, "classification only"):
            cls.create_model(2, "cpu", 0)

    def test_limits_and_regression_skip_before_fitting(self):
        app = Mock()
        runner = ExperimenterRunner(app, Mock())
        for name in ("TabICL", "TabPFN2"):
            with self.subTest(context=name):
                runner.cfg = self.config(mode="tabarena", context=name, openml_task_id=123, tabarena_suite_id=457)
                with patch("experimenter_runner.OpenMLTaskBuilder.build_task",
                           return_value=SimpleNamespace(dataset_type=2, num_classes=None)), \
                     patch("experimenter_runner.Dataset.get_meta_from_id",
                           return_value={"num_samples": 100, "num_features": 4}):
                    skipped, reason = runner._should_skip_run()
                self.assertTrue(skipped)
                self.assertIn("classification only", reason)
        self.assertIsNotNone(BASELINE_CONTEXTS["TabPFN2"].unsupported_reason(1, 10_001, 4, 2))
        self.assertIsNone(BASELINE_CONTEXTS["TabPFN3_5"].unsupported_reason(1, 100_001, 600, 20))

    def test_tabpfn_v2_regressor_is_not_created(self):
        with patch("context.baseline_context.TabPFNRegressor.create_default_for_version") as create:
            with self.assertRaisesRegex(ValueError, "classification only"):
                BASELINE_CONTEXTS["TabPFN2"].create_model(2, "cpu", 7)
        create.assert_not_called()

    def test_baseline_automatically_limits_large_tasks_to_three_seeds(self):
        runner = ExperimenterRunner(Mock(), Mock())
        for rows, seed, expected_skip in (
            (2500, 9, False), (2501, 2, False), (2501, 3, True), (2501, 9, True),
        ):
            with self.subTest(rows=rows, seed=seed):
                runner.cfg = self.config(
                    mode="tabarena", context="TabPFN3_5", seed=seed,
                    openml_task_id=123, tabarena_suite_id=457,
                )
                with patch("experimenter_runner.OpenMLTaskBuilder.build_task",
                           return_value=SimpleNamespace(dataset_type=1, num_classes=2)), \
                     patch("experimenter_runner.Dataset.get_meta_from_id",
                           return_value={"num_samples": rows, "num_features": 4}):
                    skipped, _ = runner._should_skip_run()
                self.assertEqual(skipped, expected_skip)

    def test_new_contexts_require_baseline_mode(self):
        for name in ContextName.ALL - ContextName.PRUNING:
            self.config(context=name).validate()
            with self.assertRaisesRegex(ValueError, "baseline_only"):
                self.config(context=name, baseline_only=False).validate()

    def test_baseline_grid_has_no_pruning_variations(self):
        root = Path(__file__).resolve().parents[1]
        cfg = yaml.safe_load((root / "config/tabpfn_baselines.yml").read_text(encoding="utf-8"))
        fields = cfg["PY_EXPERIMENTER"]["Database"]["table"]["keyfields"]
        self.assertEqual(fields["context"]["values"],
                         ["TabPFN2_5", "TabPFN2_6", "TabPFN3_5", "TabICLv2"])
        self.assertEqual(fields["baseline_only"]["values"], [1])
        for key, value in fields.items():
            if key not in {"context", "seed", "runner_outer_fold", "openml_task_id"}:
                self.assertEqual(len(value["values"]), 1, key)

    def test_builder_fits_one_selected_model_without_pruning(self):
        dataset = SimpleNamespace(X=pd.DataFrame({"x": np.arange(90)}), y=pd.Series(np.tile([0, 1, 2], 30)),
                                  dataset_type=1, target_name="target", print=Mock())
        cls = BASELINE_CONTEXTS["TabPFN3"]
        with patch("context.context_builder.Dataset.load_from_openml", return_value=dataset), \
             patch.object(cls, "create_model", return_value=Mock()) as create:
            ctx = ContextBuilder.build_context(self.config(context="TabPFN3"), outer_fold_indices=[2])
        create.assert_called_once()
        self.assertIsInstance(ctx, cls)
        self.assertEqual(len(ctx.outer_fold_runtimes), 1)
        ctx.model.fit.assert_called_once()
        self.assertFalse(hasattr(ctx, "base_state"))


if __name__ == "__main__":
    unittest.main()
