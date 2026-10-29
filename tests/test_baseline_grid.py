"""Check baseline experiment planning without fitting models or contacting the database."""

import math
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "tabpfn_pruner"))

from app_config import AppConfigLoader
from experimenter_builder import ExperimenterBuilder


class BaselineGridTests(unittest.TestCase):
    def test_task_lists_produce_only_required_experiments(self):
        app = AppConfigLoader.load(str(ROOT / "config/config.yml"))
        self.assertTrue(app.run.baseline_only)
        self.assertEqual(app.start.mode, "task")
        self.assertEqual(app.execution.baseline_config, "tabpfn_baselines.yml")
        task_sets = []
        for filename, count, seeds in (
            ("tabpfn_baselines.yml", 1020, list(range(10))),
            ("tabpfn_baselines_hard.yml", 153, list(range(3))),
        ):
            with self.subTest(filename=filename):
                path = ExperimenterBuilder().build_effective_pyexperimenter_config(
                    app, str(ROOT / "config" / filename)
                )
                try:
                    fields = yaml.safe_load(Path(path).read_text(encoding="utf-8"))[
                        "PY_EXPERIMENTER"]["Database"]["table"]["keyfields"]
                    self.assertEqual(fields["context"]["values"], ["TabPFN3_5"])
                    self.assertEqual(fields["seed"]["values"], seeds)
                    self.assertEqual(fields["runner_outer_fold"]["values"], [0, 1, 2])
                    self.assertEqual(math.prod(len(v["values"]) for v in fields.values()), count)
                    for field in fields.values():
                        self.assertEqual(len(field["values"]), len(set(field["values"])))
                    task_sets.append(set(fields["openml_task_id"]["values"]))
                finally:
                    os.remove(path)
        self.assertEqual(len(task_sets[0]), 34)
        self.assertEqual(len(task_sets[1]), 17)
        self.assertFalse(task_sets[0] & task_sets[1])

    def test_baseline_rejects_pruning_grid_before_creating_experiments(self):
        app = AppConfigLoader.load(str(ROOT / "config/config.yml"))
        with self.assertRaisesRegex(ValueError, "pruning keyfields"):
            ExperimenterBuilder().build_effective_pyexperimenter_config(
                app, str(ROOT / "config/tabpfn_pruning.yml")
            )

    def test_row_baseline_flag_also_rejects_pruning_grid(self):
        app = AppConfigLoader.load(str(ROOT / "config/config.yml"))
        app.run.baseline_only = False
        grid = yaml.safe_load((ROOT / "config/tabpfn_pruning.yml").read_text(encoding="utf-8"))
        grid["PY_EXPERIMENTER"]["Database"]["table"]["keyfields"]["baseline_only"]["values"] = [1]
        with patch.object(ExperimenterBuilder, "_load_yaml", return_value=grid):
            with self.assertRaisesRegex(ValueError, "pruning keyfields"):
                ExperimenterBuilder().build_effective_pyexperimenter_config(app, "unused.yml")

    def test_pruning_grid_remains_available_when_baseline_is_disabled(self):
        app = AppConfigLoader.load(str(ROOT / "config/config.yml"))
        app.run.baseline_only = False
        app.start.mode = "tabarena"
        with patch.object(ExperimenterBuilder, "_inject_tabarena_task_ids", return_value="pruning.yml"):
            self.assertEqual(
                ExperimenterBuilder().build_effective_pyexperimenter_config(
                    app, str(ROOT / "config/tabpfn_pruning.yml")
                ),
                "pruning.yml",
            )


if __name__ == "__main__":
    unittest.main()
