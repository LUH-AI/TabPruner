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
    def test_suite_grid_has_no_pruning_matrix(self):
        app = AppConfigLoader.load(str(ROOT / "config/config.yml"))
        app.run.baseline_only = True
        self.assertEqual(app.start.mode, "tabarena")
        self.assertEqual(app.start.tabarena_suite_id, 457)
        task_ids = list(range(51))
        with patch("experimenter_builder.OpenMLTaskBuilder.get_task_ids_from_suite",
                   return_value=task_ids) as get_tasks:
            path = ExperimenterBuilder().build_effective_pyexperimenter_config(
                app, str(ROOT / "config/tabpfn_baselines.yml")
            )
        try:
            fields = yaml.safe_load(Path(path).read_text(encoding="utf-8"))[
                "PY_EXPERIMENTER"]["Database"]["table"]["keyfields"]
            get_tasks.assert_called_once_with(457)
            self.assertEqual(fields["openml_task_id"]["values"], task_ids)
            self.assertEqual(fields["context"]["values"],
                             ["TabPFN2_5", "TabPFN2_6", "TabPFN3_5", "TabICLv2"])
            self.assertEqual(fields["seed"]["values"], list(range(10)))
            self.assertEqual(fields["runner_outer_fold"]["values"], [0, 1, 2])
            self.assertEqual(math.prod(len(v["values"]) for v in fields.values()), 6120)
            for field in fields.values():
                self.assertEqual(len(field["values"]), len(set(field["values"])))
        finally:
            os.remove(path)

    def test_baseline_rejects_pruning_grid_before_creating_experiments(self):
        app = AppConfigLoader.load(str(ROOT / "config/config.yml"))
        app.run.baseline_only = True
        with self.assertRaisesRegex(ValueError, "pruning keyfields"):
            ExperimenterBuilder().build_effective_pyexperimenter_config(
                app, str(ROOT / "config/tabpfn_pruning.yml")
            )

    def test_row_baseline_flag_also_rejects_pruning_grid(self):
        app = AppConfigLoader.load(str(ROOT / "config/config.yml"))
        app.run.baseline_only = False
        grid = yaml.safe_load((ROOT / "config/tabpfn_pruning.yml").read_text(encoding="utf-8"))
        grid["PY_EXPERIMENTER"]["Database"]["table"]["keyfields"]["baseline_only"] = {"type": "INT", "values": [1]}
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
