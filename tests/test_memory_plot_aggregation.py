import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "memory_plot_utils", Path(__file__).parents[1] / "analysis/notebooks/memory_plot_utils.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class MemoryAggregationTests(unittest.TestCase):
    def test_original_curve_counts_steps_but_support_counts_unique_runs(self):
        data = pd.DataFrame({"experiment_id": [1, 1, 1, 2, 3],
                             "openml_id": [10, 10, 10, 10, 20],
                             "sparsity": [.85] * 5, "memory_ratio": [.2, .2, .2, .6, 1.]})
        summary = module.aggregate_memory_steps(data, np.linspace(0, 1, 11), [])
        self.assertEqual(summary.iloc[0].median_memory_ratio, .2)
        self.assertEqual(summary.iloc[0].n_samples, 5)
        self.assertEqual(summary.iloc[0].n_runs, 3)

    def test_repeating_steps_does_not_reweight_a_run(self):
        data = pd.DataFrame({"experiment_id": [1, 2, 3], "openml_id": [10, 10, 20],
                             "sparsity": [.15] * 3, "memory_ratio": [.2, .6, 1.]})
        bins = np.linspace(0, 1, 11)
        original = module.aggregate_memory_runs(data, bins, [])
        repeated = module.aggregate_memory_runs(
            pd.concat([data, pd.concat([data.iloc[[0]]] * 100)]), bins, [])
        self.assertEqual(original.iloc[0].median_memory_ratio, .6)
        for column in ["median_memory_ratio", "q25_memory_ratio", "q75_memory_ratio", "n_runs"]:
            self.assertEqual(original.iloc[0][column], repeated.iloc[0][column])
        self.assertEqual(repeated.iloc[0].n_samples, 103)

    def test_minimum_support_counts_runs_not_steps(self):
        data = pd.DataFrame({"experiment_id": [1] * 100, "openml_id": [10] * 100,
                             "sparsity": [.15] * 100, "memory_ratio": [.8] * 100})
        self.assertTrue(module.aggregate_memory_runs(data, np.linspace(0, 1, 11), [], min_runs=2).empty)

    def test_missing_bins_stay_missing_and_endpoints_are_included(self):
        bins = np.linspace(0, 1, 11)
        data = pd.DataFrame({"experiment_id": [1, 1], "openml_id": [10, 10],
                             "sparsity": [0., 1.], "memory_ratio": [1., .1]})
        summary = module.aggregate_memory_runs(data, bins, [])
        curve = module.memory_curve_with_gaps(summary, bins)
        self.assertEqual(curve.median_memory_ratio.notna().sum(), 2)
        self.assertEqual(curve.iloc[0].median_memory_ratio, 1.)
        self.assertEqual(curve.iloc[-1].median_memory_ratio, .1)
        self.assertTrue(curve.iloc[1:-1].median_memory_ratio.isna().all())


if __name__ == "__main__":
    unittest.main()
