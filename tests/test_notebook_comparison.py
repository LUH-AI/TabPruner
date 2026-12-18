import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import unittest

spec = importlib.util.spec_from_file_location(
    "tabpfn_comparison", Path(__file__).parents[1] / "analysis/notebooks/tabpfn_comparison.py")
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def sample():
    runs, steps = [], []
    for task, metric, base, value in [(1, "area_under_roc_curve", .8, .792),
                                      (2, "root_mean_squared_error", 2., 2.02)]:
        for model in comparison.MODEL_CONTEXTS:
            for tbp in [False, True]:
                i = len(runs) + 1
                runs.append(dict(ID=i, context=model, seed=1, outer_fold=0,
                    openml_task_id=task, qt_pct=1, iterator="fixed", pruners="_EXE_FIXED_",
                    machine="gpu01", prepruner="TBP" if tbp else "None",
                    final_metric_cl=metric if task == 1 else None,
                    final_metric_reg=metric if task == 2 else None,
                    final_task_type="classification" if task == 1 else "regression",
                    status="running", final_Q_test=None))
                for step, q, active, time, mem in [(0, base, 100, 2., 1000), (1, value, 85, 1., 900)]:
                    steps.append(dict(experiment_id=i, step=step, kind="BASE" if step == 0 else "UP",
                        Q_test=q, weights_prunable=active, t_infer_test=time, memory_bytes_raw_fixed=mem))
    return pd.DataFrame(runs), pd.DataFrame(steps)


class NotebookComparisonTests(unittest.TestCase):
    def test_auc_and_loss_directions_and_cutoff_steps(self):
        r, s = sample()
        curves, support, _ = comparison.comparison_curves(r, s, min_tasks=2)
        q = curves.loc[(curves.metric == "Quality loss (%)") & (curves.bin == 1)]
        assert len(q) == 8
        np.testing.assert_allclose(q["median"], 1.)
        assert support.loc[support.bin == 1, "n_tasks"].eq(2).all()
        assert r.status.eq("running").all() and r.final_Q_test.isna().all()


    def test_missing_memory_removes_pair_for_all_models_only_for_memory(self):
        r, s = sample()
        s.loc[(s.experiment_id == 1) & (s.step == 1), "memory_bytes_raw_fixed"] = np.nan
        curves, support, _ = comparison.comparison_curves(r, s, min_tasks=1)
        b = support.loc[support.bin == 1].set_index("metric")
        assert b.loc["Raw memory / BASE", "n_tasks"] == 1
        assert b.loc["Quality loss (%)", "n_tasks"] == 2
        assert curves.loc[(curves.metric == "Raw memory / BASE") & (curves.bin == 1), "median"].eq(.9).all()


    def test_duplicate_configurations_are_not_selected_by_score(self):
        r, s = sample()
        r = pd.concat([r, r.iloc[[0]].assign(ID=999)], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            comparison.comparison_curves(r, s, min_tasks=1)


    def test_pooled_qt_model_composition_is_constant(self):
        frame = pd.DataFrame(dict(context=["TabPFN2_6", "TabPFN2_6", "TabPFN3_5"], qt_pct=[1, 5, 1]))
        assert set(comparison.common_qt_models(frame, [1, 5]).context) == {"TabPFN2_6"}


if __name__ == "__main__":
    unittest.main()
