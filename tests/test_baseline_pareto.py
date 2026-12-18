import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / 'analysis/notebooks'))
from baseline_pareto import frontier, pareto_measurements, load_pareto_runs


def sample():
    frames, runs, steps = {}, [], []
    for cluster, host, ref_time in [('LUIS', 'ai-n001', 8.), ('PC2', 'gpu01', 2.)]:
        rows = []
        for model, quality, time in [('TabPFN2_6', .8, ref_time), ('Other', .75, ref_time / 2)]:
            rows.append(dict(ID=len(rows) + 1, context=model, openml_task_id=1, seed=0,
                             outer_fold=0, runner_outer_fold=0, machine=host, status='done',
                             final_skipped=0, final_metric_cl='area_under_roc_curve',
                             final_metric_reg=None, final_Q_test=quality,
                             final_infer_time_test_s=time))
        frames[cluster] = pd.DataFrame(rows)
        run = rows[1].copy()
        run.update(ID=len(runs) + 100, final_Q_test=.72, final_infer_time_test_s=1.,
                   iterator='fixed', pruners='_EXE_FIXED_', prepruner='TBP', qt_pct=1)
        runs.append(run)
        # Deliberately unrelated BASE values: neither may affect the result.
        steps.append(dict(experiment_id=run['ID'], step=0, kind='BASE', Q_test=.1, t_infer_test=1000.))
    return pd.DataFrame(runs), pd.DataFrame(steps), frames


class BaselineParetoTests(unittest.TestCase):
    def test_per_model_mode_uses_own_model_baseline_not_common_reference(self):
        r, s, frames = sample()
        pairs, _, _, _ = pareto_measurements(r, s, frames, per_model=True)
        p = pairs.set_index('cluster')
        self.assertAlmostEqual(p.loc['LUIS', 'speedup'], 4.)
        self.assertAlmostEqual(p.loc['PC2', 'speedup'], 1.)
        self.assertTrue(p.quality_loss_pct.round(8).eq(4.).all())
        self.assertTrue(p.reference_quality.eq(.75).all())

    def test_per_model_mode_keeps_tasks_missing_in_other_configurations(self):
        r, s, frames = sample()
        extra = r.iloc[[0]].copy()
        extra['ID'] = 999
        extra['openml_task_id'] = 2
        extra['qt_pct'] = 5
        for key in frames:
            b = frames[key].iloc[[1]].copy()
            b['openml_task_id'] = 2
            frames[key] = pd.concat([frames[key], b], ignore_index=True)
        pairs, _, _, _ = pareto_measurements(pd.concat([r, extra]), s, frames, per_model=True)
        self.assertIn(999, set(pairs.ID))
        self.assertEqual(set(pairs.openml_task_id), {1, 2})

    def test_final_endpoint_without_any_steps_is_included(self):
        import sqlite3
        r, s, frames = sample()
        with sqlite3.connect(':memory:') as connection:
            r.to_sql('runs', connection, index=False)
            s.iloc[:0].to_sql('steps', connection, index=False)
            loaded = load_pareto_runs(lambda sql: pd.read_sql_query(sql, connection), 'runs', 'steps')
        pairs, _, _, _ = pareto_measurements(loaded, s.iloc[:0], frames)
        pruned = pairs.loc[pairs.candidate_type.eq('pruned')]
        self.assertEqual(len(pruned), 2)
        self.assertTrue(pruned.end_source.eq('final').all())

    def test_common_reference_is_table_measurement_from_own_cluster(self):
        r, s, frames = sample()
        pairs, audit, support, _ = pareto_measurements(r, s, frames)
        pruned = pairs.loc[pairs.candidate_type.eq('pruned')].set_index('cluster')
        self.assertAlmostEqual(pruned.loc['LUIS', 'speedup'], 8.)
        self.assertAlmostEqual(pruned.loc['PC2', 'speedup'], 2.)
        self.assertTrue((pruned.quality_loss_pct.round(8) == 10.).all())
        self.assertEqual(len(pairs.loc[pairs.candidate_type.eq('baseline')]), 4)
        self.assertTrue(pairs.cluster.eq(pairs.baseline_cluster).all())
        self.assertTrue(support.matched_tasks.eq(1).all())

    def test_loss_metric_and_last_nonbase_step(self):
        r, s, frames = sample()
        for frame in [r, *frames.values()]:
            frame['final_metric_cl'] = None
            frame['final_metric_reg'] = 'root_mean_squared_error'
            frame['final_Q_test'] = 2.
        r['status'] = 'running'
        extra = pd.DataFrame([dict(experiment_id=i, step=1, kind='UP', Q_test=2.2, t_infer_test=1.)
                              for i in r.ID])
        pairs, _, _, _ = pareto_measurements(r, pd.concat([s, extra]), frames)
        pruned = pairs.loc[pairs.candidate_type.eq('pruned')]
        self.assertTrue(pruned.quality_loss_pct.round(8).eq(10.).all())
        self.assertTrue(pruned.end_source.eq('last_step').all())

    def test_missing_pc2_model_baseline_never_uses_luis(self):
        r, s, frames = sample()
        frames['PC2'] = frames['PC2'].loc[frames['PC2'].context.eq('TabPFN2_6')]
        with self.assertRaisesRegex(ValueError, 'PC2: no common'):
            pareto_measurements(r, s, frames)

    def test_front_rejects_dominated_points_and_retains_ties(self):
        f = pd.DataFrame(dict(speedup=[1., 2., 2., 3., 1.], quality_loss_pct=[0., 1., 1., 2., 2.]))
        self.assertEqual(list(frontier(f).index), [0, 1, 2, 3])


if __name__ == '__main__':
    unittest.main()
