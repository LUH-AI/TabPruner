import importlib.util
from pathlib import Path
import unittest

import pandas as pd

spec = importlib.util.spec_from_file_location('cluster_baselines',
    Path(__file__).parents[1] / 'analysis/notebooks/cluster_baselines.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def baseline(machine, identifier, quality, time):
    return dict(ID=identifier, context='TabPFN2_6', openml_task_id=1, seed=1,
                outer_fold=3, runner_outer_fold=0, machine=machine,
                status='done', final_skipped=0, final_metric_cl='area_under_roc_curve',
                final_metric_reg=None, final_Q_test=quality, final_infer_time_test_s=time)


class ClusterBaselineTests(unittest.TestCase):
    def frames(self):
        return {'LUIS': pd.DataFrame([baseline('ai-n001', 1, .8, 10.)]),
                'PC2': pd.DataFrame([baseline('gpu1001', 1, .9, 2.)])}

    def test_same_task_seed_and_ids_still_use_their_own_cluster(self):
        baselines, _ = module.prepare_baselines(self.frames())
        runs = pd.DataFrame([baseline('ai-n002', 10, .7, 5.), baseline('gpu1002', 11, .7, 1.)])
        result = module.pair_runs(runs, baselines)
        self.assertEqual(result.reference_time.tolist(), [10., 2.])
        self.assertEqual(result.reference_quality.tolist(), [.8, .9])
        self.assertTrue(result.cluster.eq(result.baseline_cluster).all())

    def test_missing_pc2_baseline_never_falls_back_to_luis(self):
        frames = self.frames(); frames['PC2'].loc[0, 'seed'] = 2
        baselines, _ = module.prepare_baselines(frames)
        runs = pd.DataFrame([baseline('gpu1002', 10, .7, 1.)])
        result = module.pair_runs(runs, baselines)
        self.assertEqual(result.baseline_pair_status.iloc[0], 'missing_measured_baseline')
        self.assertTrue(pd.isna(result.reference_time.iloc[0]))

    def test_fold_is_required_and_metrics_must_match(self):
        baselines, _ = module.prepare_baselines(self.frames())
        r1 = baseline('gpu1002', 10, .7, 1.); r1['runner_outer_fold'] = 1
        r2 = baseline('ai-n001', 11, .7, 1.); r2['final_metric_cl'] = 'log_loss'
        result = module.pair_runs(pd.DataFrame([r1, r2]), baselines)
        self.assertEqual(result.baseline_pair_status.tolist(), ['missing_measured_baseline', 'metric_mismatch'])

    def test_foreign_hosts_and_duplicate_baselines_are_rejected(self):
        f = self.frames(); f['LUIS'].loc[0, 'machine'] = 'gpu1001'
        with self.assertRaises(ValueError): module.prepare_baselines(f)
        f = self.frames(); f['LUIS'] = pd.concat([f['LUIS'], f['LUIS']])
        with self.assertRaises(ValueError): module.prepare_baselines(f)

    def test_actual_ratios_use_standalone_baseline_not_pruning_base(self):
        baselines, _ = module.prepare_baselines(self.frames())
        run = baseline('gpu1002', 10, .7, 1.)
        run.update(qt_pct=1, iterator='fixed', prepruner='TBP')
        steps = pd.DataFrame([
            dict(experiment_id=10, step=0, kind='BASE', weights_prunable_active=100, Q_test=.85, t_infer_test=3.),
            dict(experiment_id=10, step=1, kind='UP', weights_prunable_active=50, Q_test=.81, t_infer_test=1.),
        ])
        _, measured = module.reference_measurements(pd.DataFrame([run]), steps, baselines)
        end = measured.loc[measured.step.eq(1)].iloc[0]
        self.assertAlmostEqual(end.quality_loss_pct, 10.)
        self.assertAlmostEqual(end.time_ratio, .5)
        self.assertAlmostEqual(end.sparsity, .5)


if __name__ == '__main__': unittest.main()
