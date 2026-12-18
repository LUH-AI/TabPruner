"""Cluster-specific plots and explicit pairing with measured standalone baselines."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIR_KEYS = ['cluster', 'context', 'openml_task_id', 'seed', 'outer_fold', 'runner_outer_fold']
HIGHER = {'area_under_roc_curve', 'roc_auc', 'accuracy', 'predictive_accuracy', 'f1', 'f_measure'}
LOWER = {'log_loss', 'root_mean_squared_error', 'mean_squared_error', 'mean_absolute_error'}
BASELINE_TABLES = {'LUIS': 'tabpfn_baselines', 'PC2': 'tabpfn_baselines_pc2_clean'}


def clusters(machines):
    names = machines.fillna('').astype(str).str.strip().str.lower()
    return pd.Series(np.select([names.str.startswith('ai-n'), names.str.startswith('gpu')],
                               ['LUIS', 'PC2'], default='Unknown'), index=machines.index)


def prepare_baselines(frames):
    selected, coverage = [], []
    for cluster, frame in frames.items():
        f = frame.copy()
        f['cluster'] = clusters(f.machine)
        if not f.cluster.eq(cluster).all():
            raise ValueError(f'{cluster} baseline table contains unrecognized or foreign machines')
        if f.duplicated(PAIR_KEYS).any():
            raise ValueError(f'{cluster} baseline identities are not unique')
        f['metric'] = f.final_metric_cl.combine_first(f.final_metric_reg).str.strip().str.lower()
        for col in ['final_Q_test', 'final_infer_time_test_s']:
            f[col] = pd.to_numeric(f[col], errors='coerce')
        valid = (f.status.eq('done') & pd.to_numeric(f.final_skipped, errors='coerce').eq(0)
                 & f.metric.isin(HIGHER | LOWER) & f.final_Q_test.abs().gt(0)
                 & f.final_infer_time_test_s.gt(0)
                 & np.isfinite(f[['final_Q_test', 'final_infer_time_test_s']]).all(axis=1))
        coverage.append(dict(cluster=cluster, source_table=BASELINE_TABLES[cluster],
                             total=len(f), measured=int(valid.sum()), excluded=int((~valid).sum())))
        f = f.loc[valid, PAIR_KEYS + ['ID', 'machine', 'metric', 'final_Q_test', 'final_infer_time_test_s']]
        selected.append(f.rename(columns={'ID': 'baseline_id', 'machine': 'baseline_machine',
                        'metric': 'baseline_metric', 'final_Q_test': 'reference_quality',
                        'final_infer_time_test_s': 'reference_time'}))
    return pd.concat(selected, ignore_index=True), pd.DataFrame(coverage)


def pair_runs(runs, baselines):
    r = runs.copy()
    r['cluster'] = clusters(r.machine)
    r['metric'] = r.final_metric_cl.combine_first(r.final_metric_reg).str.strip().str.lower()
    r = r.merge(baselines, on=PAIR_KEYS, how='left', validate='many_to_one', indicator=True)
    r['baseline_pair_status'] = np.select(
        [r.cluster.eq('Unknown'), r._merge.ne('both'), r.metric.ne(r.baseline_metric)],
        ['unknown_pruning_cluster', 'missing_measured_baseline', 'metric_mismatch'], default='matched')
    r['baseline_cluster'] = r.baseline_machine.map(lambda m: clusters(pd.Series([m])).iloc[0])
    matched = r.baseline_pair_status.eq('matched')
    assert r.loc[matched, 'cluster'].eq(r.loc[matched, 'baseline_cluster']).all()
    return r.drop(columns='_merge')


def reference_measurements(runs, steps, baselines):
    paired = pair_runs(runs, baselines)
    s = steps[['experiment_id', 'step', 'kind', 'weights_prunable_active', 'Q_test', 't_infer_test']].copy()
    for col in ['step', 'weights_prunable_active', 'Q_test', 't_infer_test']:
        s[col] = pd.to_numeric(s[col], errors='coerce')
    base = s.loc[s.kind.astype(str).str.strip().str.upper().eq('BASE'),
                 ['experiment_id', 'weights_prunable_active']]
    if base.experiment_id.duplicated().any():
        raise ValueError('Ambiguous within-run BASE weight counts')
    base = base.rename(columns={'weights_prunable_active': 'reference_prunable_weights'})
    s = s.merge(base, on='experiment_id', validate='many_to_one')
    s = s.merge(paired.loc[paired.baseline_pair_status.eq('matched')],
                left_on='experiment_id', right_on='ID', suffixes=('', '_run'), validate='many_to_one')
    s['sparsity'] = 1 - s.weights_prunable_active / s.reference_prunable_weights
    s['quality_loss_pct'] = 100 * (s.Q_test - s.reference_quality) / s.reference_quality.abs()
    s.loc[s.metric.isin(HIGHER), 'quality_loss_pct'] *= -1
    s['time_ratio'] = s.t_infer_test / s.reference_time
    s['speedup'] = s.reference_time / s.t_infer_test
    s = s.replace([np.inf, -np.inf], np.nan)
    s = s.loc[s.sparsity.between(0, 1) & s.t_infer_test.gt(0)].dropna(
        subset=['quality_loss_pct', 'time_ratio', 'speedup']).copy()
    s['tbp'] = s.prepruner.astype(str).str.upper().str.strip().eq('TBP')
    s['method'] = ('QT=' + s.qt_pct.astype(float).map(lambda q: f'{q:g}%') + ' | '
                   + s.iterator.astype(str) + s.tbp.map({True: ' | with TBP', False: ' | without TBP'}))
    s['bin'] = np.minimum((s.sparsity * 10).astype(int), 9)
    return paired, s


def _task_summary(frame, keys, metrics):
    """Average folds per seed, then seeds per task; median/IQR across tasks."""
    seed = frame.groupby(keys + ['openml_task_id', 'seed'], dropna=False)[metrics].mean()
    task = seed.groupby(level=list(range(len(keys) + 1)))[metrics].mean().reset_index()
    records = []
    for key, f in task.groupby(keys, observed=True):
        values = key if isinstance(key, tuple) else (key,)
        for metric in metrics:
            v = f[metric].dropna()
            records.append(dict(zip(keys, values), metric=metric, median=v.median(),
                                q25=v.quantile(.25), q75=v.quantile(.75), n_tasks=len(v)))
    return pd.DataFrame(records)


def standalone_reports(runs, steps, frames, directory):
    import matplotlib.pyplot as plt
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    baselines, coverage = prepare_baselines(frames)
    paired, s = reference_measurements(runs, steps, baselines)
    coverage.to_csv(out / 'baseline_source_coverage.csv', index=False)
    paired[['ID'] + PAIR_KEYS + ['machine', 'baseline_id', 'baseline_machine', 'baseline_cluster',
                                'baseline_pair_status']].to_csv(out / 'baseline_pairing.csv', index=False)
    paired.groupby(['cluster', 'context', 'baseline_pair_status']).size().rename('n_runs').to_csv(out / 'pairing_coverage.csv')
    # Each run/bin contributes a single median before task aggregation.
    group = ['cluster', 'context', 'method', 'bin']
    run_bins = s.groupby(group + ['experiment_id', 'openml_task_id', 'seed'], as_index=False)[
        ['quality_loss_pct', 'time_ratio']].median()
    curves = _task_summary(run_bins, group, ['quality_loss_pct', 'time_ratio'])
    curves.to_csv(out / 'standalone_baseline_curves.csv', index=False)
    s[['experiment_id', 'step'] + PAIR_KEYS + ['baseline_id', 'baseline_cluster', 'sparsity',
        'quality_loss_pct', 'time_ratio']].to_csv(out / 'standalone_step_pairs.csv', index=False)
    # Explicit BASE/end comparison: finals for completed runs, last recorded step otherwise.
    ends = s.sort_values('step').drop_duplicates('experiment_id', keep='last').copy()
    use_final = ends.status.eq('done') & ends.final_Q_test.notna() & ends.final_infer_time_test_s.gt(0)
    ends.loc[use_final, 'Q_test'] = ends.loc[use_final, 'final_Q_test']
    ends.loc[use_final, 't_infer_test'] = ends.loc[use_final, 'final_infer_time_test_s']
    ends['quality_loss_pct'] = 100 * (ends.Q_test - ends.reference_quality) / ends.reference_quality.abs()
    ends.loc[ends.metric.isin(HIGHER), 'quality_loss_pct'] *= -1
    ends['speedup'] = ends.reference_time / ends.t_infer_test
    ends['end_source'] = np.where(use_final, 'final', 'last_step')
    ends[['experiment_id'] + PAIR_KEYS + ['baseline_id', 'baseline_cluster', 'end_source',
         'speedup', 'quality_loss_pct']].to_csv(out / 'standalone_end_pairs.csv', index=False)
    # Equal task/fold support across available methods within a model/cluster.
    matched_ends = []
    end_keys = ['openml_task_id', 'seed', 'outer_fold', 'runner_outer_fold']
    for _, f in ends.groupby(['cluster', 'context']):
        supports = [set(map(tuple, d[end_keys].to_numpy())) for _, d in f.groupby('method')]
        common = set.intersection(*supports)
        matched_ends.append(f.loc[[tuple(x) in common for x in f[end_keys].to_numpy()]])
    matched_ends = pd.concat(matched_ends, ignore_index=True)
    end_summary = _task_summary(matched_ends, ['cluster', 'context', 'method'], ['speedup', 'quality_loss_pct'])
    end_summary.to_csv(out / 'standalone_tradeoff_summary.csv', index=False)
    for (cluster, model), f in curves.groupby(['cluster', 'context']):
        folder = out / cluster
        folder.mkdir(exist_ok=True)
        with plt.rc_context({'font.size': 12}):
            fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
            for ax, metric in zip(axes, ['quality_loss_pct', 'time_ratio']):
                for method, d in f.loc[f.metric.eq(metric)].groupby('method'):
                    d = d.set_index('bin').reindex(range(10))
                    x = (np.arange(10) + .5) * 100 / 10
                    line = ax.plot(x, d['median'], marker='o', ms=3, label=method)[0]
                    ax.fill_between(x, d.q25, d.q75, color=line.get_color(), alpha=.1)
                ax.axhline(0 if metric == 'quality_loss_pct' else 1, color='grey', ls=':')
                ax.set_ylabel('Relative test-quality loss (%)' if metric == 'quality_loss_pct' else 'Inference time / baseline')
                ax.grid(alpha=.2)
            axes[-1].set_xlabel('Prunable-weight sparsity (%)')
            axes[0].legend(fontsize=9, ncol=2)
            fig.suptitle(f'{model} | {cluster} runs vs. {cluster} standalone baselines')
            fig.savefig(folder / f'standalone_baseline_{model}.png', dpi=180)
            plt.close(fig)
            e = end_summary.loc[end_summary.cluster.eq(cluster) & end_summary.context.eq(model)]
            wide = e.pivot(index='method', columns='metric', values='median')
            fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
            for method, row in wide.iterrows():
                ax.scatter(row.speedup, row.quality_loss_pct, label=method, s=55)
            ax.scatter(1, 0, marker='*', color='black', s=130, label=f'{cluster} standalone baseline')
            ax.axvline(1, color='grey', ls=':'); ax.axhline(0, color='grey', ls=':')
            ax.set(xlabel='Speedup vs. standalone baseline', ylabel='Relative test-quality loss (%)',
                   title=f'{model} | {cluster} | matched task/seed/fold support')
            ax.legend(fontsize=9); ax.grid(alpha=.2)
            fig.savefig(folder / f'standalone_tradeoff_{model}.png', dpi=180)
            plt.close(fig)
    return paired, curves, end_summary


def refresh_cluster_figures(notebook_path, runs, steps, task_info, directory='plots/by_cluster', baseline_frames=None,
                            pareto_runs=None):
    """Execute existing definitions independently per cluster, preserving original math."""
    import matplotlib.pyplot as plt
    from contextlib import redirect_stdout
    from tabpfn_comparison import MODEL_CONTEXTS, common_qt_models
    nb = json.loads(Path(notebook_path).read_text(encoding='utf-8'))
    cell_ids = [10, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39]
    origin = clusters(runs.machine)
    if origin.eq('Unknown').any():
        raise ValueError('Unknown pruning host: assign its cluster before plotting')
    report = []
    for cluster in ['LUIS', 'PC2']:
        r = runs.loc[origin.eq(cluster)].copy()
        d = steps.loc[steps.experiment_id.isin(r.ID)].copy()
        env = dict(df_runs=r, df_all=d, df_all_fixed=d.copy(), openml_task_info=task_info.copy(),
                   RUN_ID=None, MODEL_CONTEXTS=[m for m in MODEL_CONTEXTS if r.context.eq(m).any()],
                   common_qt_models=common_qt_models)
        if baseline_frames is not None:
            env['pareto_baseline_frames'] = {cluster: baseline_frames[cluster]}
        pareto_input = runs if pareto_runs is None else pareto_runs
        env['df_pareto_runs'] = pareto_input.loc[clusters(pareto_input.machine).eq(cluster)].copy()
        for index in cell_ids:
            code = ''.join(nb['cells'][index]['source']).replace('plots/', f'{directory}/{cluster}/')
            # Exports are cluster-specific; titles also identify the cluster.
            original_show = plt.show
            original_savefig = plt.Figure.savefig
            def savefig(figure, *args, **kwargs):
                title = figure._suptitle
                if title is None:
                    figure.suptitle(cluster, fontsize=12)
                elif not title.get_text().startswith(cluster + ' |'):
                    title.set_text(cluster + ' | ' + title.get_text())
                return original_savefig(figure, *args, **kwargs)
            plt.show = lambda *args, **kwargs: None
            plt.Figure.savefig = savefig
            print(f'Recomputing {cluster}: notebook cell {index}', flush=True)
            try:
                log = Path(directory) / cluster / f'cell_{index}_output.txt'
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open('w', encoding='utf-8') as handle, redirect_stdout(handle):
                    exec(compile(code, f'notebook_cluster_{cluster}_cell_{index}', 'exec'), env)
            finally:
                plt.show = original_show
                plt.Figure.savefig = original_savefig
                plt.close('all')
            report.append(dict(cluster=cluster, notebook_cell=index, status='ok'))
    return pd.DataFrame(report)
