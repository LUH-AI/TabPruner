"""Cross-model Pareto comparison using independent, cluster-matched baselines."""
from pathlib import Path

import numpy as np
import pandas as pd

from cluster_baselines import HIGHER, LOWER, prepare_baselines, pair_runs

FOLD_KEYS = ['cluster', 'openml_task_id', 'seed', 'outer_fold', 'runner_outer_fold']


def load_pareto_runs(read_query, run_table, step_table):
    """Accept measured final endpoints even if the steps export is absent."""
    return read_query(f'''SELECT r.* FROM {run_table} r
        WHERE (r.final_skipped IS NULL OR r.final_skipped != 1)
        AND (EXISTS (SELECT 1 FROM {step_table} ps WHERE ps.experiment_id = r.ID)
             OR (r.status = 'done' AND r.final_Q_test IS NOT NULL
                 AND r.final_infer_time_test_s > 0))''')


def frontier(frame):
    """Maximize speedup and minimize loss; retain ties, reject dominated points."""
    return frame.loc[[not ((frame.speedup.ge(row.speedup)
                            & frame.quality_loss_pct.le(row.quality_loss_pct))
                           & (frame.speedup.gt(row.speedup)
                              | frame.quality_loss_pct.lt(row.quality_loss_pct))).any()
                      for _, row in frame.iterrows()]]


def pareto_measurements(runs, steps, frames, seed=0, reference='TabPFN2_6', per_model=False):
    baselines, coverage = prepare_baselines(frames)
    baselines = baselines.loc[baselines.seed.eq(seed)].copy()
    r = runs.loc[pd.to_numeric(runs.seed, errors='coerce').eq(seed)].copy()
    r = r.loc[pd.to_numeric(r.final_skipped, errors='coerce').fillna(0).ne(1)]
    paired = pair_runs(r, baselines)
    s = steps.loc[steps.experiment_id.isin(r.ID),
                  ['experiment_id', 'step', 'kind', 'Q_test', 't_infer_test']].copy()
    for col in ['step', 'Q_test', 't_infer_test']:
        s[col] = pd.to_numeric(s[col], errors='coerce')
    # BASE snapshots are never endpoints or references for this comparison.
    s = s.loc[~s.kind.astype(str).str.upper().str.strip().eq('BASE')]
    last = s.loc[s.step.eq(s.groupby('experiment_id').step.transform('max'))]
    last = last.loc[~last.experiment_id.duplicated(keep=False)]
    paired = paired.merge(last[['experiment_id', 'Q_test', 't_infer_test']],
                          left_on='ID', right_on='experiment_id', how='left', validate='one_to_one')
    for col in ['final_Q_test', 'final_infer_time_test_s']:
        paired[col] = pd.to_numeric(paired[col], errors='coerce')
    final = (paired.status.eq('done') & np.isfinite(paired.final_Q_test)
             & np.isfinite(paired.final_infer_time_test_s) & paired.final_infer_time_test_s.gt(0))
    paired['end_quality'] = paired.final_Q_test.where(final, paired.Q_test)
    paired['end_time'] = paired.final_infer_time_test_s.where(final, paired.t_infer_test)
    paired['end_source'] = np.where(final, 'final', 'last_step')
    fixed = (paired.iterator.fillna('').str.lower().str.contains('fixed')
             | paired.pruners.fillna('').str.contains('_EXE_FIXED_', regex=False))
    paired['configuration'] = ('QT=' + paired.qt_pct.map(lambda v: f'{float(v):g}%')
                               + np.where(fixed, ' | fixed', ' | search')
                               + np.where(paired.prepruner.fillna('').str.upper().eq('TBP'),
                                          ' | +TBP', ' | -TBP'))
    paired['candidate'] = paired.context + ' | ' + paired.configuration
    paired['candidate_type'] = 'pruned'
    valid = (paired.baseline_pair_status.eq('matched') & paired.end_time.gt(0)
             & np.isfinite(paired[['end_quality', 'end_time']]).all(axis=1))
    endpoints = paired.loc[valid].copy()
    if per_model:
        # Each model uses its own independent baseline. Keep all usable tasks per
        # configuration; no intersection across models or configurations.
        endpoints['speedup'] = endpoints.reference_time / endpoints.end_time
        endpoints['quality_loss_pct'] = (100 * (endpoints.end_quality - endpoints.reference_quality)
                                         / endpoints.reference_quality.abs()
                                         * np.where(endpoints.metric.isin(HIGHER), -1, 1))
        support = endpoints.groupby(['context', 'configuration'], as_index=False).agg(
            n_tasks=('openml_task_id', 'nunique'), n_runs=('ID', 'size'))
        return endpoints, paired, support, coverage
    b = baselines.copy()
    b['candidate'] = b.context + ' | unpruned'
    b['configuration'] = 'unpruned'
    b['candidate_type'] = 'baseline'
    b['end_quality'] = b.reference_quality
    b['end_time'] = b.reference_time
    b['metric'] = b.baseline_metric
    b['end_source'] = 'baseline_table'
    b['baseline_cluster'] = b.cluster
    candidates = pd.concat([endpoints, b], ignore_index=True)
    ref = baselines.loc[baselines.context.eq(reference),
                        FOLD_KEYS + ['baseline_metric', 'reference_quality', 'reference_time', 'baseline_id']]
    ref = ref.rename(columns={'baseline_metric': 'normalization_metric',
                              'reference_quality': 'normalization_quality',
                              'reference_time': 'normalization_time', 'baseline_id': 'normalization_baseline_id'})
    candidates = candidates.merge(ref, on=FOLD_KEYS, how='left', validate='many_to_one')
    ok = (candidates.metric.eq(candidates.normalization_metric)
          & candidates.normalization_quality.abs().gt(0) & candidates.normalization_time.gt(0))
    candidates = candidates.loc[ok].copy()
    candidates['speedup'] = candidates.normalization_time / candidates.end_time
    candidates['quality_loss_pct'] = (100 * (candidates.end_quality - candidates.normalization_quality)
                                      / candidates.normalization_quality.abs()
                                      * np.where(candidates.metric.isin(HIGHER), -1, 1))
    candidates = candidates.loc[candidates.metric.isin(HIGHER | LOWER)]
    matched, support = [], []
    # Every displayed candidate has exactly the same task/fold support per cluster.
    for cluster, f in candidates.groupby('cluster'):
        expected = set(baselines.loc[baselines.cluster.eq(cluster), 'context'] + ' | unpruned')
        expected.update(paired.loc[paired.cluster.eq(cluster), 'candidate'])
        sets = [set(map(tuple, f.loc[f.candidate.eq(name), FOLD_KEYS].to_numpy())) for name in expected]
        common = set.intersection(*sets)
        if not common:
            raise ValueError(f'{cluster}: no common task/fold support across baseline and pruning candidates')
        selected = f.loc[[tuple(row) in common for row in f[FOLD_KEYS].to_numpy()]].copy()
        matched.append(selected)
        support.append(dict(cluster=cluster, candidates=len(expected), matched_folds=len(common),
                            matched_tasks=selected.openml_task_id.nunique(),
                            reference_tasks=ref.loc[ref.cluster.eq(cluster), 'openml_task_id'].nunique()))
    return pd.concat(matched, ignore_index=True), paired, pd.DataFrame(support), coverage


def baseline_pareto(runs, steps, frames, directory='plots/diagram_base_pruning_pareto', seed=0,
                    reference='TabPFN2_6'):
    import matplotlib.pyplot as plt
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    pairs, audit, support, coverage = pareto_measurements(runs, steps, frames, seed, reference)
    groups = ['cluster', 'context', 'candidate', 'configuration', 'candidate_type']
    folds = pairs.groupby(groups + FOLD_KEYS[1:], as_index=False)[['speedup', 'quality_loss_pct']].median()
    tasks = folds.groupby(groups + ['openml_task_id'], as_index=False)[['speedup', 'quality_loss_pct']].median()
    summary = tasks.groupby(groups, as_index=False).agg(
        speedup=('speedup', 'median'), quality_loss_pct=('quality_loss_pct', 'median'),
        n_tasks=('openml_task_id', 'nunique'))
    summary['pareto'] = False
    model_order = sorted(summary.context.unique())
    colors = dict(zip(model_order, plt.get_cmap('tab10').colors))
    for cluster, f in summary.groupby('cluster'):
        front = frontier(f).sort_values('speedup')
        summary.loc[front.index, 'pareto'] = True
        with plt.rc_context({'font.size': 12}):
            fig, ax = plt.subplots(figsize=(13, 8), constrained_layout=True)
            for model, d in f.groupby('context'):
                for baseline, marker in [(True, '*'), (False, 'o')]:
                    points = d.loc[d.candidate_type.eq('baseline').eq(baseline)]
                    if points.empty:
                        continue
                    ax.scatter(points.speedup, points.quality_loss_pct, color=colors[model],
                               marker=marker, s=150 if baseline else 45,
                               label=f'{model} | {"unpruned" if baseline else "pruned"}', zorder=4)
            ax.plot(front.speedup, front.quality_loss_pct, 'k--', linewidth=1.2, label='Pareto frontier')
            # Numeric labels link every point to the CSV and the legend beside the plot.
            descriptions = []
            for number, (_, row) in enumerate(f.iterrows(), 1):
                ax.annotate(str(number), (row.speedup, row.quality_loss_pct), xytext=(4, 4),
                            textcoords='offset points', fontsize=8)
                descriptions.append(f'{number}: {row.candidate}')
            ax.axvline(1, color='.8', lw=1); ax.axhline(0, color='.8', lw=1)
            ax.set(xlabel=f'Speedup vs. unpruned {reference} (same cluster)',
                   ylabel=f'Relative test-quality loss vs. unpruned {reference} (%)',
                   title=f'{cluster} | Baseline models and pruning | Seed {seed}\n'
                         f'Shared comparison subset: {int(f.n_tasks.iloc[0])}/'
                         f'{int(support.loc[support.cluster.eq(cluster), "reference_tasks"].iloc[0])} tasks')
            ax.grid(alpha=.15)
            ax.legend(fontsize=8, loc='best')
            # Keep the configuration key readable without squeezing the plot itself.
            fig.text(1.01, .98, '\n'.join(descriptions), va='top', fontsize=8,
                     transform=fig.transFigure)
            for extension in ['png', 'pdf']:
                fig.savefig(out / f'baseline_pareto_{cluster}.{extension}', dpi=180, bbox_inches='tight')
            plt.close(fig)
    pairs.to_csv(out / 'baseline_pareto_pairs.csv', index=False)
    audit.to_csv(out / 'baseline_pareto_pairing_audit.csv', index=False)
    support.to_csv(out / 'baseline_pareto_support.csv', index=False)
    coverage.to_csv(out / 'baseline_pareto_source_coverage.csv', index=False)
    summary.to_csv(out / 'baseline_pareto_summary.csv', index=False)
    print(support.to_string(index=False))
    print('Saved standalone-baseline Pareto comparison:', out.resolve())
    return summary


def per_model_pareto(runs, steps, frames, directory='plots/diagram_base_pruning_pareto', seed=0):
    """Paper panels: each model's pruning endpoints vs. its own baseline table."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    pairs, audit, support, coverage = pareto_measurements(runs, steps, frames, seed, per_model=True)
    if pairs.empty:
        raise ValueError('No usable pruning endpoints with a matching standalone baseline')
    pairs['method'] = pairs.configuration.str.replace('QT=', 'QT ', regex=False)
    fold_keys = ['context', 'method'] + FOLD_KEYS
    folds = pairs.groupby(fold_keys, as_index=False)[['speedup', 'quality_loss_pct']].median()
    tasks = folds.groupby(['context', 'method', 'openml_task_id'], as_index=False)[
        ['speedup', 'quality_loss_pct']].median()
    summary = tasks.groupby(['context', 'method'], as_index=False).agg(
        speedup=('speedup', 'median'), quality_loss_pct=('quality_loss_pct', 'median'),
        n_tasks=('openml_task_id', 'nunique'))
    summary['pareto'] = False
    front_records = []
    x_min, x_max = min(1., summary.speedup.min()), max(1., summary.speedup.max())
    y_min, y_max = min(0., summary.quality_loss_pct.min()), max(0., summary.quality_loss_pct.max())
    x_pad, y_pad = max(.1, (x_max-x_min)*.12), max(.2, (y_max-y_min)*.12)
    for model, group in summary.groupby('context'):
        panel = pd.concat([group, pd.DataFrame([dict(
            context=model, method='BASE', speedup=1., quality_loss_pct=0.)])], ignore_index=True)
        front = frontier(panel).sort_values('speedup')
        front['pareto'] = True
        summary.loc[group.index, 'pareto'] = group.method.isin(front.method)
        front_records.append(front)
        with plt.rc_context({'font.size': 18}):
            fig, ax = plt.subplots(figsize=(12, 9.5))
            fig.subplots_adjust(left=.12, right=.61, bottom=.16, top=.90)
            ax.axvline(1, color='.75', lw=1); ax.axhline(0, color='.75', lw=1)
            ax.scatter(group.speedup, group.quality_loss_pct, color='tab:blue', edgecolor='black', s=70, zorder=4)
            ax.scatter([1], [0], color='black', marker='*', s=160, zorder=5)
            ax.plot(front.speedup, front.quality_loss_pct, 'k--', lw=1.5, zorder=3)
            labelled = group.sort_values(['quality_loss_pct', 'speedup'])
            for label_y, (_, row) in zip(np.linspace(.06, .94, len(labelled)), labelled.iterrows()):
                ax.annotate(row.method, xy=(row.speedup, row.quality_loss_pct),
                            xytext=(1.04, label_y), textcoords='axes fraction', va='center', fontsize=18,
                            arrowprops=dict(arrowstyle='-', color='.6', lw=.7), annotation_clip=False)
            ax.set(xlabel='Speedup vs. BASE (x)', ylabel='Relative quality loss (%)',
                   title=model, xlim=(max(0, x_min-x_pad), x_max+x_pad),
                   ylim=(y_min-y_pad, y_max+y_pad))
            ax.title.set_size(22); ax.xaxis.label.set_size(22); ax.yaxis.label.set_size(22)
            ax.tick_params(labelsize=18); ax.grid(alpha=.18); ax.set_axisbelow(True)
            for spine in ['top', 'right']:
                ax.spines[spine].set_visible(False)
            fig.legend(handles=[
                Line2D([], [], marker='*', color='black', linestyle='none', markersize=11,
                       label='BASE (baseline table)'),
                Line2D([], [], marker='o', color='tab:blue', linestyle='none', label='Pruned'),
                Line2D([], [], color='black', linestyle='--', label='Pareto')],
                loc='lower center', ncol=3, frameon=False, fontsize=16)
            for extension in ['png', 'pdf']:
                fig.savefig(out / f'base_pruning_pareto_{model}.{extension}', dpi=300, bbox_inches='tight')
            plt.show()
            plt.close(fig)
    pairs.to_csv(out / 'base_pruning_pairs.csv', index=False)
    summary.to_csv(out / 'base_pruning_pareto.csv', index=False)
    pd.concat(front_records, ignore_index=True).to_csv(out / 'base_pruning_frontiers.csv', index=False)
    audit.to_csv(out / 'per_model_baseline_pairing_audit.csv', index=False)
    support.to_csv(out / 'per_model_task_coverage.csv', index=False)
    coverage.to_csv(out / 'per_model_baseline_source_coverage.csv', index=False)
    print('Per-model Pareto panels use standalone baseline tables:', out.resolve())
    return summary
