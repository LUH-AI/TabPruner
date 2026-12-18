"""Compact coverage panels, optionally projecting successful LUIS reruns.

Counts follow the planned grid. A valid final result or measured pruning step
is usable regardless of the stored execution status or a missing final entry.
"""
from itertools import product
from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LUIS_RERUN_IDS = (
    375, 528, 689, 690, 868, 1248, 1603, 1608, 5694, 5734,
    5878, 5879, 5880, 5882, 5883, 5916, 5917, 5919,
    6014, 6015, 6017, 6198, 6375, 7116, 7292, 7293,
)
MODELS = ['TabICLv2', 'TabPFN2_5', 'TabPFN2_6', 'TabPFN3_5']
LABELS = ['TabICLv2', 'TabPFN-2.5', 'TabPFN-2.6', 'TabPFN-3.5']
KEYS = ['context', 'openml_task_id', 'seed', 'runner_outer_fold',
        'qt_pct', 'iterator', 'tbp', 'cluster']


def missing_experiment_counts(database, task_info, assumed_success_ids=(), *, runs=None, steps=None):
    """Match planned configurations; original LUIS IDs never index merged rows."""
    tasks = task_info.copy()
    for col in ['n_samples', 'n_features']:
        tasks[col] = pd.to_numeric(tasks[col].astype(str).str.replace('.', '', regex=False))
    planned = []
    for _, task in tasks.iterrows():
        for model in MODELS:
            if model != 'TabPFN3_5' and task.n_samples > 100000:
                continue
            if task.n_features > (500 if model == 'TabICLv2' else 2000):
                continue
            if model in ['TabPFN2_5', 'TabPFN2_6'] and task.openml_task_id == 363691:
                continue
            seeds = range(10 if task.n_samples <= 2500 else 3)
            qts, strategies = ([1], ['fixed']) if model == 'TabPFN3_5' else ([1, 5], ['fixed', 'search'])
            for seed, fold, qt, iterator, tbp in product(seeds, range(3), qts, strategies, [False, True]):
                planned.append(dict(context=model, openml_task_id=task.openml_task_id,
                                    dataset=task['name'], seed=seed, runner_outer_fold=fold,
                                    qt_pct=qt, iterator=iterator, tbp=tbp,
                                    cluster='PC2' if model == 'TabPFN3_5' or seed > 0 else 'LUIS'))
    if (runs is None) != (steps is None):
        raise ValueError('Provide both run and step frames, or neither.')
    assumed = None
    if runs is None or assumed_success_ids:
        with sqlite3.connect(database) as conn:
            if runs is None:
                runs = pd.read_sql('SELECT * FROM tabpfn_pruning_final_correction', conn)
                steps = pd.read_sql('''SELECT experiment_id, COUNT(*) AS n_steps,
                SUM(CASE WHEN UPPER(TRIM(kind)) <> 'BASE' AND Q_test IS NOT NULL AND t_infer_test > 0
                         THEN 1 ELSE 0 END) AS measured_pruning_steps
                FROM tabpfn_pruning_final_correction__pipeline_steps GROUP BY experiment_id''', conn)
            if assumed_success_ids:
                placeholders = ','.join('?' for _ in assumed_success_ids)
                assumed = pd.read_sql(
                    'SELECT context, openml_task_id, seed, runner_outer_fold, qt_pct, iterator, prepruner '
                    f'FROM tabpfn_pruning WHERE ID IN ({placeholders})', conn, params=list(assumed_success_ids))
                if len(assumed) != len(set(assumed_success_ids)):
                    raise ValueError('Some original LUIS rerun IDs are absent from this snapshot.')
                assumed['tbp'] = assumed.prepruner.fillna('').str.upper().eq('TBP')
                assumed['cluster'] = 'LUIS'
    valid = ((runs.iterator.eq('fixed') & runs.pruners.eq('_EXE_FIXED_'))
             | (runs.iterator.eq('search') & runs.pruners.eq('sp-int,up-int')))
    runs = runs.loc[valid].copy()
    runs['tbp'] = runs.prepruner.fillna('').str.upper().eq('TBP')
    runs['cluster'] = np.where(runs.context.eq('TabPFN3_5') | runs.seed.gt(0), 'PC2', 'LUIS')
    runs = runs.merge(steps, left_on='ID', right_on='experiment_id', how='left')
    runs[['n_steps', 'measured_pruning_steps']] = runs[['n_steps', 'measured_pruning_steps']].fillna(0)
    quality = pd.to_numeric(runs.final_Q_test, errors='coerce')
    timing = pd.to_numeric(runs.final_infer_time_test_s, errors='coerce')
    runs['valid_final'] = np.isfinite(quality) & np.isfinite(timing) & timing.gt(0)
    runs['skipped'] = pd.to_numeric(runs.final_skipped, errors='coerce').eq(1)
    runs['rank'] = runs.valid_final.astype(int)*100 + runs.status.eq('done').astype(int)*10 + runs.measured_pruning_steps.gt(0).astype(int)
    selected = runs.sort_values(['rank', 'n_steps', 'ID']).drop_duplicates(KEYS, keep='last')
    coverage = pd.DataFrame(planned).merge(
        selected[KEYS + ['ID', 'status', 'valid_final', 'skipped', 'measured_pruning_steps']],
        on=KEYS, how='left', validate='one_to_one')
    coverage['needs_rerun'] = (
        coverage.ID.isna()
        | (~coverage.skipped.eq(True) & ~coverage.valid_final.eq(True)
           & coverage.measured_pruning_steps.fillna(0).eq(0)))
    coverage['assumed_success'] = False
    if assumed is not None:
        coverage = coverage.drop(columns='assumed_success').merge(
            assumed[KEYS].assign(assumed_success=True), on=KEYS, how='left', validate='one_to_one')
        coverage['assumed_success'] = coverage.assumed_success.eq(True)
        if coverage.assumed_success.sum() != len(assumed_success_ids):
            raise ValueError('Rerun configurations do not match the planned grid uniquely.')
        coverage.loc[coverage.assumed_success, 'needs_rerun'] = False
    missing = coverage.loc[coverage.needs_rerun]
    by_model = missing.groupby(['context', 'cluster']).size().unstack(fill_value=0)
    by_model = by_model.reindex(index=MODELS, columns=['LUIS', 'PC2'], fill_value=0)
    by_model.index = LABELS
    by_task = missing.groupby(['dataset', 'openml_task_id', 'cluster']).size().unstack(fill_value=0)
    by_task = by_task.reindex(columns=['LUIS', 'PC2'], fill_value=0)
    by_task = by_task.loc[by_task.sum(axis=1).sort_values(ascending=False).index]
    return coverage, by_model, by_task


def plot_missing_experiments(by_model, by_task, output_dir, projected=False):
    """Save two small panels with a shared cluster legend and explicit counts."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    figures = []
    for name, counts, title in [
        ('missing_experiments_by_model', by_model, 'Unusable pruning results'),
        ('missing_experiments_by_task', by_task, 'Tasks with unusable pruning results'),
    ]:
        with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False}):
            fig, ax = plt.subplots(figsize=(5.3, 2.6), layout='constrained')
            positions = np.arange(len(counts))
            left = np.zeros(len(counts), dtype=int)
            for cluster, color in [('LUIS', '#4477AA'), ('PC2', '#EE9933')]:
                values = counts[cluster].to_numpy(dtype=int)
                bars = ax.barh(positions, values, left=left, label=cluster, color=color, height=.62)
                for row, (bar, value) in enumerate(zip(bars, values)):
                    if value and counts.iloc[row].gt(0).sum() > 1:
                        ax.text(bar.get_x()+bar.get_width()/2, bar.get_y()+bar.get_height()/2,
                                str(value), ha='center', va='center', fontsize=8,
                                color='white' if cluster == 'LUIS' else 'black')
                left += values
            for y, total in enumerate(left):
                ax.text(total + max(left.max(), 1)*.025, y, str(total), va='center', fontsize=8)
            labels = list(counts.index) if name.endswith('model') else list(counts.index.get_level_values('dataset'))
            ax.set_yticks(positions, labels)
            ax.invert_yaxis()
            ax.set_xlim(0, max(left.max(), 1)*1.16)
            ax.set_xlabel('Number of experiments')
            ax.set_title(title + (' (projected)' if projected else ''), fontsize=10)
            ax.legend(loc='lower right', frameon=False, fontsize=8)
            ax.xaxis.get_major_locator().set_params(integer=True)
            for extension in ['png', 'pdf']:
                fig.savefig(output / f'{name}.{extension}', dpi=220, bbox_inches='tight')
            figures.append(fig)
    by_model.to_csv(output / 'missing_experiments_by_model.csv')
    by_task.to_csv(output / 'missing_experiments_by_task.csv')
    return figures
