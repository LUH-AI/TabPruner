"""Replace incomplete LUIS runs in the analysis snapshot with audited exports.

Original LUIS IDs and merged analysis IDs differ. Match configurations and keep
merged IDs stable; replace step histories rather than appending repeat runs.
The original source tables remain historical provenance, not analysis tables.
"""
import argparse
import collections
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3


ROOT = Path(__file__).resolve().parents[1]
RUNS = 'tabpfn_pruning_final_correction'
STEPS = RUNS + '__pipeline_steps'
KEY = ['context', 'openml_task_id', 'seed', 'outer_fold', 'inner_fold',
       'runner_outer_fold', 'qt_pct', 'iterator', 'prepruner', 'pruners',
       'pipeline_order', 'iterations', 'qt_avg', 'explorer_min_intervals',
       'explorer_max_depth', 'up_attempts_per_width', 'sp_attempts_per_width']


def table_digest(connection, table, exclude_ids=(), parent_column='ID'):
    digest = hashlib.sha256()
    excluded = set(exclude_ids)
    count = 0
    for row in connection.execute(f'SELECT * FROM "{table}" ORDER BY ID'):
        if row[parent_column] in excluded:
            continue
        digest.update(json.dumps(tuple(row), ensure_ascii=False, allow_nan=False).encode())
        digest.update(b'\n')
        count += 1
    return count, digest.hexdigest()


def columns(connection, table):
    return [row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--database', type=Path, default=ROOT / 'artifacts/db/tabpfn_pruning_with_luis_baselines_20261125.sqlite')
    parser.add_argument('--audit-dir', type=Path, default=ROOT / 'artifacts/sql_audit_20261207_reruns')
    args = parser.parse_args()
    out = args.audit_dir
    raw = sqlite3.connect((out / 'incoming.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    raw.row_factory = sqlite3.Row
    db = sqlite3.connect(args.database.resolve().as_uri() + '?mode=rw', uri=True)
    db.row_factory = sqlite3.Row
    manifest = json.loads((out / 'source_manifest.json').read_text(encoding='utf-8'))
    for source in manifest:
        assert hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() == source['sha256'], 'Export changed since staging'
    run_cols, step_cols = columns(db, RUNS), columns(db, STEPS)
    source_step_cols = columns(raw, 'incoming_steps')
    assert set(columns(raw, 'incoming_runs')) - set(run_cols) == {'baseline_only'}
    assert set(step_cols) - set(source_step_cols) == {'memory_bytes_raw_fixed', 'memory_raw_status'}
    incoming = {r['ID']: dict(r) for r in raw.execute('SELECT * FROM incoming_runs')}
    original = {r['ID']: dict(r) for r in db.execute('SELECT * FROM tabpfn_pruning')}
    assert set(incoming) == set(original), 'Source export added/removed runs: re-audit required'
    original_steps, incoming_steps = collections.defaultdict(list), collections.defaultdict(list)
    payload_cols = [col for col in source_step_cols if col != 'ID']
    for row in db.execute('SELECT * FROM tabpfn_pruning__pipeline_steps ORDER BY experiment_id,step,ID'):
        original_steps[row['experiment_id']].append(tuple(row[col] for col in payload_cols))
    for row in raw.execute('SELECT * FROM incoming_steps ORDER BY experiment_id,step,ID'):
        incoming_steps[row['experiment_id']].append(dict(row))
    changed = []
    for source_id, row in incoming.items():
        row_changed = any(row[col] != value for col, value in original[source_id].items())
        steps_changed = [tuple(s[col] for col in payload_cols) for s in incoming_steps[source_id]] != original_steps[source_id]
        if row_changed or steps_changed:
            changed.append(source_id)
    plan = []
    for source_id in sorted(changed):
        row = incoming[source_id]
        assert row['seed'] == 0 and row['context'] in ('TabPFN2_5', 'TabPFN2_6', 'TabICLv2')
        assert row['baseline_only'] == 0 and row['machine'].startswith('ai-n')
        matches = list(db.execute(f'SELECT * FROM {RUNS} WHERE ' + ' AND '.join(f'"{col}" IS ?' for col in KEY),
                                  [row[col] for col in KEY]))
        assert len(matches) == 1, (source_id, len(matches))
        prior = dict(matches[0])
        if prior['status'] == 'done' and prior['final_Q_test'] is not None:
            raise ValueError(f'Refusing to overwrite completed analysis run {prior["ID"]}')
        assert all(prior[col] == row[col] for col in run_cols[:run_cols.index('creation_date')] if col not in ('ID', 'run_id'))
        old_count, old_measured = db.execute(f'''SELECT COUNT(*), SUM(CASE WHEN UPPER(TRIM(kind)) <> 'BASE'
            AND Q_test IS NOT NULL AND t_infer_test > 0 THEN 1 ELSE 0 END) FROM {STEPS} WHERE experiment_id=?''', (prior['ID'],)).fetchone()
        assert not old_measured, f'Existing pruning measurements need manual review: {prior["ID"]}'
        steps = incoming_steps[source_id]
        assert steps and sum(s['kind'].strip().upper() == 'BASE' for s in steps) == 1
        assert all(s['timestamp'] >= row['start_date'] for s in steps)
        assert len({s['step'] for s in steps}) == len(steps), 'Duplicate step number within rerun'
        assert row['status'] in ('done', 'running')
        if row['status'] == 'done':
            assert row['final_Q_test'] is not None and row['final_infer_time_test_s'] > 0
        plan.append(dict(source_ID=source_id, target_ID=prior['ID'], model=row['context'],
                         task=row['openml_task_id'], status=row['status'],
                         old_steps=old_count, new_steps=len(steps),
                         measured_pruning_steps=sum(s['kind'].strip().upper() != 'BASE' and s['Q_test'] is not None
                                                   and (s['t_infer_test'] or 0) > 0 for s in steps)))
    print(json.dumps({'changed_source_runs': len(plan), 'statuses': dict(collections.Counter(p['status'] for p in plan)),
                      'old_steps': sum(p['old_steps'] for p in plan), 'new_steps': sum(p['new_steps'] for p in plan)}, indent=2), flush=True)
    if not args.apply:
        return
    if not plan:
        raise ValueError('Nothing to import')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup = out / f'analysis_before_import_{stamp}.sqlite'
    if backup.exists():
        raise FileExistsError(backup)
    with sqlite3.connect(backup) as dest:
        db.backup(dest)
    db.execute('BEGIN IMMEDIATE')
    try:
        selected_ids = [p['target_ID'] for p in plan]
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        def unaffected():
            return {t: table_digest(db, t, selected_ids if t in (RUNS, STEPS) else (),
                                     'experiment_id' if t == STEPS else 'ID') for t in tables}
        before = unaffected()
        run_count = db.execute(f'SELECT COUNT(*) FROM {RUNS}').fetchone()[0]
        step_count = db.execute(f'SELECT COUNT(*) FROM {STEPS}').fetchone()[0]
        step_id = db.execute(f'SELECT MAX(ID) FROM {STEPS}').fetchone()[0]
        step_mapping = []
        for record in plan:
            source_id, target_id = record['source_ID'], record['target_ID']
            row = incoming[source_id]
            update_cols = [col for col in run_cols if col != 'ID']
            db.execute(f'UPDATE {RUNS} SET ' + ','.join(f'"{col}"=?' for col in update_cols) + ' WHERE ID=?',
                       [row[col] for col in update_cols] + [target_id])
            db.execute(f'DELETE FROM {STEPS} WHERE experiment_id=?', (target_id,))
            for step in incoming_steps[source_id]:
                step_id += 1
                new = {**step, 'ID': step_id, 'experiment_id': target_id,
                       'memory_bytes_raw_fixed': step['memory_bytes_raw'], 'memory_raw_status': 'original_other_model'}
                db.execute(f'INSERT INTO {STEPS} (' + ','.join(f'"{col}"' for col in step_cols) + ') VALUES ('
                           + ','.join('?' for _ in step_cols) + ')', [new[col] for col in step_cols])
                actual = db.execute(f'SELECT * FROM {STEPS} WHERE ID=?', (step_id,)).fetchone()
                assert all(actual[col] == value for col, value in new.items())
                step_mapping.append(dict(source_ID=step['ID'], target_ID=step_id, source_parent_ID=source_id, target_parent_ID=target_id))
            actual = db.execute(f'SELECT * FROM {RUNS} WHERE ID=?', (target_id,)).fetchone()
            assert all(actual[col] == row[col] for col in update_cols)
        assert before == unaffected(), 'Unrelated database rows changed'
        assert db.execute(f'SELECT COUNT(*) FROM {RUNS}').fetchone()[0] == run_count
        assert db.execute(f'SELECT COUNT(*) FROM {STEPS}').fetchone()[0] == step_count + sum(p['new_steps'] - p['old_steps'] for p in plan)
        assert db.execute(f'SELECT COUNT(*) FROM {STEPS} s LEFT JOIN {RUNS} r ON r.ID=s.experiment_id WHERE r.ID IS NULL').fetchone()[0] == 0
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        db.commit()
    except Exception:
        db.rollback()
        raise
    for filename, rows in [('import_mapping.csv', plan), ('import_step_mapping.csv', step_mapping)]:
        with (out / filename).open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = dict(database=str(args.database), backup=str(backup), replaced_runs=len(plan),
                  statuses=dict(collections.Counter(p['status'] for p in plan)),
                  removed_old_steps=sum(p['old_steps'] for p in plan), imported_steps=len(step_mapping),
                  all_other_rows_unchanged=True, integrity='ok', mysql_modified=False)
    (out / 'import_validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    raw.close()
    db.close()


if __name__ == '__main__':
    main()
