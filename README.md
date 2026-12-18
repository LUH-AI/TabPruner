# TabPFN Pruner

A modular pruning framework for tabular foundation models. It supports quality-threshold-aware unstructured and structured interval pruning, Transformer Block Pruning (TBP), hierarchical interval refinement, and fixed or search-based candidate selection. Experiments can be logged through PyExperimenter and saved or replayed using runner files.

## Installation

Use **Python 3.11** (tested with 3.11.9) and run from the repository root:

```bash
python -m venv .venv
```

Activate the environment on Linux/macOS:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install **one** of the following profiles on Linux or Windows, depending on your hardware.

CPU only:

```bash
python -m pip install -r requirements_cpu.txt
```

NVIDIA GPU (CUDA 12.8 PyTorch build; requires a compatible NVIDIA driver):

```bash
python -m pip install -r requirements_gpu.txt
```

Both profiles install the project in editable mode, including the experiment and analysis dependencies. They use the same dependency versions from `pyproject.toml` and differ only in the PyTorch build. The versions are pinned to the validated development/analysis environment where possible; they are not intended to track the newest releases automatically. The pruner automatically selects CUDA if it is available, otherwise CPU. On Linux, `make cpu` and `make gpu` provide shortcuts for the respective profiles.

On macOS, use `python -m pip install -e ".[experiments,analysis]"` for the platform's default PyTorch build; this environment has not been tested separately.

Check the selected runtime:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

An editable installation is required because the program reads configuration and caches from the source checkout. Install pretrained checkpoints through the respective model libraries, following their access and usage terms.

## OpenML datasets and offline execution

OpenML datasets are not intended to be distributed with this repository. The
pruner first checks its local dataset cache, even when an internet connection is
available. If the required files are not cached, it retrieves them from OpenML
and stores them locally. To use the pruner without internet access, first
populate the cache by loading the required datasets while online, or download
them on another machine and copy the complete cached dataset directories into
`openml/datasets/` before running the experiments.

The expected cache layout (relative to the repository root) is:

```text
openml/datasets/
  openml_<dataset_id>/
    data.parquet
    meta.json
```

Both files are required for offline dataset loading. The Parquet file contains
the dataset, including its target column, and `meta.json` contains its OpenML
metadata. Task and TabArena suite metadata must also have been cached if those
run modes are used. Pretrained model checkpoints and any other required
resources must be available locally for fully offline experiments.

The dataset cache is excluded via `.gitignore` and is not part of the source
code distribution.

## Running experiments

Configure `config/config.yml` and run the following command from the repository root:

```bash
python -m tabpfn_pruner
```

### Run modes

| `start.mode` | Required settings | Description |
| --- | --- | --- |
| `dataset` | `openml_dataset_id` | Load an OpenML dataset directly; metrics and optional target override come from `run`. |
| `task` | `openml_task_id` | Resolve dataset, target and task-specific metrics from OpenML task metadata. |
| `tabarena` | `tabarena_suite_id` | Run tasks from an OpenML TabArena benchmark suite. |
| `runner` | `runner_path` | Replay a previously exported pruning pipeline. |
| `restore` | `restore_path` | Restore a pruned model from saved artifacts; match the original model and evaluation settings. |

### Local execution

For a single local pruning run without a database queue, edit the existing keys in `config/config.yml` (retain other required keys):

```yaml
execution:
  backend: local
start:
  mode: task
  openml_task_id: 363629
run:
  baseline_only: false
  context: TabPFN2_6
  seed: 0
  outer_fold: 3
  inner_fold: 8
  runner_outer_fold: 0
  qt_pct: 1.0
  iterator: fixed
  pipeline_order: [SP-INT, UP-INT]
  prepruner: TBP
  iterations: 50
  explorer_min_intervals: 1
  explorer_max_depth: 2
  up_attempts_per_width: 1
  sp_attempts_per_width: 1
```

Run `python -m tabpfn_pruner` from the checkout. This requires model access and suitable compute; it is an example of a configuration, not a guarantee of matching historical wall-clock measurements.

### Database-backed execution

Set `execution.backend: py_experimenter`. The base settings in `config/config.yml` are overridden by the experiment keyfields in the selected YAML:

- `config/tabpfn_pruning.yml` for pruning (`run.baseline_only: false`).
- `config/tabpfn_baselines.yml` for standalone baselines (`run.baseline_only: true`).

In TabArena mode the task IDs are obtained from the suite (457 in the recorded experiments). The current runner processes one pending experiment from an existing database queue per invocation; it does not automatically initialize the queue. Configure database access and initialize the appropriate experiment table before launching workers. Existing result tables are not automatically modified or cleaned.

### Baseline-only evaluation

Set `run.baseline_only: true` to evaluate an unpruned model on the outer training/test split. Inner folds, validation, prepruning and pruning are skipped. The single `BASE` log records test quality and inference time, while validation fields are null. Checkpoint storage is available, but no pruning runner is exported. This applies to `dataset`, `task` and `tabarena` modes. Pruning keyfields are not allowed in baseline experiment grids.

Use `runner_outer_fold` to select an outer fold or `-1` to evaluate all outer folds. The baseline grid uses the four paper models and three outer folds; tasks with more than 2,500 samples are restricted to seeds 0–2, while smaller tasks use seeds 0–9. Additional model support limits may cause skips.

### Replay and restore

To replay a saved pruning pipeline, set:

```yaml
start:
  mode: runner
  runner_path: path/to/runner.json
```

For checkpoint restoration, use `start.mode: restore` and set `start.restore_path`. Ensure that dataset, context, seed, fold and metric settings match the original run. Restoration is supported for compatible checkpoints; historical exports may require the original library versions.

### Configuration reference

All parameters and defaults are defined in `config/config.yml` and the experiment YAML files.

| Setting (`run`) | Purpose |
| --- | --- |
| `context` | Model/backend selection. |
| `baseline_only` | Enable standalone, unpruned baseline evaluation. |
| `qt_pct` | Allowed validation-quality degradation as a percentage. |
| `seed`, `outer_fold`, `inner_fold`, `runner_outer_fold` | Random seed, cross-validation fold counts and selected outer fold. |
| `iterator` | `fixed`: predefined pruning order; `search`: evaluate candidates using pruning effectiveness and KL divergence; `runner`: replay stored steps. |
| `pruners`, `pipeline_order`, `prepruner` | Available pruners, fixed order, and optional initial pruning stage. |
| `iterations` | Maximum pruning iterations. |
| `up_attempts_per_width`, `sp_attempts_per_width` | Attempts per interval width for unstructured and structured pruning. |
| `explorer_min_intervals`, `explorer_max_depth`, `max_intervals_limit` | Hierarchical interval refinement and interval-count limits. |
| `metric_cl`, `metric_reg`, `qt_avg`, `target_col` | Evaluation metrics, F1 averaging and target override for direct dataset runs. |
| `storage_mode`, `debug_print` | Artifact storage (`normal`, `zipped`, both or `null`) and console verbosity. |

### Supported models

The following contexts are supported for baseline evaluation. All except `RealTabPFN2_5` and `TabICL` also support pruning.

| Baseline context | Checkpoint selection |
| --- | --- |
| `TabPFN2` | Official v2 classifier; classification only to match the pruning experiments |
| `TabPFN2_5` | Synthetic classifier `v2.5_default-2`; synthetic regressor `v2.5_default` |
| `RealTabPFN2_5` | Real-data classifier `v2.5_default`; real-data regressor `v2.5_real` |
| `TabPFN2_6` | Official v2.6 defaults |
| `TabPFN3` | Official v3 defaults |
| `TabPFN3_5` | `tabpfn-v3.5-20260909.safetensors` |
| `TabPFN3_5_Fast` | `tabpfn-v3.5-fast-20260909.safetensors` |
| `TabICL` | Original paper's v1 checkpoint, 32 estimators; classification only |
| `TabICLv2` | v2 classification/regression checkpoints, 8 estimators |

The two 2.5 entries intentionally distinguish synthetic-only and real-data
continued pretraining, as documented in the
[official model card](https://huggingface.co/Prior-Labs/tabpfn_2_5).
The real-data regression checkpoint is an explicit comparison choice: the
library's default regression checkpoint is synthetic, even though its default
classification checkpoint is real-data trained. This is not an exact copy of
TabArena's RealTabPFN default configuration.
Historical pruning runs labelled `TabPFN2_5` used the library's mixed defaults
(real-data classification, synthetic regression); their checkpoint selection
is preserved. Compare these classification runs against the corresponding
`RealTabPFN2_5` baseline rather than the synthetic `TabPFN2_5` baseline.
TabPFN 9 loads the older v2/v2.5 weights into its modern `blocks` layout;
the pruning builder reuses the existing block-based pruning implementation for
these checkpoints. Restoring mask/model exports from older library versions has
not been validated; retain the original runtime for those historical exports.

Baseline logs include checkpoint, seed, estimator setting and library versions
in `meta`. Unsupported tasks and model-size limits are skipped by the experiment
backend. Local runs report unsupported combinations as an error. Authentication
and initial weight downloads use the libraries' normal local setup; Plus and
Thinking/API models are not included.

For TabPFN-3, TabPFN-3.5 and TabPFN-3.5-Fast, pruning targets the two MLP projections and full `icl_blocks`; the feature encoders, column aggregation and output heads are retained. The model's block return contract is preserved and preprocessing prevents cached backbone representations from bypassing the updated weights.

## Reproducing the analysis

The full CSV export is named `tabpruner_full_database_csv_20261218.zip`. It contains 21 tables (1,404,255 rows, including overlapping historical and intermediate tables), the SQLite schema, a manifest and an explanation of the CSV format. The final pruning analysis uses `tabpfn_pruning_final_correction` and `tabpfn_pruning_final_correction__pipeline_steps`; the archive also contains standalone baseline results, used in the comparative analyses. The archive is intended to be published separately on Hugging Face and is not included in the Git repository. The download link will be added once available.

SHA-256 of the current CSV export: `98f603237674a6e30ec602e02ea655e6cabee3be9535f4726b2f81b54afa630c`.

If the SQLite snapshot is provided directly, place it at `artifacts/db/tabpfn_pruning_with_luis_baselines_20261125.sqlite`. Alternatively, restore the released CSV archive locally (the command refuses to overwrite an existing database):

```sh
python analysis/restore_results.py path/to/tabpruner_full_database_csv_20261218.zip artifacts/db/tabpfn_pruning_with_luis_baselines_20261125.sqlite
```

The restore utility preserves SQL NULL values, checks the column names and row counts against the manifest, and checks SQLite integrity. Use the trusted research archive only.

Start JupyterLab from the notebook directory:

```sh
cd analysis/notebooks
python -m jupyterlab
```

Open `TabPFN Pruner Explorer.ipynb`, select the Python environment created during installation, and run all cells in order. The default backend is SQLite. To use a different local snapshot, set `TABPRUNER_DB_PATH` to its absolute path before launching JupyterLab. The notebook and its accompanying Python modules generate figures, tables and numerical exports in `plots/` relative to the notebook working directory.

### Recorded pruning settings

The final correction table records the following shared settings: three outer folds, eight inner folds, 50 maximum iterations, one minimum refinement interval, maximum refinement depth two, one attempt per interval width for each pruner, and the fixed pipeline order `sp-int,up-int`. TabPFN-2.5, TabPFN-2.6 and TabICLv2 have recorded configurations at quality thresholds 1% and 5%, both candidate-selection strategies and with/without TBP. TabPFN-3.5 has recorded configurations only at 1% with the fixed strategy, with/without TBP. The database contains skipped and incomplete records as well as measurements; these settings describe recorded configurations, not counts of successful runs.

For the exact recorded combinations and their coverage, query the restored database:

```sql
SELECT context, qt_pct, iterator, prepruner, pruners, pipeline_order,
       seed, outer_fold, inner_fold, runner_outer_fold, openml_task_id,
       metric_cl, metric_reg, qt_avg, iterations, explorer_min_intervals,
       explorer_max_depth, up_attempts_per_width, sp_attempts_per_width,
       status, final_skipped, COUNT(*) AS records
FROM tabpfn_pruning_final_correction
GROUP BY 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21;
```

## Tests

Install the test extra in the same environment, then run:

```bash
python -m pip install -e ".[experiments,analysis,test]"
python -m pytest
```

The tests include pruning, restoration, memory management, baseline grids, database integration and analysis aggregation. They use small initialized models, mocks and temporary databases rather than downloading pretrained checkpoints or writing to the experiment database.

Optional functional checks with real pretrained checkpoints:

```bash
python scripts/smoke_baselines.py --offline
python scripts/check_pretrained_pruning.py --output runs/pretrained-check --model-timeout 900
```

The first command requires cached model weights (omit `--offline` to allow downloads); the second tests pruning/restoration on small samples of cached OpenML tasks on CPU. Use a fresh output directory for each run. These are functional checks, not performance benchmarks.

## Project structure

| Path | Contents |
| --- | --- |
| `src/tabpfn_pruner/` | Model contexts, pruners, iterators, experiment execution and storage. |
| `config/` | Main configuration and pruning/baseline experiment grids. |
| `analysis/` | Result restoration, Jupyter notebook and analysis helpers. |
| `scripts/` | Functional checks. |
| `tests/` | Automated regression tests. |
| `openml/` | OpenML suite/task metadata and local dataset cache. |
| `artifacts/`, `runs/` | Local results and generated artifacts (not versioned). |

The pruning framework can be extended by implementing the `BasePruner` or `BaseIterator` interface. `ModelContext` supplies the common baseline interface; `BaseContext` extends it with pruning state and operations. Pruning fits only the selected outer folds and limits temporary weight backups to the model being evaluated. See the implementation and regression tests for details.

## License

The authored source code is licensed under the [MIT License](LICENSE). Third-party datasets, checkpoints and experimental data retain their applicable licenses and attribution requirements.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.
