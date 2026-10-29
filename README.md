# TabPFN Pruner

Pruning pipeline for TabPFN models with support for unstructured pruning, structured interval-based pruning, and transformer block pruning.

## Overview

TabPFN Pruner provides a modular pruning framework for:

- incremental pruning of TabPFN models
- quality-threshold-aware pruning
- comparison of pruning strategies and iterator designs
- reproducible pruning pipelines through exported runner files

## Features

### Quality-threshold-aware pruning

- every pruning candidate is evaluated against a baseline
- pruning steps are accepted only if the configured quality threshold is satisfied

### Pruning strategies

- unstructured interval pruning
- structured interval pruning of MLP components
- transformer block pruning

### Interval-based pruning

- parameter space is randomly permuted and divided into intervals
- intervals are evaluated independently
- intervals can be accepted or rejected individually

### Accumulation-based interval search

- multiple valid intervals can be accepted per iteration
- pruning accumulates across iterations

### Hierarchical interval refinement

- high-impact intervals can be recursively refined
- refinement follows a depth-first strategy
- configurable maximum refinement depth

### Adaptive interval adjustment

- interval count increases automatically if no valid intervals are found
- enables finer-grained pruning decisions at higher sparsity

### Iterator-based pruning control

- supports `search`, `fixed`, and `runner` iterators
- multiple pruners can be evaluated per iteration
- candidates are compared using KL divergence between prediction distributions

### Experiment orchestration

- integration with **PyExperimenter**
- reproducible seeds and intermediate logging
- database-backed experiment tracking

### Runner JSON replay

- each run exports a runner JSON
- runner files contain the complete pruning pipeline
- runs can be replayed exactly using `mode: runner`

### Artifact storage

- automatic artifact generation
- optional sparse and compressed storage modes
- stored runner files and metadata

---

# Installation

## Requirements

- Python 3.11
- pip
- virtualenv or venv

Tested with:

```bash
python --version
# Python 3.11.9
```

## Create Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

Linux / macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\activate
```

## Install Dependencies

```bash
pip install -e ".[experiments]"
```

---

# Project Structure

Important project files and directories:

- `config/`
  - contains the YAML configuration files used to define experiments and execution settings

- `config.yml`
  - main application configuration loaded by `main.py`

- `config/tabpfn_pruning.yml`
  - PyExperimenter configuration for experiment grids, database fields, and logging

- `analysis/`
  - contains Jupyter notebooks for result analysis and visualization

## `config.yml`

Defines the global base configuration:

- execution backend
- run mode
- pruning parameters
- iterator configuration
- storage configuration
- model context

These values are loaded first and validated before execution.

## `tabpfn_pruning.yml`

Defines the PyExperimenter experiment grid:

- parameter combinations
- database schema
- result fields
- logging tables
- experiment keyfields

When using the `py_experimenter` backend, matching values from `tabpfn_pruning.yml` override values from `config.yml`.

Effective configuration:

```text
config.yml + overrides from tabpfn_pruning.yml
```

---

# Run Modes

## `dataset`

Runs directly on an OpenML dataset.

Required:

- `openml_dataset_id`

The following values are taken directly from `config.yml`:

- `target_col`
- `metric_cl`
- `metric_reg`

---

## `task`

Runs on an OpenML task.

Required:

- `openml_task_id`

The following values are resolved automatically from the OpenML task metadata:

- dataset id
- target column
- metrics

---

## `tabarena`

For an evaluation without pruning, set `run.baseline_only: true` in
`config/config.yml`. With the `py_experimenter` backend, this selects
`config/tabpfn_baselines.yml`, where the `baseline_only` keyfield is fixed to
`values: [1]`.

This fits one model on the outer training split and evaluates the test split
once per selected outer fold. Inner models, validation evaluations, prepruning,
and pruning iterations are skipped. `context`, seed, outer splits, and metrics
are unchanged. A single `BASE` log contains test quality and inference time;
validation fields are null and the final result reuses this evaluation with zero
pruning iterations. Checkpoint storage remains available, but no pruning runner
file is exported. This option applies to dataset, task, and tabarena runs.

Use `runner_outer_fold` to select a fold, or `-1` to evaluate all outer folds.
Keep only one value for each irrelevant pruning keyfield (such as `qt_pct`,
`iterator`, and `prepruner`) in baseline experiments to avoid duplicate runs.
The default `baseline_only: false` preserves the pruning workflow.

Model contexts share fold access and quality evaluation through
`context/model_context.py::ModelContext`. A baseline model only needs to implement
`context_name` and `predict_for_quality`; fitting remains in the fold runtime
builder. `BaseContext` extends this interface with pruning state, masks, and
pruning operations, and remains the parent of the existing TabPFN and TabICL
contexts. Pruning rejects contexts that only implement `ModelContext`.
For these baseline contexts, weight/structure and mask-size fields are null,
and checkpoint storage writes the model without pruning-mask files.

With `run.baseline_only: true`, the experiment backend selects the file named
by `execution.baseline_config` (relative to `config/`, default `tabpfn_baselines.yml`).
Use `execution.backend: py_experimenter` and `start.mode: task` to preserve the
explicit task lists. `start.mode: tabarena` replaces those lists with the entire suite.

The configured separate baselines run only `TabPFN3_5`:

| `execution.baseline_config` | Tasks | Seeds | Outer folds | Experiments | Table in `tabpfn_pruning_db` |
| --- | --- | --- | --- | --- | --- |
| `tabpfn_baselines.yml` (active) | 34 soft | 0–9 | 0–2 | 1,020 | `tabpfn_baselines_35_soft` |
| `tabpfn_baselines_hard.yml` | 17 hard | 0–2 | 0–2 | 153 | `tabpfn_baselines_35_hard` |

Run soft and hard separately, switching `execution.baseline_config` only after
the first job finishes. Pruning settings inherited from `config.yml` do not
affect baseline execution. Pruning keyfields in a baseline experiment YAML are
rejected before the experiment table is filled, including when `baseline_only`
is enabled through experiment keyfields. The new table names keep these runs
separate from existing PC2 results; existing tables are not cleaned automatically.
Setting `run.baseline_only: false` selects `config/tabpfn_pruning.yml` as before;
restore the desired pruning start mode when switching back.

The following nine model contexts remain supported:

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

Run a small real classification/regression check with
`python scripts/smoke_baselines.py --offline` (cached weights only), or omit
`--offline` to permit downloads. Results are saved to
`artifacts/baseline_smoke_results.json`. These checks use small synthetic datasets
and are not performance measurements for the Pareto analysis.

Runs experiments for a complete TabArena suite.

Required:

- `tabarena_suite_id`

The corresponding OpenML task ids are injected automatically into the PyExperimenter configuration.

---

## `runner`

Replays a pruning pipeline from a runner JSON file.

Required:

- `runner_path`

Runner files contain:

- pruning parameters
- iterator configuration
- exact pruning steps

---

## `restore`

Restores a pruned model from stored artifacts.

Required:

- `openml_dataset_id`
- `context`

Depending on dataset type, at least one metric must also be configured.

---

# Important Parameters

## General

- `qt_pct`
  - allowed quality degradation in percent

- `seed`
  - random seed

- `outer_fold`
  - outer cross-validation fold

- `inner_fold`
  - inner cross-validation fold

- `runner_outer_fold`
  - selected outer fold during replay

- `context`
  - model backend

Supported contexts:

- `TabPFN2`
- `TabPFN2_5`
- `TabPFN2_6`
- `TabPFN3`
- `TabPFN3_5`
- `TabPFN3_5_Fast`
- `TabICLv2`

TabPFN-3, TabPFN-3.5 and TabPFN-3.5-Fast pruning uses the two MLP projections and complete
blocks in `icl_blocks`. Feature-distribution encoders, column aggregation and
output heads are retained. Block replacements preserve the `(hidden_states,
kv_entry)` return contract. Pruning uses `fit_preprocessors` so cached backbone
representations cannot bypass changed weights. Select the model with
`run.context` or the `context` grid in `config/tabpfn_pruning.yml`.

Run the pruning and database integration tests without pretrained downloads:

```bash
python -m unittest discover -s tests -p "test_tabpfn3_pruning.py" -v
```

These tests use small randomly initialized instances of the real model
architectures and a temporary SQLite database with the production PyExperimenter
result/log schema. They do not write to the experiment database.

Pruning fits only the selected outer folds, while preserving the original split
indices in checkpoints, runner files and database callbacks. The context retains
one isolated set of fitted runtimes. Validation, test and search predictions
apply and restore masks one model at a time, keeping temporary weight backups
bounded to the model currently being evaluated.

Historical snapshots remain independent model copies. The executor permits only
one background save at a time and releases a step snapshot only after checkpoint
serialization and the result callback complete. The initial model copy is
released after its baseline snapshot is processed; the final model is kept until
final serialization. Background save failures propagate to the experiment runner.
Regression tests cover normal/zipped checkpoints, sparse restoration, runner
replay, multiple outer folds and failures during prediction or persistence:

```bash
python -m unittest discover -s tests -p "test_pruning_memory.py" -v
```

To check cached pretrained checkpoints on CPU against small samples of the
locally cached OpenML tasks:

```bash
python scripts/check_pretrained_pruning.py --output runs/pretrained-check --model-timeout 900
```

This checks both classification and regression using the production context
builder, one estimator, 48 training rows and 8 evaluation rows. For each task it
applies and restores one unstructured, structured and transformer-block pruning
step separately. Snapshot counters are checked against the physically modified
parameters and active rows; predictions and inference timing are evaluated again.
The complete pretrained backbone is retained. This is a functional check, not a
full experiment or a quality/speed benchmark. Tasks with more than 2,500 rows are
reported as deferred by default; `--max-task-rows`, `--task-ids` and the timeout
options control the scope. JSONL, CSV and per-model logs are written to the output
folder, separately from the experiment database. Use a fresh output folder for
each run.

---

## Iterator Configuration

- `iterator`
  - iterator strategy

Supported iterators:

- `search`
- `fixed`
- `runner`

### `search`

Evaluates multiple pruning candidates and selects the best candidate according to KL divergence and pruning effectiveness.

### `fixed`

Executes pruners in a predefined order.

### `runner`

Replays pruning steps from a runner JSON file.

---

## Pruning Parameters

- `pruners`
  - available pruners for the search iterator

- `pipeline_order`
  - fixed pruning order for the fixed iterator

- `prepruner`
  - optional pruning stage executed before the iterator

Example:

```yaml
prepruner: TBP
```

---

## Metrics

- `metric_cl`
  - classification metric

- `metric_reg`
  - regression metric

- `qt_avg`
  - averaging strategy for classification metrics

Typical values:

- `macro`
- `micro`

---

## Interval Search Parameters

- `up_attempts_per_width`
  - attempts per interval width for unstructured pruning

- `sp_attempts_per_width`
  - attempts per interval width for structured pruning

- `explorer_min_intervals`
  - minimum accepted intervals before refinement

- `explorer_max_depth`
  - maximum recursive refinement depth

- `max_intervals_limit`
  - maximum number of explored intervals before termination

---

## Debugging and Storage

- `debug_print`
  - enables verbose debug output

- `storage_mode`
  - controls artifact storage behavior

---

# Execution

The project is started through `main.py`.

```bash
python main.py
```

## Run with PyExperimenter

Configure:

```yaml
execution:
  backend: py_experimenter
```

Then execute:

```bash
python main.py
```

---

## Replay a Runner File

Configure:

```yaml
start:
  mode: runner
  runner_path: path/to/runner.json
```

Then execute:

```bash
python main.py
```

---

# Extensions

The architecture supports custom iterators and pruning strategies.

## `BaseIterator`

- controls pruning execution and scheduling
- custom iterators can inherit from this class

## `BasePruner`

- defines the pruning interface
- custom pruning strategies can inherit from this class

This abstraction allows new pruning methods to integrate seamlessly into the existing iterator framework.
