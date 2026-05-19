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
- `TabICLv2`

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
