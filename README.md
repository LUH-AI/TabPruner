# TabPFN Pruner

Pruning pipeline for TabPFN models with support for unstructured and structured, interval-based pruning and transformer block pruning.

## Overview

TabPFN Pruner provides a modular pruning framework that allows to:

- prune TabPFN models incrementally
- evaluate pruning candidates against a defined quality threshold
- compare different strategies such as unstructured vs. structured pruning

## Features

- Quality-threshold–aware pruning
  - every pruning candidate is evaluated against a baseline
  - pruning steps are accepted only if a predefined quality threshold is satisfied

- Multiple pruning strategies
  - unstructured parameter pruning
  - structured pruning of MLP components
  - transformer block pruning on a higher structural level

- Interval-based pruning
  - the parameter space is randomly permuted and divided into intervals
  - each interval represents a pruning candidate
  - intervals are evaluated independently and either accepted or rejected

- Accumulation-based interval search
  - multiple valid intervals can be accepted within a single pruning iteration
  - pruning is applied cumulatively across iterations

- Hierarchical interval refinement
  - high-impact intervals can be recursively split into smaller subintervals
  - refinement follows a depth-first strategy with a configurable maximum depth

- Adaptive interval adjustment
  - if no valid intervals are found, the number of intervals is increased
  - smaller intervals allow finer-grained pruning decisions
  - the search space adapts automatically as parameters are removed

- Iterator-based pruner control
  - supports fixed and search-based iterators
  - multiple pruners can be evaluated per iteration
  - pruners are compared using KL divergence between prediction distributions

- Experiment orchestration
  - integration with **PyExperimenter** for running and tracking experiments
  - reproducible seeds and stored intermediate states

- Runner JSON for full reproducibility
  - each run exports a **runner JSON** that captures the full configuration and pruning steps
  - runs can be reproduced exactly by executing the runner file via `--runner`

- Artifacts for inspection and replay
  - all runs are stored under an artifacts directory
  - artifacts include the runner JSON per run and additional run metadata
  - the experiment database is stored in the artifacts folder

## CLI Parameters

### Required
- `--openml-id <int>`: OpenML dataset id.
- `--qt-pct <float>`: allowed quality loss in percent (`0 <= qt-pct < 100`).

### Optional
- `--target-col <str>`: name of the target column (optional).
- `--metric <ac|f1|auc>`: evaluation metric (default: `ac`).
- `--qt-avg <micro|macro>`: averaging mode for metrics (default: `macro`).
- `--split-pct <a,b,c>`: dataset split in percent for context/val/test (default: `60,20,20`, sum must be 100).

### Search / Control
- `--iterator <search|fixed|runner>`: iterator strategy (default: `search`).
- `--pruner <CSV>`: comma-separated list of pruners (default: `TBP,UP,SP`).
- `--pipeline-order <CSV>`: fixed pruner order, e.g. `TBP,SP,UP` (optional).
- `--prepruner <str>`: optional prepruner shortname.

### Explorer (interval search)
- `--explorer-min-intervals <int>`: minimum accepted intervals per seed (default: `3`).
- `--explorer-max-depth <int>`: maximum refinement depth (default: `2`).

### UP (unstructured interval pruner)
- `--up-attempts-per-width <int>`: attempts per interval width (default: `5`).
- `--up-num-seeds <int>`: number of seeds (default: `5`). *(if supported by your runner)*

### SP (structured interval pruner)
- `--sp-attempts-per-width <int>`: attempts per interval width (default: `5`).
- `--sp-num-seeds <int>`: number of seeds (default: `5`). *(if supported by your runner)*

### Runner mode
- `--runner <path.json>`: load complete configuration from runner JSON. If set, all other flags are ignored.

### Debug mode
- `--debug-print <bool>`: print debug messages or not.


## Installation

### Prerequisites

- Linux (tested on Ubuntu)
- Python 3 (including `pip` and `venv`)
- `make`

The required system packages can be installed with:

```bash
sudo apt install -y make python3 python3-pip python3-venv

Clone the Repository

```bash
git clone https://github.com/MerlinRoechert/tabpfn_pruner.git
cd tabpfn_pruner

Install Dependencies (CPU / GPU)

The project provides separate installation targets for CPU and GPU setups.
This mainly affects the installed PyTorch version.

CPU-only installation

```bash
make cpu

```bash
make gpu

Both targets automatically create a virtual Python environment (.venv) and install all required dependencies.

Activate the Virtual Environment

```bash
source .venv/bin/activate

To leave the virtual environment:

```bash
deactivate

Usage

After installation and activation of the virtual environment, the pruner can be started in two different ways.

1) Command Line Interface (CLI)

```bash
python src/tabpfn_pruner/cli.py <parameters>

To list all available parameters:

```bash
python src/tabpfn_pruner/cli.py --help

This mode is suitable for interactive runs and quick experiments.

2) Experimenter Runner

```bash
python src/tabpfn_pruner/experimenter_runner.py

The experimenter runner reads its configuration from:

```bash
config/tabpfn_pruning.yaml

This mode is intended for reproducible and automated experiments, especially when running multiple configurations or tracking results via the experimenter and artifact system.


## Extensions

The software architecture allows to extend the current pruner or iterators
- A base_iterator is used to control the pipeline. New iterators can enhire from this class
- A base_pruner is used to apply pruning to the TabPFN. New pruner strategies can be added and enhire from this class would allow to handle the pruner in an easier way with the iterator 