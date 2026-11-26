from __future__ import annotations

import os
from typing import Any

from py_experimenter.experimenter import PyExperimenter

from app_config import AppConfigLoader
from experimenter_builder import ExperimenterBuilder
from experimenter_runner import ExperimenterRunner


def run_experiment_factory(app_config_path: str):
    """Return a run_experiment callable bound to the app config at the given path for use with PyExperimenter."""
    base_app_cfg = AppConfigLoader.load(app_config_path)
    builder = ExperimenterBuilder()
    def run_experiment(parameters, result_processor, custom_values) -> None:
        """Build the effective app config from PyExperimenter parameters and execute the run."""
        effective_app_cfg = builder.build_effective_app_cfg(
            base_app_cfg=base_app_cfg,
            parameters=parameters,
        )

        runner = ExperimenterRunner(
            app_cfg=effective_app_cfg,
            result_processor=result_processor,
        )
        runner.run(parameters)

    return run_experiment


def run_pyexperimenter(
    app_config_path: str,
    pyexperimenter_config_path: str,
    log_path: str,
) -> None:
    """Configure and execute a PyExperimenter run, filling its table from config and executing all experiments."""
    app_cfg = AppConfigLoader.load(app_config_path)
    builder = ExperimenterBuilder()

    effective_pyexp_path = builder.build_effective_pyexperimenter_config(
        app_cfg=app_cfg,
        pyexperimenter_config_path=pyexperimenter_config_path,
    )

    temp_created = effective_pyexp_path != pyexperimenter_config_path

    try:
        exp = PyExperimenter(
            experiment_configuration_file_path=effective_pyexp_path,
            log_file=log_path,
            use_codecarbon=False,
        )
        # Execute the existing queue without creating additional experiments.
        # exp.fill_table_from_config()
        exp.execute(run_experiment_factory(app_config_path), max_experiments=1)
    finally:
        if temp_created and os.path.exists(effective_pyexp_path):
            os.remove(effective_pyexp_path)
