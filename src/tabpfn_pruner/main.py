from __future__ import annotations

import os
from copy import deepcopy

from app_config import AppConfigLoader
from config_resolver import ConfigResolver
from constants import ExecutionBackend, RunMode
from experimenter import run_pyexperimenter
from openml_task_builder import OpenMLTaskBuilder
from paths import PROJECT_ROOT, project_path
from restore_executer import RestoreExecuter
from run_executer import RunExecuter


def main() -> None:
    """Entry point that loads the app config and dispatches to the appropriate execution backend or run mode."""
    os.chdir(PROJECT_ROOT)
    print("Start")

    project_path("artifacts", "db").mkdir(parents=True, exist_ok=True)
    project_path("artifacts", "runs").mkdir(parents=True, exist_ok=True)

    config_path = project_path("config", "config.yml")
    app_cfg = AppConfigLoader.load(str(config_path))

    if app_cfg.start.mode == RunMode.RESTORE:
        restore_path = app_cfg.start.restore_path
        if restore_path is None:
            raise ValueError("mode='restore' requires restore_path.")

        cfg = ConfigResolver().resolve(app_cfg)
        RestoreExecuter(cfg).restore(restore_path=restore_path)
        return

    if app_cfg.execution.backend == ExecutionBackend.LOCAL:
        if app_cfg.start.mode == RunMode.TABARENA:
            suite_id = app_cfg.start.tabarena_suite_id
            if suite_id is None:
                raise ValueError("mode='tabarena' requires tabarena_suite_id.")

            task_ids = OpenMLTaskBuilder().get_task_ids_from_suite(suite_id)

            for task_id in task_ids:
                single_app_cfg = deepcopy(app_cfg)
                single_app_cfg.start.openml_task_id = int(task_id)

                cfg = ConfigResolver().resolve(single_app_cfg)
                RunExecuter().run(cfg)

            return

        cfg = ConfigResolver().resolve(app_cfg)
        RunExecuter().run(cfg)
        return

    if app_cfg.execution.backend == ExecutionBackend.PY_EXPERIMENTER:
        experiment_file = app_cfg.execution.baseline_config if app_cfg.run.baseline_only else "tabpfn_pruning.yml"
        pyexp_cfg_path = project_path("config", experiment_file)
        log_path = project_path("artifacts", "py-experimenter.log")

        run_pyexperimenter(
            app_config_path=str(config_path),
            pyexperimenter_config_path=str(pyexp_cfg_path),
            log_path=str(log_path),
        )
        return

    raise ValueError(f"Unknown backend: {app_cfg.execution.backend!r}")


if __name__ == "__main__":
    main()
