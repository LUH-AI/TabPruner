from __future__ import annotations

import os
os.environ["CODECARBON_LOG_LEVEL"] = "CRITICAL"

import uuid
import tempfile
from datetime import datetime

from py_experimenter.experimenter import PyExperimenter
from experimenter import ExperimentRunner


def get_project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _create_temp_config_with_run_id(project_root: str) -> str:
    src_cfg = os.path.join(project_root, "config", "tabpfn_pruning.yml")
    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:8]}"

    with open(src_cfg, "r", encoding="utf-8") as f:
        content = f.read()

    if "__AUTO__" not in content:
        raise RuntimeError(
            "In der YAML fehlt der Platzhalter '__AUTO__' für run_id. "
            "Bitte in keyfields hinzufügen: run_id: { type: VARCHAR(64), values: ['__AUTO__'] }"
        )

    content = content.replace("__AUTO__", run_id)

    fd, dst_cfg = tempfile.mkstemp(prefix=f"tabpfn_pruning_{run_id}_", suffix=".yml")
    os.close(fd)

    with open(dst_cfg, "w", encoding="utf-8") as f:
        f.write(content)

    return dst_cfg


def run_experiment(parameters, result_processor, custom_config):
    ExperimentRunner(parameters, result_processor).run()


def main() -> None:
    project_root = get_project_root()
    os.chdir(project_root)

    artifacts_dir = os.path.join(project_root, "artifacts")
    os.makedirs(os.path.join(artifacts_dir, "db"), exist_ok=True)
    os.makedirs(os.path.join(artifacts_dir, "runs"), exist_ok=True)

    cfg_path = _create_temp_config_with_run_id(project_root)

    try:
        exp = PyExperimenter(
            experiment_configuration_file_path=cfg_path,
            log_file=os.path.join(artifacts_dir, "py-experimenter.log"),
            use_codecarbon=False,
        )
        exp.fill_table_from_config()
        exp.execute(run_experiment)
    finally:
        try:
            os.remove(cfg_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
