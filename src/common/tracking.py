"""Local MLflow experiment-tracking helper (no cloud dependency).

All training/eval scripts should call `get_mlflow_run` (or use
`mlflow.start_run` directly after calling `configure_mlflow`) so that every
experiment lands in the same local `mlruns/` store regardless of which
module or CWD invoked it.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from src.common.config import Config, load_config


def configure_mlflow(cfg: Config | None = None) -> None:
    """Point MLflow at the project's local file-based tracking store."""
    import mlflow

    cfg = cfg or load_config()
    mlflow.set_tracking_uri(cfg.project.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.project.mlflow_experiment)


@contextmanager
def get_mlflow_run(run_name: str, cfg: Config | None = None) -> Iterator[object]:
    """Context manager yielding an active local MLflow run."""
    import mlflow

    configure_mlflow(cfg)
    with mlflow.start_run(run_name=run_name) as run:
        yield run
