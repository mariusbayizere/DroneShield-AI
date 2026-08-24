"""Smoke test for local MLflow tracking (no cloud dependency)."""

from __future__ import annotations

from src.common.tracking import get_mlflow_run


def test_local_mlflow_run_logs_metric(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with get_mlflow_run("phase0-smoke-test") as run:
        import mlflow

        mlflow.log_metric("dummy_accuracy", 1.0)
        run_id = run.info.run_id

    assert run_id is not None
    # Local SQLite tracking store should have been created under the cwd.
    assert (tmp_path / "mlflow.db").exists()
