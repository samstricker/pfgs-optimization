"""Tests for the MLflow-backed data layer of PFGS Studio."""

# Pytest fixtures are injected by parameter name.
# pylint: disable=redefined-outer-name

import json

import mlflow
import pandas as pd
import pytest

from paretodo.studio import data
from paretodo.studio.config import SETTINGS


@pytest.fixture
def campaign(tmp_path):
    """A temporary tracking store with one run and two iterations."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    old = SETTINGS.tracking_uri
    SETTINGS.set_tracking_uri(uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    exp_id = client.create_experiment(
        "studio_test", artifact_location=str(tmp_path / "artifacts")
    )
    run = client.create_run(exp_id, run_name="test_run")
    run_id = run.info.run_id

    space = {
        "variables": [
            {
                "name": "x",
                "min": 0.0,
                "max": 1.0,
                "discretization": 0.1,
                "expected_error": 0.1,
            }
        ]
    }
    (tmp_path / "investigation_space.json").write_text(json.dumps(space))
    client.log_artifact(
        run_id, str(tmp_path / "investigation_space.json"), artifact_path="general"
    )
    for it, n in ((1, 2), (2, 3)):
        path = tmp_path / "experiments.csv"
        pd.DataFrame({"x": [0.1 * i for i in range(n)], "y": list(range(n))}).to_csv(
            path, index=False
        )
        client.log_artifact(run_id, str(path), artifact_path=f"Iteration_{it:03d}")
    yield exp_id, run_id
    SETTINGS.set_tracking_uri(old)


def test_listing(campaign):
    """Experiments, runs and iterations are discovered."""
    exp_id, run_id = campaign
    assert data.tracking_ok()[0]
    assert exp_id in [e["id"] for e in data.list_experiments()]
    assert [r.run_id for r in data.list_runs(exp_id)] == [run_id]
    assert data.list_iterations(run_id) == [1, 2]


def test_loading_and_labels(campaign):
    """CSV artifacts and labels load from the iteration folders."""
    _exp, run_id = campaign
    df = data.load_csv(run_id, 2, "experiments")
    assert df is not None and len(df) == 3
    assert data.load_csv(run_id, 2, "pareto") is None
    assert data.x_labels(run_id) == ["x"]
    assert data.y_labels(run_id, 2) == ["y"]


def test_log_iteration_csv(campaign):
    """The operator's batch is written back into the iteration."""
    _exp, run_id = campaign
    batch = pd.DataFrame({"RecipeID": [4, 7], "x": [0.2, 0.9]})
    data.log_iteration_csv(run_id, 2, "selected", batch)
    saved = data.load_csv(run_id, 2, "selected")
    assert saved is not None
    assert saved["RecipeID"].tolist() == [4, 7]
