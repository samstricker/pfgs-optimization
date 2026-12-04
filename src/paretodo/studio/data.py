"""Read-side access to PFGS campaigns stored in MLflow.

Everything the UI shows comes through this module. Artifacts on a local file
store are read in place; remote artifacts are downloaded once into the cache.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlparse

import mlflow
import pandas as pd

from .config import SETTINGS

ITERATION_RE = re.compile(r"^Iteration_(\d+)$")

ARTIFACTS = {
    "experiments": "experiments.csv",
    "meshgrid": "meshgrid_predictions.csv",
    "meshgrid_std": "meshgrid_std.csv",
    "pareto": "pareto_front_predictions.csv",
    "selected": "selected_recipes.csv",
    "manufacturing": "manufacturing_front_predictions.csv",
    "pareto_convergence": "pareto_front_convergence.csv",
    "manufacturing_convergence": "manufacturing_front_convergence.csv",
}


def iteration_folder(iteration: int) -> str:
    """Artifact folder name used by ``MlFlowLogger``."""
    return f"Iteration_{int(iteration):03d}"


@dataclass(frozen=True)
class RunInfo:
    """Light-weight description of a run."""

    run_id: str
    name: str
    status: str
    start_time: int
    experiment_id: str
    tags: dict


def client() -> mlflow.tracking.MlflowClient:
    """MLflow client bound to the current tracking URI."""
    return mlflow.tracking.MlflowClient(tracking_uri=SETTINGS.tracking_uri)


def tracking_ok() -> tuple[bool, str]:
    """Check whether the tracking backend is reachable."""
    try:
        client().search_experiments(max_results=1)
        return True, "connected"
    except Exception as exc:  # pylint: disable=broad-except
        return False, str(exc).splitlines()[0][:200]


def list_experiments() -> list[dict[str, Any]]:
    """All non-deleted experiments, newest first."""
    try:
        exps = client().search_experiments()
    except Exception:  # pylint: disable=broad-except
        return []
    out = []
    for exp in exps:
        if exp.lifecycle_stage != "active":
            continue
        out.append(
            {
                "id": exp.experiment_id,
                "name": exp.name,
                "created": exp.creation_time or 0,
            }
        )
    out.sort(key=lambda e: e["created"], reverse=True)
    return out


def list_runs(experiment_id: str) -> list[RunInfo]:
    """Runs of an experiment, newest first."""
    if not experiment_id:
        return []
    try:
        runs = client().search_runs(
            experiment_ids=[experiment_id], order_by=["attributes.start_time DESC"]
        )
    except Exception:  # pylint: disable=broad-except
        return []
    return [
        RunInfo(
            run_id=r.info.run_id,
            name=r.info.run_name or r.info.run_id[:8],
            status=r.info.status,
            start_time=r.info.start_time or 0,
            experiment_id=r.info.experiment_id,
            tags=dict(r.data.tags),
        )
        for r in runs
    ]


def get_run(run_id: str):
    """Full MLflow run object or None."""
    if not run_id:
        return None
    try:
        return client().get_run(run_id)
    except Exception:  # pylint: disable=broad-except
        return None


def _local_artifact_root(run_id: str) -> Optional[Path]:
    run = get_run(run_id)
    if run is None:
        return None
    uri = run.info.artifact_uri
    parsed = urlparse(uri)
    if parsed.scheme in ("", "file"):
        path = Path(unquote(parsed.path if parsed.scheme else uri))
        return path
    return None


def artifact_root(run_id: str, refresh: bool = False) -> Optional[Path]:
    """Local directory holding the run's artifacts (downloading if remote)."""
    local = _local_artifact_root(run_id)
    if local is not None:
        return local if local.exists() else None
    dst = SETTINGS.cache_dir / run_id
    if refresh and dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    if not dst.exists():
        try:
            dst.mkdir(parents=True, exist_ok=True)
            client().download_artifacts(run_id, "", str(dst))
        except Exception:  # pylint: disable=broad-except
            return None
    return dst


def list_iterations(run_id: str) -> list[int]:
    """Iteration numbers present in a run (ascending)."""
    root = artifact_root(run_id)
    if root is None or not root.exists():
        return []
    its = []
    for child in root.iterdir():
        match = ITERATION_RE.match(child.name)
        if child.is_dir() and match:
            its.append(int(match.group(1)))
    return sorted(its)


def artifact_path(run_id: str, iteration: Optional[int], kind: str) -> Optional[Path]:
    """Local path of an artifact if it exists."""
    root = artifact_root(run_id)
    if root is None:
        return None
    if iteration is None:
        path = root / "general" / kind
    else:
        path = root / iteration_folder(iteration) / ARTIFACTS.get(kind, kind)
    return path if path.exists() else None


@lru_cache(maxsize=256)
def _read_csv_cached(path: str, mtime: float) -> pd.DataFrame:  # noqa: ARG001
    del mtime
    return pd.read_csv(path)


def load_csv(
    run_id: str, iteration: Optional[int], kind: str
) -> Optional[pd.DataFrame]:
    """Load an iteration artifact as a DataFrame (copy) or None."""
    if not run_id or iteration is None:
        return None
    path = artifact_path(run_id, iteration, kind)
    if path is None:
        return None
    try:
        df = _read_csv_cached(str(path), os.path.getmtime(path)).copy()
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None
    for col in df.columns:
        if col != "RecipeID" and pd.api.types.is_integer_dtype(df[col]):
            df[col] = df[col].astype(float)
    return df


def load_json(run_id: str, name: str) -> Optional[dict]:
    """Load a JSON file from the run's ``general`` folder."""
    if not run_id:
        return None
    path = artifact_path(run_id, None, name)
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def investigation_space(run_id: str) -> Optional[dict]:
    """Investigation space as plain dict."""
    return load_json(run_id, "investigation_space.json")


def optimization_problem(run_id: str) -> Optional[dict]:
    """Optimization problem as plain dict."""
    return load_json(run_id, "optimization_problem.json")


def x_labels(run_id: str) -> list[str]:
    """Input variable names for the run."""
    space = investigation_space(run_id) or {}
    return [v["name"] for v in space.get("variables", [])]


def categories(run_id: str) -> dict[str, list[str]]:
    """Category labels of the run's categorical inputs (``{name: labels}``)."""
    return categories_of(investigation_space(run_id))


def categories_of(space: Optional[dict]) -> dict[str, list[str]]:
    """Category labels of the categorical inputs of an investigation-space dict."""
    return {
        v["name"]: [str(c) for c in v["categories"]]
        for v in (space or {}).get("variables", [])
        if v.get("categories")
    }


def y_labels(run_id: str, iteration: Optional[int] = None) -> list[str]:
    """Output names: experiment columns that are not inputs."""
    xs = x_labels(run_id)
    its = list_iterations(run_id)
    if iteration is None and its:
        iteration = its[-1]
    exp = load_csv(run_id, iteration, "experiments")
    if exp is None:
        problem = optimization_problem(run_id) or {}
        names: list[str] = []
        for axis in problem.get("problem", []):
            if axis["var_name"] not in names:
                names.append(axis["var_name"])
        return names
    return [c for c in exp.columns if c not in xs and c != "RecipeID"]


def run_metrics_history(run_id: str) -> dict[str, list[tuple[int, float]]]:
    """All logged metric histories of a run."""
    run = get_run(run_id)
    if run is None:
        return {}
    out = {}
    for key in run.data.metrics:
        try:
            hist = client().get_metric_history(run_id, key)
        except Exception:  # pylint: disable=broad-except
            continue
        out[key] = [(m.step, m.value) for m in hist]
    return out


# ---------------------------------------------------------------------------
# Write side (small, operator-triggered actions)
# ---------------------------------------------------------------------------


def log_iteration_csv(run_id: str, iteration: int, kind: str, df: pd.DataFrame) -> None:
    """Write a DataFrame into an iteration folder of an existing run."""
    name = ARTIFACTS.get(kind, kind)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        df.to_csv(path, index=False)
        client().log_artifact(
            run_id, str(path), artifact_path=iteration_folder(iteration)
        )
    if _local_artifact_root(run_id) is None:
        artifact_root(run_id, refresh=True)
    _read_csv_cached.cache_clear()


def clear_caches() -> None:
    """Forget cached artifact reads (e.g. after switching stores)."""
    _read_csv_cached.cache_clear()


def count_experiments_sqlite(path: Path) -> Optional[int]:
    """Number of active experiments in a sqlite MLflow store (cheap, read-only)."""
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1)
        try:
            row = con.execute(
                "SELECT COUNT(*) FROM experiments WHERE lifecycle_stage = 'active'"
            ).fetchone()
        finally:
            con.close()
        return int(row[0])
    except sqlite3.Error:
        return None


def set_tag(run_id: str, key: str, value: str) -> None:
    """Set a tag on a run."""
    client().set_tag(run_id, key, value)
