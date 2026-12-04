"""Helpers shared by pages."""

from __future__ import annotations

import time
from typing import Optional

import pandas as pd
from dash import dcc, html

from .. import data
from ..components import empty_state


def unpack(
    context: Optional[dict],
) -> tuple[Optional[str], Optional[str], Optional[int]]:
    """(experiment_id, run_id, iteration) from the ctx store."""
    context = context or {}
    return context.get("experiment"), context.get("run"), context.get("iteration")


def sel_key(run_id: Optional[str], iteration: Optional[int]) -> str:
    """Key into the selection store."""
    return f"{run_id}:{iteration}"


def no_context() -> html.Div:
    """Placeholder when nothing is selected."""
    return empty_state(
        "No run selected",
        [
            "Pick an experiment and run in the bar above, or start a new campaign from ",
            dcc.Link("Settings", href="/settings"),
            ".",
        ],
        icon_name="database",
    )


def run_label(run_id: Optional[str]) -> str:
    """Display name of a run."""
    run = data.get_run(run_id) if run_id else None
    return run.info.run_name if run is not None else "—"


def toast(title: str, body: str = "", tone: str = "") -> dict:
    """Payload for the toast store."""
    return {"title": title, "body": body, "tone": tone, "id": time.time()}


def experiments_by_iteration(run_id: str) -> dict[int, pd.DataFrame]:
    """experiments.csv of every iteration."""
    out = {}
    for it in data.list_iterations(run_id):
        df = data.load_csv(run_id, it, "experiments")
        if df is not None:
            out[it] = df
    return out


def problem_axes(run_id: str) -> list[dict]:
    """Axes of the optimization problem."""
    return (data.optimization_problem(run_id) or {}).get("problem", [])
