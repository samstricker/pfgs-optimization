"""Investigation spaces and optimization problems as editable table rows.

The Settings page edits both definitions in tables; this module converts
between those rows and the JSON files the library reads, and validates them
with the library's own data models so a saved file always loads.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

from paretodo.data_models import (
    InvestigationSpace,
    OptimizationAxis,
    OptimizationProblem,
)

SPACE_FILE = "investigation_space.json"
PROBLEM_FILE = "optimization_problem.json"
DESIGN_FILE = "initial_design.csv"
MODEL_FILE = "insilico_model.json"

SPACE_COLUMNS = [
    "name",
    "type",
    "min",
    "max",
    "discretization",
    "expected_error",
    "levels",
]
VAR_TYPES = {
    "continuous": "Continuous",
    "discrete": "Discrete (list)",
    "categorical": "Categorical",
}
#: Editor cells holding one value of a discrete / categorical input each.
LEVEL_PREFIX = "level-"
PROBLEM_COLUMNS = [
    "var_name",
    "optimization_type",
    "direction",
    "lower_bound",
    "upper_bound",
]
OPT_TYPES = {
    "objective": "Objective (predicted mean μ)",
    "standard_deviation": "Uncertainty σ of an output",
    "robustness": "Robust objective",
    "expected_improvement": "Expected improvement",
    "constraint": "Constraint (needs a bound)",
}
DIRECTIONS = {"maximize": "Maximize", "minimize": "Minimize"}


class DefinitionError(ValueError):
    """The table does not describe a valid space / problem."""


# --- helpers ---------------------------------------------------------------
def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def _number(value: Any, what: str, required: bool = True) -> Optional[float]:
    if _blank(value):
        if required:
            raise DefinitionError(f"{what} is empty.")
        return None
    try:
        out = float(str(value).strip().replace(",", "."))
    except ValueError as exc:
        raise DefinitionError(f"{what} must be a number, got {value!r}.") from exc
    if not math.isfinite(out):
        raise DefinitionError(f"{what} must be a finite number.")
    return out


def _rows(rows: Optional[list[dict]]) -> list[dict]:
    """Rows that are not completely empty."""
    return [r for r in rows or [] if any(not _blank(v) for v in r.values())]


# --- investigation space ---------------------------------------------------
def _var_type(var: dict) -> str:
    """Declared type of a variable dict / row, or the one implied by its fields."""
    if not _blank(var.get("type")):
        return str(var["type"])
    if var.get("categories"):
        return "categorical"
    if var.get("values"):
        return "discrete"
    return "continuous"


def space_rows(space: Optional[dict]) -> list[dict]:
    """Table rows for an investigation-space dict.

    Discrete values and categories go to ``levels`` (a list, one editor field
    each); a ``discrete`` entry without values (older files) is shown as a
    continuous input with a step.
    """
    rows = []
    for v in (space or {}).get("variables", []):
        var_type = _var_type(v)
        levels = v.get("values") if var_type == "discrete" else v.get("categories")
        if var_type == "discrete" and not levels:
            var_type = "continuous"
        row = {
            "name": v.get("name"),
            "type": var_type,
            "min": None,
            "max": None,
            "discretization": None,
            "expected_error": v.get("expected_error"),
            "levels": [],
        }
        if var_type == "continuous":
            row.update(min=v.get("min"), max=v.get("max"))
            row["discretization"] = v.get("discretization")
        else:
            row["levels"] = list(levels or [])
        if var_type == "categorical":
            row["expected_error"] = None
        rows.append(row)
    return rows


def row_levels(row: dict) -> list:
    """The level values of a row: ``levels`` / ``values`` / ``categories``
    (a list or a comma-separated string) or the ``level-<i>`` editor cells."""
    cells = sorted(
        (int(k[len(LEVEL_PREFIX) :]), v)
        for k, v in row.items()
        if isinstance(k, str)
        and k.startswith(LEVEL_PREFIX)
        and k[len(LEVEL_PREFIX) :].isdigit()
    )
    if cells:
        return [v for _i, v in cells]
    for key in ("levels", "values", "categories"):
        value = row.get(key)
        if isinstance(value, (list, tuple)):
            return list(value)
        if not _blank(value):
            return str(value).split(",")
    return []


def _clean_levels(row: dict) -> list[str]:
    return [str(v).strip() for v in row_levels(row) if not _blank(v)]


def _variable_from_row(row: dict, name: str) -> dict:
    """Variable dict (JSON form) of one table row; raises DefinitionError."""
    var_type = _var_type(row)
    if var_type not in VAR_TYPES:
        raise DefinitionError(f"'{name}': choose a type ({', '.join(VAR_TYPES)}).")
    error = _number(
        row.get("expected_error"), f"'{name}' expected error", required=False
    )
    if var_type == "categorical":
        categories = _clean_levels(row)
        if len(categories) < 2:
            raise DefinitionError(
                f"'{name}' is categorical: enter at least two categories."
            )
        return {"name": name, "type": var_type, "categories": categories}
    if var_type == "discrete":
        values = [_number(v, f"'{name}' value") for v in _clean_levels(row)]
        if len(set(values)) < 2:
            raise DefinitionError(
                f"'{name}' is discrete: enter at least two different values."
            )
        return {
            "name": name,
            "type": var_type,
            "values": values,
            "expected_error": error,
        }
    step = _number(row.get("discretization"), f"'{name}' step", required=False)
    if step is not None and step <= 0:
        raise DefinitionError(f"'{name}' step must be positive.")
    return {
        "name": name,
        "type": var_type,
        "min": _number(row.get("min"), f"'{name}' min"),
        "max": _number(row.get("max"), f"'{name}' max"),
        "discretization": step,
        "expected_error": error,
    }


def space_from_rows(rows: Optional[list[dict]]) -> dict:
    """Validated investigation-space dict from table rows."""
    rows = _rows(rows)
    if not rows:
        raise DefinitionError("The investigation space needs at least one input.")
    variables, seen = [], set()
    for i, row in enumerate(rows, start=1):
        name = str(row.get("name") or "").strip()
        if not name:
            raise DefinitionError(f"Input {i}: the name is empty.")
        if name in seen:
            raise DefinitionError(f"Input '{name}' appears twice.")
        seen.add(name)
        variables.append(_variable_from_row(row, name))
    try:
        space = InvestigationSpace.from_dict({"variables": variables})
    except (TypeError, ValueError) as exc:
        raise DefinitionError(str(exc)) from exc
    return space.as_dict()


# --- optimization problem --------------------------------------------------
def problem_rows(problem: Optional[dict]) -> list[dict]:
    """Table rows for an optimization-problem dict."""
    return [
        {
            "var_name": a.get("var_name"),
            "optimization_type": a.get("optimization_type"),
            "direction": "minimize" if a.get("minimize") else "maximize",
            "lower_bound": a.get("lower_bound"),
            "upper_bound": a.get("upper_bound"),
        }
        for a in (problem or {}).get("problem", [])
    ]


def problem_from_rows(
    rows: Optional[list[dict]], inputs: Optional[list[str]] = None
) -> dict:
    """Validated optimization-problem dict from table rows.

    ``inputs`` (the investigation-space names) may not be used as outputs.
    """
    rows = _rows(rows)
    axes = []
    for i, row in enumerate(rows, start=1):
        var = str(row.get("var_name") or "").strip()
        kind = str(row.get("optimization_type") or "").strip()
        if not var:
            raise DefinitionError(f"Row {i}: the output name is empty.")
        if kind not in OPT_TYPES:
            raise DefinitionError(f"'{var}': choose a type ({', '.join(OPT_TYPES)}).")
        if inputs and var in inputs:
            raise DefinitionError(
                f"'{var}' is an input of the investigation space, not an output."
            )
        lo = _number(row.get("lower_bound"), f"'{var}' lower bound", required=False)
        hi = _number(row.get("upper_bound"), f"'{var}' upper bound", required=False)
        if kind == "constraint" and lo is None and hi is None:
            raise DefinitionError(
                f"Constraint on '{var}' needs a lower or upper bound."
            )
        axis = {
            "var_name": var,
            "minimize": row.get("direction") == "minimize",
            "optimization_type": kind,
            "lower_bound": lo,
            "upper_bound": hi,
        }
        try:
            OptimizationAxis(**axis)
        except (TypeError, ValueError) as exc:
            raise DefinitionError(f"'{var}': {exc}") from exc
        axes.append(axis)
    kinds = [a["optimization_type"] for a in axes]
    if not any(k != "constraint" for k in kinds):
        raise DefinitionError("The problem needs at least one objective.")
    keys = [(a["var_name"], a["optimization_type"]) for a in axes]
    dup = {k for k in keys if keys.count(k) > 1}
    if dup:
        var, kind = sorted(dup)[0]
        raise DefinitionError(f"'{var}' has two '{kind}' rows.")
    OptimizationProblem([OptimizationAxis(**a) for a in axes])
    return {"problem": axes}


# --- files -------------------------------------------------------------------
def read_json(path: Optional[str]) -> Optional[dict]:
    """JSON file contents, or None if missing / unreadable."""
    if not path:
        return None
    try:
        return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, content: dict) -> Path:
    """Write ``content`` as pretty JSON, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=4), encoding="utf-8")
    return path
