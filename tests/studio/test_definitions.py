"""Investigation spaces and optimization problems edited as table rows."""

import json

import pytest

from paretodo.data_models import InvestigationSpace, OptimizationProblem
from paretodo.studio import definitions as defs

SPACE = {
    "variables": [
        {
            "name": "x1",
            "type": "continuous",
            "min": 0.0,
            "max": 10.0,
            "discretization": 0.5,
            "expected_error": 0.1,
        }
    ]
}
PROBLEM = {
    "problem": [
        {
            "var_name": "y",
            "minimize": False,
            "optimization_type": "objective",
            "lower_bound": None,
            "upper_bound": None,
        },
        {
            "var_name": "c",
            "minimize": True,
            "optimization_type": "constraint",
            "lower_bound": None,
            "upper_bound": 0.25,
        },
    ]
}


def test_round_trip_and_files_load_in_the_library(tmp_path):
    """Rows -> dict -> JSON gives files the library reads back unchanged."""
    space = defs.space_from_rows(defs.space_rows(SPACE))
    problem = defs.problem_from_rows(defs.problem_rows(PROBLEM), ["x1"])
    assert space == SPACE and problem == PROBLEM
    sp = defs.write_json(tmp_path / "a" / defs.SPACE_FILE, space)
    op = defs.write_json(tmp_path / "a" / defs.PROBLEM_FILE, problem)
    assert InvestigationSpace.from_json(sp).variables[0].discretization == 0.5
    assert OptimizationProblem.from_json(op).problem[1].upper_bound == 0.25
    assert defs.read_json(str(sp)) == json.loads(sp.read_text())


def test_table_strings_become_floats_and_blank_rows_are_ignored():
    """Typed-in values (strings, commas) are parsed; empty rows dropped."""
    rows = [
        {"name": " x ", "min": "1", "max": "2,5", "discretization": "0.5"},
        {"name": "", "min": None, "max": None, "discretization": None},
    ]
    var = defs.space_from_rows(rows)["variables"]
    assert var == [
        {
            "name": "x",
            "type": "continuous",
            "min": 1.0,
            "max": 2.5,
            "discretization": 0.5,
            "expected_error": None,
        }
    ]


@pytest.mark.parametrize(
    "rows, match",
    [
        ([], "at least one input"),
        ([{"name": "a", "min": 2, "max": 1, "discretization": 1}], "less than"),
        ([{"name": "a", "min": "x", "max": 1, "discretization": 1}], "number"),
        (
            [{"name": "a", "type": "discrete", "min": 0, "max": 1}],
            "at least two different values",
        ),
        (
            [{"name": "a", "min": 0, "max": 1, "discretization": 0.1}] * 2,
            "twice",
        ),
    ],
)
def test_space_errors(rows, match):
    """Invalid spaces give a readable error."""
    with pytest.raises(defs.DefinitionError, match=match):
        defs.space_from_rows(rows)


def test_blank_step_means_continuous():
    """Without a type or step an input is continuous (no grid)."""
    rows = [{"name": "a", "min": 0, "max": 1, "discretization": None}]
    var = defs.space_from_rows(rows)["variables"][0]
    assert var["type"] == "continuous" and var["discretization"] is None


def _axis(var, kind="objective", **kw):
    return {
        "var_name": var,
        "optimization_type": kind,
        "direction": "maximize",
        "lower_bound": None,
        "upper_bound": None,
        **kw,
    }


@pytest.mark.parametrize(
    "rows, match",
    [
        ([_axis("c", "constraint", upper_bound=1)], "at least one objective"),
        ([_axis("y"), _axis("c", "constraint")], "needs a lower or upper"),
        ([_axis("x1")], "is an input"),
        ([_axis("y", "magic")], "choose a type"),
        ([_axis("y"), _axis("y")], "two 'objective'"),
        ([_axis("y", lower_bound=2, upper_bound=1)], "less than"),
    ],
)
def test_problem_errors(rows, match):
    """Invalid problems give a readable error."""
    with pytest.raises(defs.DefinitionError, match=match):
        defs.problem_from_rows(rows, ["x1"])


def test_space_rows_with_types_round_trip():
    """Rows carry the type; values / categories come from the level cells."""
    rows = [
        {"name": "temp", "type": "continuous", "min": "20", "max": "40"},
        {
            "name": "volt",
            "type": "continuous",
            "min": "10",
            "max": "30",
            "discretization": "5",
        },
        # editor cells: one per value, blanks ignored, any order of entry
        {
            "name": "dose",
            "type": "discrete",
            "level-0": "25",
            "level-1": "10",
            "level-2": "",
            "level-3": "40",
            "min": "stale",
            "max": "stale",
        },
        {
            "name": "electrode",
            "type": "categorical",
            "level-0": "Fe",
            "level-1": " Al ",
            "level-2": "Cu",
            "expected_error": "9",
        },
    ]
    space = defs.space_from_rows(rows)
    var = space["variables"]
    assert [v["type"] for v in var] == [
        "continuous",
        "continuous",
        "discrete",
        "categorical",
    ]
    assert var[1]["discretization"] == 5.0
    assert var[2]["values"] == [10.0, 25.0, 40.0]
    assert var[3]["categories"] == ["Fe", "Al", "Cu"]
    back = defs.space_rows(space)
    assert back[2]["levels"] == [10.0, 25.0, 40.0]
    assert defs.space_from_rows(back) == space


def test_space_rows_type_errors():
    """Discrete needs two numeric values, categorical two categories."""
    with pytest.raises(defs.DefinitionError, match="two different values"):
        defs.space_from_rows(
            [{"name": "v", "type": "discrete", "level-0": "1", "level-1": "1"}]
        )
    with pytest.raises(defs.DefinitionError, match="number"):
        defs.space_from_rows(
            [{"name": "v", "type": "discrete", "level-0": "1", "level-1": "x"}]
        )
    with pytest.raises(defs.DefinitionError, match="two categories"):
        defs.space_from_rows([{"name": "e", "type": "categorical", "level-0": "a"}])
