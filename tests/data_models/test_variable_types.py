"""Tests for variable types (continuous / discrete / categorical)."""

import numpy as np
import pytest

from paretodo import InvestigationSpace, InvestigationSpaceVariable

SPACE = {
    "variables": [
        {"name": "temp", "type": "continuous", "min": 20.0, "max": 40.0},
        {
            "name": "volt",
            "type": "continuous",
            "min": 10.0,
            "max": 30.0,
            "discretization": 5.0,
        },
        {"name": "dose", "type": "discrete", "values": [40, 10, 15, 25]},
        {"name": "electrode", "type": "categorical", "categories": ["Fe", "Al", "Cu"]},
    ]
}


def test_types_are_read_and_written():
    """Declared types survive a dict round trip; discrete values are sorted."""
    space = InvestigationSpace.from_dict(SPACE)
    assert [v.var_type for v in space.variables] == [
        "continuous",
        "continuous",
        "discrete",
        "categorical",
    ]
    dose = space.variables[2]
    assert dose.values == (10.0, 15.0, 25.0, 40.0)
    assert (dose.min, dose.max, dose.discretization) == (10.0, 40.0, None)
    assert space.categorical_dims == [3]
    assert InvestigationSpace.from_dict(space.as_dict()) == space


def test_old_files_without_type_still_load():
    """No type: a step means continuous with a step, categories categorical."""
    space = InvestigationSpace.from_dict(
        {
            "variables": [
                {
                    "name": "v",
                    "min": 10.0,
                    "max": 30.0,
                    "discretization": 5.0,
                    "expected_error": 0.0,
                },
                {
                    "name": "d",
                    "type": "discrete",
                    "min": 0.0,
                    "max": 1.0,
                    "discretization": 0.5,
                    "expected_error": None,
                },
                {"name": "x", "values": [1, 2]},
            ]
        }
    )
    assert [v.var_type for v in space.variables] == [
        "continuous",
        "continuous",
        "discrete",
    ]
    assert space.variables[1].discretization == 0.5


def test_round_snaps_every_type():
    """Step, nearest listed value and nearest code; no step only clips."""
    space = InvestigationSpace.from_dict(SPACE)
    out = space.round(np.array([[25.37, 12.6, 19.0, 1.6], [50.0, 31.0, 33.0, -1.0]]))
    np.testing.assert_allclose(out, [[25.37, 15.0, 15.0, 2.0], [40.0, 30.0, 40.0, 0.0]])


@pytest.mark.parametrize(
    "var",
    [
        {"name": "d", "type": "discrete", "min": 0.0, "max": 1.0},
        {"name": "d", "type": "discrete", "values": [3, 3]},
        {"name": "d", "type": "discrete", "values": ["a", "b"]},
        {"name": "c", "type": "categorical"},
        {"name": "c", "type": "categorical", "categories": ["only"]},
        {"name": "x", "type": "ordinal", "min": 0.0, "max": 1.0},
    ],
)
def test_invalid_typed_variables(var):
    """Missing values / categories or an unknown type is rejected."""
    with pytest.raises(ValueError):
        InvestigationSpace.from_dict({"variables": [var]})


def test_encode_decode_categories():
    """Labels map to integer codes and back; unknown labels are rejected."""
    var = InvestigationSpaceVariable.categorical("e", ["Fe", "Al"])
    assert var.encode(["Al", "Fe", " Al "]).tolist() == [1.0, 0.0, 1.0]
    assert var.decode([0.0, 1.0, 0.8]).tolist() == ["Fe", "Al", "Al"]
    with pytest.raises(ValueError):
        var.encode(["Cu"])


def test_meshgrid_uses_listed_levels():
    """Discrete and categorical axes use their levels instead of a linspace."""
    space = InvestigationSpace.from_dict(SPACE)
    mesh, _ = space.create_meshgrid(points_per_dim=3)
    assert sorted(set(mesh[:, 2])) == [10.0, 15.0, 25.0, 40.0]
    assert sorted(set(mesh[:, 3])) == [0.0, 1.0, 2.0]
    assert len(mesh) == 3 * 3 * 4 * 3
