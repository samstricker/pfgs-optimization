"""Tests for the pure analysis helpers behind PFGS Studio."""

import numpy as np
import pandas as pd
import pytest

from paretodo.studio import analysis as an


def test_parse_objective_variants():
    """Objective column names are parsed into direction, kind and variable."""
    obj = an.parse_objective("obj:max(μ(product_concentration))")
    assert obj is not None
    assert (obj.direction, obj.kind, obj.var) == ("max", "μ", "product_concentration")
    assert not obj.minimize

    sig = an.parse_objective("obj:min(σ(y1))")
    assert sig is not None and sig.minimize and sig.kind == "σ" and sig.var == "y1"

    plain = an.parse_objective("obj:max(y2)")
    assert plain is not None and plain.kind is None and plain.var == "y2"

    assert an.parse_objective("product_concentration") is None


def test_pretty_labels():
    """Pretty labels use symbols and direction arrows."""
    assert an.pretty("obj:max(P(purity))") == "P(purity) ↑"
    assert an.pretty("temperature") == "temperature"


def test_non_dominated_mask():
    """Dominated rows are removed (minimisation)."""
    pts = np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0], [3.0, 3.0]])
    assert an.non_dominated_mask(pts).tolist() == [True, True, True, False]


def test_to_minimization_flips_max_objectives():
    """Maximised objectives are negated."""
    df = pd.DataFrame({"obj:max(μ(y))": [1.0, 2.0], "obj:min(σ(y))": [0.5, 0.1]})
    mat = an.to_minimization(df, an.objectives(df))
    assert mat.tolist() == [[-1.0, 0.5], [-2.0, 0.1]]


def test_staircase_returns_natural_units():
    """The attainment line passes through every non-dominated point."""
    df = pd.DataFrame(
        {"obj:max(μ(y))": [1.0, 2.0, 3.0, 1.5], "obj:max(σ(y))": [3.0, 2.0, 1.0, 1.0]}
    )
    ox, oy = an.objectives(df)
    xs, ys = an.staircase_2d(df, ox, oy)
    pairs = set(zip(xs.tolist(), ys.tolist()))
    assert {(1.0, 3.0), (2.0, 2.0), (3.0, 1.0)} <= pairs
    assert (1.5, 1.0) not in pairs


def test_hypervolume_better_front_is_larger():
    """A front that dominates another has a larger shared-bounds hypervolume."""
    worse = pd.DataFrame({"obj:max(μ(y))": [1.0, 2.0], "obj:min(σ(y))": [1.0, 2.0]})
    better = pd.DataFrame({"obj:max(μ(y))": [1.5, 2.5], "obj:min(σ(y))": [0.5, 1.5]})
    objs = an.objectives(worse)
    bounds = an.common_bounds([worse, better], objs)
    assert an.hypervolume(better, objs, bounds) > an.hypervolume(worse, objs, bounds)


def test_apply_requirements_open_bounds():
    """None means unbounded on that side."""
    df = pd.DataFrame({"a": [0.0, 0.5, 1.0]})
    assert an.apply_requirements(df, {"a": [0.4, None]}).tolist() == [False, True, True]
    assert an.apply_requirements(df, {"a": [None, 0.6]}).tolist() == [True, True, False]
    assert an.apply_requirements(df, {"missing": [0, 1]}).all()


def test_experiment_provenance():
    """Each experiment is attributed to the iteration where it first appeared."""
    it1 = pd.DataFrame({"x": [1.0, 2.0], "y": [0.1, 0.2]})
    it2 = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [0.1, 0.2, 0.3]})
    origin = an.experiment_provenance({1: it1, 2: it2}, ["x"])
    assert origin.tolist() == [1, 1, 2]


def test_best_observed_and_constraints():
    """Best measured objective and constraint satisfaction counts."""
    exp = pd.DataFrame({"y": [1.0, 3.0, 2.0], "c": [0.5, 0.9, 1.2]})
    problem = {
        "problem": [
            {"var_name": "y", "minimize": False, "optimization_type": "objective"},
            {
                "var_name": "c",
                "minimize": False,
                "optimization_type": "constraint",
                "lower_bound": None,
                "upper_bound": 1.0,
            },
        ]
    }
    assert an.best_observed(exp, problem) == [
        {"var": "y", "minimize": False, "best": 3.0}
    ]
    cons = an.constraint_satisfaction(exp, problem)
    assert cons[0]["n_ok"] == 2 and cons[0]["n"] == 3


@pytest.mark.parametrize(
    "value,expected",
    [(None, "—"), (float("nan"), "—"), (0.5, "0.5"), (123456.0, "1.235e+05")],
)
def test_fmt(value, expected):
    """Compact number formatting."""
    assert an.fmt(value) == expected
