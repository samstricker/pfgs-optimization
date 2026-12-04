"""In-silico labs and LHS designs."""

import numpy as np
import pandas as pd
import pytest

from paretodo.studio import insilico

SPACE_2D = {
    "variables": [
        {"name": "temperature", "min": 30.0, "max": 40.0, "discretization": 0.1},
        {"name": "ph_value", "min": 6.0, "max": 8.0, "discretization": 0.01},
    ]
}


def test_lhs_design_in_bounds_and_snapped():
    """One sample per stratum, inside the bounds, on the discretization grid."""
    df = insilico.lhs_design(SPACE_2D, 8, seed=3)
    assert list(df.columns) == ["temperature", "ph_value"] and len(df) == 8
    assert df["temperature"].between(30, 40).all()
    assert df["ph_value"].between(6, 8).all()
    assert np.allclose(
        (df["temperature"] - 30) / 0.1, np.round((df["temperature"] - 30) / 0.1)
    )
    strata = np.floor((df["temperature"] - 30) / 10 * 8).clip(0, 7)
    assert strata.nunique() >= 7  # snapping may merge at most one boundary
    assert insilico.lhs_design(SPACE_2D, 8, seed=3).equals(df)


def test_himmelblau_matches_known_values():
    """Centre of the space maps to (0, 0) in the benchmark's domain."""
    x = pd.DataFrame({"temperature": [35.0], "ph_value": [7.0]})
    out = insilico.simulate({"model": "himmelblau"}, x, SPACE_2D)
    hb = np.exp(8 - 0.01 * ((0 - 11) ** 2 + (0 - 7) ** 2))
    bt = ((np.sin(0) + 9.0) / 79.4 + 1.0) * 1720
    assert out.iloc[0]["product_concentration"] == pytest.approx(hb)
    assert out.iloc[0]["side_product_concentration"] == pytest.approx(bt)


def test_simulate_rejects_bad_inputs():
    """Missing columns and wrong dimensionality give a clear error."""
    with pytest.raises(insilico.SimulationError):
        insilico.simulate({"model": "himmelblau"}, pd.DataFrame({"a": [1]}), SPACE_2D)
    space3 = {"variables": SPACE_2D["variables"] + [{"name": "z", "min": 0, "max": 1}]}
    x = pd.DataFrame({"temperature": [35.0], "ph_value": [7.0], "z": [0.5]})
    with pytest.raises(insilico.SimulationError, match="two inputs"):
        insilico.simulate({"model": "himmelblau"}, x, space3)


@pytest.mark.skipif(not insilico.dbiolab_available(), reason="dbiolab not installed")
def test_dbiolab_runs_and_validates_inputs():
    """A cell line × reactor model returns the requested outputs per recipe."""
    spec = {**insilico.default_model(), "noise": "none"}
    x = insilico.lhs_design(SPACE_2D, 2, seed=1)
    out = insilico.simulate(spec, x, SPACE_2D, ["product_concentration", "purity"])
    assert list(out.columns) == ["product_concentration", "purity"] and len(out) == 2
    assert out["purity"].between(0, 1).all()
    bad = {"variables": [{"name": "voltage", "min": 0, "max": 1}]}
    with pytest.raises(insilico.SimulationError, match="not a Digital Biolab"):
        insilico.simulate(spec, pd.DataFrame({"voltage": [0.5]}), bad)


@pytest.mark.skipif(not insilico.dbiolab_available(), reason="dbiolab not installed")
def test_dbiolab_library_and_research_inputs():
    """The bundled 0.1.0 library loads and takes the research 8-D inputs."""
    spec = insilico.default_model()
    assert spec["recipe"] == "recipe_paper" and spec["reactor"] == "MTP_1"
    assert spec["celltype"] == "celltype_paper_1" and spec["noise"] == "none"
    names = ["initial_glc", "initial_gln", "feed_1_glc", "feed_1_gln", "feed_2_gln"]
    space = {
        "variables": SPACE_2D["variables"]
        + [{"name": n, "min": 0.0, "max": 4.0} for n in names]
    }
    x = insilico.lhs_design(space, 2, seed=2)
    a = insilico.simulate(spec, x, space, ["product_concentration"])
    b = insilico.simulate(spec, x, space, ["product_concentration"])
    assert a.equals(b) and (a["product_concentration"] > 0).all()
    with pytest.raises(insilico.SimulationError, match="only 2 feeds"):
        insilico.simulate(
            spec,
            x.assign(feed_3_glc=1.0),
            {
                "variables": [
                    *space["variables"],
                    {"name": "feed_3_glc", "min": 0, "max": 1},
                ]
            },
        )
    with pytest.raises(insilico.SimulationError, match="Unknown celltype"):
        insilico.simulate({**spec, "celltype": "nope"}, x, space)


def test_lhs_design_covers_categories_evenly():
    """Categorical columns of an LHS get labels, each equally often."""
    space = {
        "variables": [
            {"name": "x", "min": 0.0, "max": 1.0, "discretization": None},
            {
                "name": "e",
                "type": "categorical",
                "categories": ["a", "b", "c"],
                "min": 0.0,
                "max": 2.0,
                "discretization": 1.0,
            },
        ]
    }
    df = insilico.lhs_design(space, 9, seed=3)
    assert df["e"].value_counts().to_dict() == {"a": 3, "b": 3, "c": 3}


def test_lhs_design_uses_discrete_values():
    """Discrete columns of an LHS only contain the listed values."""
    space = {
        "variables": [
            {
                "name": "d",
                "type": "discrete",
                "values": [10.0, 15.0, 40.0],
                "min": 10.0,
                "max": 40.0,
                "discretization": None,
            },
        ]
    }
    df = insilico.lhs_design(space, 6, seed=1)
    assert sorted(df["d"].unique()) == [10.0, 15.0, 40.0]
