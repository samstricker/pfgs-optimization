"""Tests for store discovery and the side-by-side Pareto projections."""

import pandas as pd

from paretodo.studio import analysis as an
from paretodo.studio.config import discover_stores
from paretodo.studio.pages.pareto_views import pairs_grid, pairs_view


def test_discover_stores_skips_venv(tmp_path):
    """mlflow.db files are found recursively, virtualenvs are ignored."""
    (tmp_path / "mlflow.db").write_bytes(b"")
    (tmp_path / "research" / "paper").mkdir(parents=True)
    (tmp_path / "research" / "paper" / "mlflow.db").write_bytes(b"")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "mlflow.db").write_bytes(b"")
    found = {p.relative_to(tmp_path).as_posix() for p in discover_stores(tmp_path)}
    assert found == {"mlflow.db", "research/paper/mlflow.db"}


def test_pairs_grid():
    """Three objectives -> 3 panels in one row; four -> 6 panels in two rows."""
    assert pairs_grid(3) == (3, 1, 3)
    assert pairs_grid(4) == (6, 2, 3)
    assert pairs_grid(2) == (1, 1, 1)


def test_pairs_view_marks_2d_non_dominated_points():
    """Each panel separates the 2-D non-dominated points from the rest."""
    df = pd.DataFrame(
        {
            "RecipeID": [0, 1, 2, 3],
            "obj:max(μ(y))": [1.0, 2.0, 3.0, 1.5],
            "obj:max(σ(y))": [3.0, 2.0, 1.0, 1.0],
            "obj:max(P(c))": [0.1, 0.2, 0.3, 0.9],
        }
    )
    objs = an.objectives(df)
    feas = pd.Series([True] * 4)
    is_sel = df["RecipeID"].isin([2])
    on = ["front", "dominated", "sel"]
    fig = pairs_view(df, objs, feas, is_sel, [], on, None, lambda _o: None, "light")
    first = {t.name: t for t in fig.data if t.xaxis == "x"}
    filled = first["Pareto front (this 2-D view)"]
    hollow = first["Pareto front (dominated in this view)"]
    assert sorted(c[0] for c in filled.customdata) == [0, 1]  # 2 is selected
    assert [c[0] for c in hollow.customdata] == [3]
    assert first["Selected"].customdata == ([2],) or list(
        first["Selected"].customdata
    ) == [[2]]
    assert len({t.xaxis for t in fig.data}) == 3
    # Dominated points (open rings) can be hidden on their own.
    nodom = pairs_view(
        df, objs, feas, is_sel, [], ["front"], None, lambda _o: None, "light"
    )
    names = {t.name for t in nodom.data if t.xaxis == "x"}
    assert "Pareto front (this 2-D view)" in names
    assert "Pareto front (dominated in this view)" not in names
    # Every point group can be switched off.
    off = pairs_view(df, objs, feas, is_sel, [], [], None, lambda _o: None, "light")
    assert not [t for t in off.data if t.mode == "markers"]


def test_parallel_view_hides_switched_off_groups():
    """Parallel coordinates drop the lines of groups that are switched off."""
    from paretodo.studio.pages.pareto_views import parallel_view

    df = pd.DataFrame(
        {
            "RecipeID": [0, 1, 2],
            "obj:max(μ(y))": [1.0, 2.0, 3.0],
            "obj:max(σ(y))": [3.0, 2.0, 1.0],
            "x1": [0.1, 0.5, 0.9],
        }
    )
    objs = an.objectives(df)
    feas = pd.Series([True, True, False])
    is_sel = df["RecipeID"].isin([0])
    fig = parallel_view(df, objs, ["x1"], feas, is_sel, "light", None, ["front"])
    lines = [t for t in fig.data if t.mode == "lines"]
    assert len(lines) == 1
    assert list(lines[0].y).count(None) == 1  # only recipe 1
    fig = parallel_view(df, objs, ["x1"], feas, is_sel, "light", None, [])
    assert not [t for t in fig.data if t.mode == "lines"]


def test_parallel_view_categorical_axis_and_line_width():
    """Categorical inputs get labelled ticks; lines thin out as recipes grow."""
    from paretodo.studio.pages.pareto_views import parallel_line_style, parallel_view

    df = pd.DataFrame(
        {
            "RecipeID": [0, 1, 2],
            "obj:max(μ(y))": [1.0, 2.0, 3.0],
            "electrode": ["Fe", "Al", "Fe"],
        }
    )
    objs = an.objectives(df)
    feas = pd.Series([True, True, True])
    fig = parallel_view(
        df,
        objs,
        ["electrode"],
        feas,
        None,
        "light",
        categories={"electrode": ["Al", "Fe"]},
    )
    texts = {a.text for a in fig.layout.annotations}
    assert {"Al", "Fe"} <= texts
    assert parallel_line_style(5)[0] > parallel_line_style(500)[0]


def test_single_view_and_boxed_labels():
    """The single 2-D view renders with boxed axis labels and requirement lines."""
    from paretodo.studio.pages import pareto_views as pv

    df = pd.DataFrame(
        {
            "RecipeID": [0, 1, 2],
            "obj:max(μ(y))": [1.0, 2.0, 3.0],
            "obj:max(σ(y))": [3.0, 2.0, 1.0],
        }
    )
    objs = an.objective_lookup(df)
    x, y = list(objs)
    fig = pv.single_view(
        df,
        x,
        y,
        "__none__",
        objs,
        pd.Series([True] * 3),
        df["RecipeID"].isin([1]),
        ["stair"],
        None,
        [],
        [],
        "light",
        "t",
        {x: [1.5, None]},
    )
    texts = [a.text for a in fig.layout.annotations]
    assert objs[x].long_label in texts and objs[y].long_label in texts
    assert any(s.type == "line" for s in fig.layout.shapes)
    for name in ("auto_select", "pairs_view", "parallel_view", "single_view"):
        assert callable(getattr(pv, name))


def test_compare_pairs_overlay():
    """Compare overlay draws both fronts in every objective pair."""
    from paretodo.studio.pages.compare_views import overlay_figure

    def front(shift):
        return pd.DataFrame(
            {
                "RecipeID": [0, 1, 2],
                "obj:max(μ(y))": [1.0 + shift, 2.0 + shift, 3.0 + shift],
                "obj:max(σ(y))": [3.0, 2.0, 1.0],
                "obj:max(P(c))": [0.2, 0.5, 0.9],
            }
        )

    fa, fb = front(0.0), front(0.5)
    objs = an.objectives(fa)
    names = {"A": "A · it. 1", "B": "B · it. 2"}
    fig, height = overlay_figure(
        "pairs",
        fa,
        fb,
        names,
        objs,
        None,
        None,
        ["a", "b", "stair"],
        None,
        None,
        "light",
    )
    assert len({t.xaxis for t in fig.data}) == 3 and height > 400
    assert {t.legendgroup for t in fig.data} >= {"A", "B"}
    fig2, _ = overlay_figure(
        "2d",
        fa,
        fb,
        names,
        objs,
        objs[0].column,
        objs[1].column,
        ["a", "b"],
        None,
        None,
        "dark",
    )
    assert {t.xaxis or "x" for t in fig2.data} == {"x"} and len(fig2.data) >= 2


def test_diagonal_on_nominal_vs_robust_panel():
    """μ(y) vs R(y) panels get a y = x reference line; others do not."""
    df = pd.DataFrame(
        {
            "RecipeID": [0, 1, 2],
            "obj:max(μ(y))": [1.0, 2.0, 3.0],
            "obj:max(R(y))": [0.5, 1.8, 2.1],
            "obj:max(P(c))": [0.9, 0.5, 0.1],
        }
    )
    objs = an.objectives(df)
    fig = pairs_view(
        df,
        objs,
        pd.Series([True] * 3),
        df["RecipeID"].isin([]),
        [],
        [],
        None,
        lambda _o: None,
        "light",
    )
    diag = [t for t in fig.data if t.name == "y = x"]
    assert len(diag) == 1 and (diag[0].xaxis or "x") == "x"


def test_every_page_layout_builds():
    """Each page's layout constructs (catches props the Dash version rejects)."""
    import importlib  # pylint: disable=import-outside-toplevel
    import pkgutil  # pylint: disable=import-outside-toplevel

    import paretodo.studio.pages as pages  # pylint: disable=import-outside-toplevel

    for info in pkgutil.iter_modules(pages.__path__):
        mod = importlib.import_module(f"paretodo.studio.pages.{info.name}")
        if hasattr(mod, "layout"):
            mod.layout()


def test_single_view_hides_dominated_points():
    """Without "dominated", only the 2-D non-dominated recipes are drawn."""
    from paretodo.studio.pages import pareto_views as pv

    df = pd.DataFrame(
        {
            "RecipeID": [0, 1, 2],
            "obj:max(μ(y))": [1.0, 2.0, 1.5],
            "obj:max(σ(y))": [2.0, 1.0, 0.5],  # recipe 2 is dominated by 1
        }
    )
    objs = an.objective_lookup(df)
    x, y = list(objs)
    args = (df, x, y, "__none__", objs, pd.Series([True] * 3), df["RecipeID"] < 0)

    def shown(overlays):
        fig = pv.single_view(*args, overlays, None, [], [], "light", "t")
        front = [t for t in fig.data if t.name == "Pareto front"][0]
        return sorted(c[0] for c in front.customdata)

    assert shown(["front", "dominated"]) == [0, 1, 2]
    assert shown(["front"]) == [0, 1]
