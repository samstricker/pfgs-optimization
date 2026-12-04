"""New-campaign form: row editors and column mapping of the experiments file."""

import pandas as pd
import pytest
from dash import no_update

from paretodo.studio import definitions as defs
from paretodo.studio.pages import settings as S


def _cells(prefix, rows):
    vals, ids = [], []
    for i, row in enumerate(rows):
        for col, val in row.items():
            vals.append(val)
            ids.append({"type": f"{prefix}-cell", "row": f"r{i}", "col": col})
    return vals, ids


def test_editor_add_delete_and_load(tmp_path):
    """Rows can be added, deleted (only on a real click) and loaded from a file."""
    vals, ids = _cells("sp", [{"name": "a", "min": "0", "max": "1"}])
    kids, _ = S.edit_rows("space", "new-space-add", 1, vals, ids, None)
    assert len(kids) == 3  # header + old row + blank row
    assert kids[1].children[0].value == "a" and kids[2].children[0].value == ""
    deleted, _ = S.edit_rows(
        "space", {"type": "sp-del", "row": "r0"}, 1, vals, ids, None
    )
    assert "No rows yet" in deleted[1].children
    unchanged = S.edit_rows(
        "space", {"type": "sp-del", "row": "r0"}, None, vals, ids, None
    )
    assert unchanged == (no_update, no_update)
    path = defs.write_json(
        tmp_path / "op.json",
        {
            "problem": [
                {
                    "var_name": "y",
                    "minimize": True,
                    "optimization_type": "objective",
                    "lower_bound": None,
                    "upper_bound": None,
                }
            ]
        },
    )
    loaded, _ = S.edit_rows("problem", "new-problem-fill", 1, [], [], str(path))
    cells = [
        getattr(c, "value", None) or c.children.value for c in loaded[1].children[:3]
    ]
    assert cells == ["y", "objective", "minimize"]
    _, warn = S.edit_rows("problem", "new-problem-fill", 1, [], [], "/nope.json")
    assert warn["tone"] == "warn"


@pytest.mark.parametrize(
    "column, expected",
    [
        ("temperature", "in:temperature"),
        ("Temp", "in:temperature"),
        ("pH", "in:ph_value"),
        ("Titer", "out:titer"),
        ("RecipeID", "ignore"),
        ("t", "ignore"),  # too short to be sure
    ],
)
def test_column_guess(column, expected):
    """Columns are matched to inputs / outputs by name or unique abbreviation."""
    assert S._guess(column, ["temperature", "ph_value"], ["titer"]) == expected


def test_apply_map_renames_and_checks():
    """Only mapped columns reach the GP, under the space / problem names."""
    df = pd.DataFrame(
        {"ID": ["a", "b"], "T": [30, 31], "pH": [7, 7.1], "y": [1, 2], "z": [3, 4]}
    )
    mapping = {
        "ID": "ignore",
        "T": "in:temp",
        "pH": "in:ph",
        "y": "out:y",
        "z": "extra",
    }
    out = S._apply_map(df, mapping, ["temp", "ph"], ["y"])
    assert list(out.columns) == ["temp", "ph", "y", "z"]
    with pytest.raises(defs.DefinitionError, match="output"):
        S._apply_map(df, {**mapping, "y": "ignore"}, ["temp", "ph"], ["y"])
    # Outputs are optional when an in-silico lab measures them.
    assert "y" not in S._apply_map(
        df, {**mapping, "y": "ignore"}, ["temp", "ph"], ["y"], need_outputs=False
    )
    with pytest.raises(defs.DefinitionError, match="non-numeric"):
        S._apply_map(df, {**mapping, "ID": "extra"}, ["temp", "ph"], ["y"])
    with pytest.raises(defs.DefinitionError, match="both mapped"):
        S._apply_map(df, {**mapping, "z": "out:y"}, ["temp", "ph"], ["y"])


def test_axis_label():
    """Problem summary reads like the paper's notation."""
    obj = {
        "var_name": "y",
        "optimization_type": "objective",
        "minimize": False,
        "lower_bound": None,
        "upper_bound": None,
    }
    con = {**obj, "optimization_type": "constraint", "upper_bound": 0.25}
    assert S._axis_label(obj) == "max μ(y)" and S._axis_label(con) == "y ≤ 0.25"


def test_space_editor_type_fields_and_add_value():
    """The type decides which fields show; '+' adds a value field."""
    row = {"name": "e", "type": "categorical", "level-0": "Fe", "level-1": "Al"}
    vals, ids = _cells("sp", [row])
    kids, _ = S.edit_rows(
        "space", {"type": "sp-addlevel", "row": "r0"}, 1, vals, ids, None
    )
    line = kids[1]
    levels = [
        c.value
        for c in line.children[2].children[1].children
        if getattr(c, "value", None) is not None
    ]
    assert levels == ["Fe", "Al", ""]
    assert S._space_type_fields("categorical") == (
        {"display": "none"},
        {},
        {"visibility": "hidden"},
    )
    assert S._space_type_fields("continuous")[0] == {}


def test_campaign_name_or_folder(tmp_path, monkeypatch):
    """A name goes to ./campaigns/<name>; a path is used as is, named after it."""
    monkeypatch.chdir(tmp_path)
    assert S._campaign("Nancy v3") == ("Nancy v3", tmp_path / "campaigns" / "Nancy v3")
    target = tmp_path / "elsewhere" / "trial_7"
    assert S._campaign(str(target)) == ("trial_7", target)
    assert S._store_uri(target) == f"sqlite:///{target}/mlflow.db"
    for bad in ("", "   ", "a:b*"):
        with pytest.raises(defs.DefinitionError):
            S._campaign(bad)
