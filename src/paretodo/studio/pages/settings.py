"""Settings: tracking backend, new campaigns, job history."""

# One page = layout + its callbacks.
# pylint: disable=too-many-lines

from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from pathlib import Path

import pandas as pd
from dash import ALL, MATCH, Input, Output, State, callback, ctx, dcc, html, no_update

from .. import data, insilico
from .. import definitions as defs
from ..components import badge, card, field, icon, page_header, segmented
from ..config import SETTINGS
from ..filepicker import FOLDER, PickerUnavailable, pick_file
from ..jobs import JOBS
from . import insilico_ui
from .common import toast

TUTORIAL = Path("research/00_run_your_own_dataset/.data")


def _default(name: str) -> str:
    path = TUTORIAL / name
    return str(path) if path.exists() else ""


def layout():
    """Page layout."""
    return html.Div(
        className="page",
        children=[
            page_header(
                "Settings",
                "Connection, new campaigns and job history.",
                eyebrow="System",
            ),
            html.Div(
                className="grid cols-2",
                children=[
                    card(
                        html.Div(
                            className="stack",
                            style={"gap": "12px"},
                            children=[
                                field(
                                    "MLflow tracking URI",
                                    dcc.Input(
                                        id="set-uri",
                                        type="text",
                                        value=SETTINGS.tracking_uri,
                                        debounce=True,
                                    ),
                                    hint=(
                                        "e.g. sqlite:///mlflow.db (same DB the research"
                                        " scripts write to) or http://127.0.0.1:5000"
                                    ),
                                ),
                                html.Div(
                                    className="row",
                                    children=[
                                        html.Button(
                                            [icon("database"), "Connect"],
                                            id="set-connect",
                                            className="btn btn-primary",
                                        ),
                                        html.Span(id="set-status"),
                                    ],
                                ),
                            ],
                        ),
                        title="Tracking backend",
                        subtitle="Where campaigns are read from and written to",
                    ),
                    card(
                        html.Div(id="set-jobs"),
                        title="Job history",
                        subtitle="Iterations launched from this Studio session",
                    ),
                ],
            ),
            new_campaign_card(),
            dcc.Interval(id="set-jobs-poll", interval=3000),
        ],
    )


@callback(
    Output("set-status", "children"),
    Output("refresh-signal", "data", allow_duplicate=True),
    Input("set-connect", "n_clicks"),
    State("set-uri", "value"),
    State("refresh-signal", "data"),
    prevent_initial_call="initial_duplicate",
)
def connect(n, uri, signal):
    """Switch tracking backend."""
    if n and uri:
        SETTINGS.set_tracking_uri(uri, remember=True)
        data.clear_caches()
    ok, msg = data.tracking_ok()
    status = badge(
        "Connected" if ok else f"Error: {msg}", "success" if ok else "danger"
    )
    if not n:
        return status, no_update
    return status, {"n": (signal or {}).get("n", 0) + 1}


def _read_initial(path: str) -> pd.DataFrame:
    p = Path(path).expanduser()
    if p.suffix.lower() == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        df = pd.DataFrame(d["x_data"], columns=d["x_labels"])
        for i, lbl in enumerate(d.get("y_labels") or []):
            df[lbl] = [row[i] for row in d["y_data"]]
        return df
    return pd.read_csv(p).drop(columns=["added_in_iteration"], errors="ignore")


# --- New campaign ----------------------------------------------------------
@callback(Output("new-mesh", "disabled"), Input("new-landscape", "value"))
def _new_mesh_enabled(landscape):
    """Grid points only matter when the landscape is computed."""
    return not landscape


PATH_FIELDS = {
    # input id: (dialog title, extension; FOLDER asks for a folder)
    "new-folder": ("Choose (or create) the campaign folder", FOLDER),
    "new-space": ("Choose the investigation space JSON", "json"),
    "new-problem": ("Choose the optimization problem JSON", "json"),
    "new-data": ("Choose the initial experiments (CSV or dataset JSON)", ""),
}
EXAMPLE_SPACE = "example_data_investigation_space.json"
EXAMPLE_PROBLEM = "example_data_optimization_problem.json"

# Row editors: (column, header, kind, placeholder); kind = text | number | select
SPACE_FIELDS = [
    ("name", "Input name", "text", "e.g. temperature"),
    ("type", "Type", "select", ""),
    ("min", "Min", "number", "min"),
    ("max", "Max", "number", "max"),
    ("discretization", "Step", "number", "step (optional)"),
    ("expected_error", "Expected error", "number", "optional"),
]
SPACE_HEADERS = ["Input name", "Type", "Range / values", "Expected error", ""]
HEADER_TIPS = {
    "Range / values": (
        "Continuous: min, max and an optional step grid. Discrete: the listed "
        "numbers. Categorical: the listed labels. Use + to add another value."
    ),
}
# header cells that span several grid columns (see .def-row in studio.css)
HEADER_CLASS = {"Range / values": "def-span3", "Direction": "def-span2"}
PROBLEM_FIELDS = [
    ("var_name", "Output name", "text", "e.g. product_concentration"),
    ("optimization_type", "Type", "select", ""),
    ("direction", "Direction", "select", ""),
    ("lower_bound", "Lower bound", "number", "none"),
    ("upper_bound", "Upper bound", "number", "none"),
]
SELECT_OPTIONS = {
    "type": [{"label": v, "value": k} for k, v in defs.VAR_TYPES.items()],
    "optimization_type": [{"label": v, "value": k} for k, v in defs.OPT_TYPES.items()],
    "direction": [{"label": v, "value": k} for k, v in defs.DIRECTIONS.items()],
}
EDITORS = {
    # kind: (pattern prefix, fields, blank row, rows-from-file)
    "space": ("sp", SPACE_FIELDS, {"type": "continuous"}, defs.space_rows),
    "problem": (
        "op",
        PROBLEM_FIELDS,
        {"optimization_type": "objective", "direction": "maximize"},
        defs.problem_rows,
    ),
}
MAP_IGNORE, MAP_EXTRA = "ignore", "extra"


def _path_field(label, id_, value, hint=None, placeholder="/path/to/file"):
    """Text path with a Browse button that opens the OS file dialog."""
    return field(
        label,
        html.Div(
            className="row",
            style={"gap": "6px", "flexWrap": "nowrap"},
            children=[
                dcc.Input(
                    id=id_,
                    type="text",
                    value=value,
                    placeholder=placeholder,
                    debounce=True,
                    style={"flex": "1", "minWidth": 0},
                ),
                html.Button(
                    [icon("folder"), "Browse…"],
                    id=f"{id_}-browse",
                    className="btn btn-sm",
                    title="Choose on this computer",
                ),
            ],
        ),
        hint=hint,
    )


# --- row editors -------------------------------------------------------------
def _cell(
    prefix, key, col, kind, placeholder, value
):  # pylint: disable=too-many-arguments
    cid = {"type": f"{prefix}-cell", "row": key, "col": col}
    if kind == "select":
        return dcc.Dropdown(
            id=cid,
            options=SELECT_OPTIONS[col],
            value=value,
            clearable=False,
            searchable=False,
            className="dd def-select",
        )
    return dcc.Input(
        id=cid,
        type="text",
        inputMode="decimal" if kind == "number" else "text",
        value="" if value is None else str(value),
        placeholder=placeholder,
        debounce=True,
        list="new-output-suggest" if col == "var_name" else None,
        className="def-input" + (" num" if kind == "number" else ""),
    )


def _editor_rows(kind: str, rows: list[dict]) -> list:
    """Header plus one editable line per row (each with a delete button)."""
    prefix, fields, _blank, _ = EDITORS[kind]
    headers = (
        SPACE_HEADERS if kind == "space" else [h for _c, h, _k, _p in fields] + [""]
    )
    head = html.Div(
        className=f"def-row def-head def-{kind}",
        children=[
            html.Span(h, title=HEADER_TIPS.get(h), className=HEADER_CLASS.get(h))
            for h in headers
        ],
    )
    lines = []
    for row in rows:
        key = uuid.uuid4().hex[:8]
        if kind == "space":
            lines.append(_space_row(key, row))
            continue
        cells = [
            _cell(prefix, key, col, k, ph, row.get(col)) for col, _h, k, ph in fields
        ]
        # the direction dropdown spans two grid columns (see studio.css); Dash puts
        # a dropdown's className on an inner element, so wrap it
        cells = [
            html.Div(c, className="def-span2") if c.id["col"] == "direction" else c
            for c in cells
        ]
        cells.append(
            html.Button(
                icon("trash"),
                id={"type": f"{prefix}-del", "row": key},
                className="btn btn-sm btn-ghost def-del",
                title="Remove this row",
            )
        )
        lines.append(html.Div(className=f"def-row def-{kind}", children=cells))
    if not lines:
        lines = [html.Div("No rows yet — add one below.", className="field-hint")]
    return [head, *lines]


def _space_parts(var_type) -> dict:
    """Display style of each field group of a space row for its type."""
    show, hide = {}, {"display": "none"}
    return {
        "range": show if var_type in (None, "", "continuous") else hide,
        "levels": show if var_type in ("discrete", "categorical") else hide,
        # keep the grid cell (so the delete button stays in place)
        "error": {"visibility": "hidden"} if var_type == "categorical" else show,
    }


def _space_row(key: str, row: dict):
    """One input of the investigation space: name, type and the fields of the type.

    All field groups are rendered and the type only shows / hides them, so
    switching the type does not lose what was typed.
    """
    fields = {col: (kind, ph) for col, _h, kind, ph in SPACE_FIELDS}

    def cell(col, value=None, **kw):
        kind, ph = fields.get(col, ("text", ""))
        return _cell("sp", key, col, kind, kw.get("placeholder", ph), value)

    parts = _space_parts(row.get("type") or "continuous")
    levels = list(defs.row_levels(row))
    levels += [""] * max(0, 2 - len(levels))
    level_cells = [
        _cell("sp", key, f"{defs.LEVEL_PREFIX}{i}", "text", f"value {i + 1}", v)
        for i, v in enumerate(levels)
    ]
    level_cells.append(
        html.Button(
            icon("plus"),
            id={"type": "sp-addlevel", "row": key},
            className="btn btn-sm btn-ghost def-add-level",
            title="Add another value",
        )
    )
    return html.Div(
        className="def-row def-space",
        children=[
            cell("name", row.get("name")),
            cell("type", row.get("type") or "continuous"),
            html.Div(
                [
                    html.Div(
                        [
                            cell("min", row.get("min")),
                            cell("max", row.get("max")),
                            cell("discretization", row.get("discretization")),
                        ],
                        id={"type": "sp-part", "row": key, "part": "range"},
                        className="def-range",
                        style=parts["range"],
                    ),
                    html.Div(
                        level_cells,
                        id={"type": "sp-part", "row": key, "part": "levels"},
                        className="def-levels",
                        style=parts["levels"],
                    ),
                ],
                className="def-span3",
            ),
            html.Div(
                cell("expected_error", row.get("expected_error")),
                id={"type": "sp-part", "row": key, "part": "error"},
                style=parts["error"],
            ),
            html.Button(
                icon("trash"),
                id={"type": "sp-del", "row": key},
                className="btn btn-sm btn-ghost def-del",
                title="Remove this row",
            ),
        ],
    )


@callback(
    Output({"type": "sp-part", "row": MATCH, "part": "range"}, "style"),
    Output({"type": "sp-part", "row": MATCH, "part": "levels"}, "style"),
    Output({"type": "sp-part", "row": MATCH, "part": "error"}, "style"),
    Input({"type": "sp-cell", "row": MATCH, "col": "type"}, "value"),
)
def _space_type_fields(var_type):
    """Show the fields that belong to the chosen input type."""
    parts = _space_parts(var_type)
    return parts["range"], parts["levels"], parts["error"]


def _with_extra_level(row: dict) -> dict:
    """The row with one more (empty) value field."""
    levels = defs.row_levels(row)
    out = {
        k: v
        for k, v in row.items()
        if not (isinstance(k, str) and k.startswith(defs.LEVEL_PREFIX))
    }
    out["levels"] = [*levels, *[""] * max(0, 2 - len(levels)), ""]
    return out


def _rows_from(values, ids) -> list[dict]:
    """Group pattern-matched cell values back into rows (layout order)."""
    rows: dict[str, dict] = {}
    for value, cid in zip(values or [], ids or []):
        rows.setdefault(cid["row"], {})[cid["col"]] = value
    return list(rows.values())


def _definition_block(kind, title, file_value, rows, help_text):
    """File path or row editor for one definition (space / problem)."""
    return html.Div(
        className="def-block",
        children=[
            html.Div(
                className="row between",
                style={"marginBottom": "8px", "flexWrap": "nowrap"},
                children=[
                    html.Div(
                        [
                            html.Div(title, className="def-title"),
                            html.Div(help_text, className="field-hint"),
                        ],
                        style={"minWidth": 0},
                    ),
                    segmented(
                        f"new-{kind}-mode",
                        [
                            {"label": "From file", "value": "file"},
                            {"label": "Create / edit", "value": "table"},
                        ],
                        "file",
                    ),
                ],
            ),
            html.Div(
                id=f"new-{kind}-file-box",
                children=_path_field(
                    f"{title} JSON",
                    f"new-{kind}",
                    file_value,
                    placeholder="/path/to/.json",
                ),
            ),
            html.Div(
                id=f"new-{kind}-table-box",
                className="stack",
                style={"gap": "6px"},
                children=[
                    html.Div(
                        id=f"new-{kind}-rows",
                        className="def-rows",
                        children=_editor_rows(kind, rows),
                    ),
                    html.Div(
                        className="row",
                        style={"gap": "6px"},
                        children=[
                            html.Button(
                                [icon("plus"), "Add row"],
                                id=f"new-{kind}-add",
                                className="btn btn-sm",
                            ),
                            html.Button(
                                [icon("upload"), "Load from file"],
                                id=f"new-{kind}-fill",
                                className="btn btn-sm",
                                title="Copy the JSON chosen under “From file” to edit it",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                id=f"new-{kind}-hint",
                className="field-hint",
                style={"marginTop": "6px"},
            ),
        ],
    )


def _section(title, children, subtitle=None):
    return html.Div(
        className="def-section",
        children=[
            html.Div(title, className="def-section-title"),
            html.Div(subtitle, className="field-hint") if subtitle else None,
            html.Div(children, className="stack", style={"gap": "12px"}),
        ],
    )


def new_campaign_card():
    """Form for a new campaign: folder, definitions, initial data, NSGA-II."""
    folder = _path_field(
        "Campaign name or folder",
        "new-folder",
        "my_campaign",
        hint=html.Span(id="new-folder-hint"),
        placeholder="name, or /path/to/folder",
    )
    definitions = [
        _definition_block(
            "space",
            "Investigation space",
            _default(EXAMPLE_SPACE),
            defs.space_rows(defs.read_json(_default(EXAMPLE_SPACE))),
            "Which process inputs the optimizer may change, and their range.",
        ),
        _definition_block(
            "problem",
            "Optimization problem",
            _default(EXAMPLE_PROBLEM),
            defs.problem_rows(defs.read_json(_default(EXAMPLE_PROBLEM))),
            "Which measured outputs to maximise / minimise, their σ and constraints.",
        ),
        html.Div(
            html.Button(
                [icon("save"), "Save definitions to folder"],
                id="new-save",
                className="btn",
                title="Write the investigation space and problem (and an LHS design)",
            )
        ),
        html.Datalist(id="new-output-suggest"),
    ]
    initial = [
        field(
            "Initial design",
            segmented(
                "new-design",
                [
                    {"label": "From file", "value": "file"},
                    {"label": "Latin hypercube (LHS)", "value": "lhs"},
                ],
                "file",
            ),
        ),
        html.Div(
            id="new-file-box",
            className="stack",
            style={"gap": "10px"},
            children=[
                _path_field(
                    "Initial experiments (CSV or dataset JSON)",
                    "new-data",
                    _default("example_data.csv"),
                ),
                html.Div(
                    className="def-block",
                    children=[
                        html.Div("Columns of the file", className="def-title"),
                        html.Div(
                            "Tell the GP what each column is: an input of the"
                            " investigation space, an output of the problem, an extra"
                            " measured output, or ignore it (IDs, notes, …).",
                            className="field-hint",
                            style={"marginBottom": "8px"},
                        ),
                        html.Div(id="new-map", className="map-grid"),
                        html.Div(
                            id="new-map-hint",
                            className="field-hint",
                            style={"marginTop": "8px"},
                        ),
                    ],
                ),
            ],
        ),
        html.Div(
            id="new-lhs-box",
            className="grid cols-3",
            style={"gap": "10px", "alignItems": "end"},
            children=[
                field(
                    "Samples",
                    dcc.Input(id="new-lhs-n", type="number", value=10, min=2, step=1),
                ),
                field("Seed", dcc.Input(id="new-lhs-seed", type="number", value=11)),
                html.Button(
                    [icon("download"), "Download design"],
                    id="new-lhs-dl",
                    className="btn",
                    title="LHS over the investigation space, as a lab sheet",
                ),
            ],
        ),
        field(
            "Measurements",
            segmented(
                "new-measure",
                [
                    {"label": "In the file / lab", "value": "lab"},
                    {"label": "In-silico lab", "value": "insilico"},
                ],
                "lab",
            ),
            hint=html.Span(id="new-measure-hint"),
        ),
        html.Div(id="new-sim-box", children=insilico_ui.controls("new-sim")),
    ]
    compute = [
        html.Div(
            className="grid cols-3",
            style={"gap": "10px"},
            children=[
                field(
                    "Population / dim",
                    dcc.Input(id="new-pop", type="number", value=50, min=2),
                ),
                field(
                    "Generations",
                    dcc.Input(id="new-gen", type="number", value=300, min=1),
                ),
                field(
                    "Grid points / dim",
                    dcc.Input(
                        id="new-mesh", type="number", value=10, min=2, disabled=True
                    ),
                ),
            ],
        ),
        dcc.Checklist(
            id="new-landscape",
            options=[
                {
                    "label": (
                        "Compute the surrogate landscape"
                        " (Surrogate Model page; slow for"
                        " many inputs)"
                    ),
                    "value": "on",
                }
            ],
            value=[],
            className="switch-list",
        ),
        html.Button(
            [icon("rocket"), "Create campaign & compute iteration 1"],
            id="new-go",
            className="btn btn-primary btn-lg",
        ),
        dcc.Download(id="new-download"),
    ]
    return card(
        html.Div(
            className="stack",
            style={"gap": "22px"},
            children=[
                _section("1 · Campaign", [folder]),
                _section("2 · Inputs and objectives", definitions),
                html.Div(
                    className="grid cols-2",
                    style={"gap": "24px", "alignItems": "start"},
                    children=[
                        _section("3 · Initial data", initial),
                        _section("4 · Compute", compute),
                    ],
                ),
            ],
        ),
        title="New campaign",
        subtitle=(
            "Define or load the investigation space and problem, then start from"
            " your own data, an LHS design or an in-silico lab"
        ),
        class_name="mt",
    )


insilico_ui.register("new-sim")


def _register_browse(target: str) -> None:
    title, ext = PATH_FIELDS[target]

    @callback(
        Output(target, "value", allow_duplicate=True),
        Output("toast", "data", allow_duplicate=True),
        Input(f"{target}-browse", "n_clicks"),
        State(target, "value"),
        prevent_initial_call=True,
        running=[(Output(f"{target}-browse", "disabled"), True, False)],
    )
    def _browse(n, current):
        if not n:
            return no_update, no_update
        try:
            path = pick_file(title, current, ext)
        except PickerUnavailable as exc:
            return no_update, toast(
                "No file dialog available",
                f"Type the path instead ({str(exc)[:120]}).",
                "warn",
            )
        if path and ext == FOLDER:
            path = path.rstrip("/") or "/"
        return (path, no_update) if path else (no_update, no_update)


for _target in PATH_FIELDS:
    _register_browse(_target)


def _register_editor(kind: str) -> None:
    """Add / delete / load-from-file for one row editor."""
    prefix = EDITORS[kind][0]

    @callback(
        Output(f"new-{kind}-rows", "children"),
        Output("toast", "data", allow_duplicate=True),
        Input(f"new-{kind}-add", "n_clicks"),
        Input(f"new-{kind}-fill", "n_clicks"),
        Input({"type": f"{prefix}-del", "row": ALL}, "n_clicks"),
        Input({"type": f"{prefix}-addlevel", "row": ALL}, "n_clicks"),
        State({"type": f"{prefix}-cell", "row": ALL, "col": ALL}, "value"),
        State({"type": f"{prefix}-cell", "row": ALL, "col": ALL}, "id"),
        State(f"new-{kind}", "value"),
        prevent_initial_call=True,
    )
    def _edit(
        _add, _fill, _dels, _levels, values, ids, path
    ):  # pylint: disable=too-many-arguments
        trig = ctx.triggered_id
        value = ctx.triggered[0].get("value") if ctx.triggered else None
        return edit_rows(kind, trig, value, values, ids, path)


def edit_rows(
    kind, trig, trig_value, values, ids, path
):  # pylint: disable=too-many-arguments
    """New editor children after add / delete / load-from-file.

    Returns ``(children, toast)``; ``no_update`` where nothing changes.
    """
    _prefix, _fields, blank, to_rows = EDITORS[kind]
    rows: dict[str, dict] = {}
    for value, cid in zip(values or [], ids or []):
        rows.setdefault(cid["row"], {})[cid["col"]] = value
    if trig == f"new-{kind}-fill":
        content = defs.read_json(path)
        new_rows = to_rows(content) if content else []
        if not new_rows:
            return no_update, toast(
                "Nothing to load", f"Not a readable {kind} file: {path}", "warn"
            )
        return _editor_rows(kind, new_rows), no_update
    if isinstance(trig, dict):
        # Re-rendering adds new buttons; only a real click counts.
        if not trig_value:
            return no_update, no_update
        if trig.get("type", "").endswith("-addlevel"):
            if trig["row"] in rows:
                rows[trig["row"]] = _with_extra_level(rows[trig["row"]])
            return _editor_rows(kind, list(rows.values())), no_update
        rows.pop(trig["row"], None)
        return _editor_rows(kind, list(rows.values())), no_update
    return _editor_rows(kind, [*rows.values(), dict(blank)]), no_update


for _kind in EDITORS:
    _register_editor(_kind)


# --- reading the definitions ------------------------------------------------
def _resolve_space(mode, path, values, ids) -> dict:
    """Investigation space from the file or the editor (validated)."""
    if mode == "table":
        return defs.space_from_rows(_rows_from(values, ids))
    content = defs.read_json(path)
    if content is None:
        raise defs.DefinitionError(
            f"Investigation space file not readable: {path or '(empty)'}"
        )
    return defs.space_from_rows(defs.space_rows(content))


def _resolve_problem(mode, path, values, ids, inputs=None) -> dict:
    """Optimization problem from the file or the editor (validated)."""
    if mode == "table":
        return defs.problem_from_rows(_rows_from(values, ids), inputs)
    content = defs.read_json(path)
    if content is None:
        raise defs.DefinitionError(
            f"Optimization problem file not readable: {path or '(empty)'}"
        )
    return defs.problem_from_rows(defs.problem_rows(content), inputs)


def _problem_outputs(problem: dict) -> list[str]:
    return list(dict.fromkeys(a["var_name"] for a in problem["problem"]))


def _both(  # pylint: disable=too-many-arguments
    sp_mode, sp_path, sp_vals, sp_ids, op_mode, op_path, op_vals, op_ids
):
    """(space, problem) — raises DefinitionError naming what is wrong."""
    space = _resolve_space(sp_mode, sp_path, sp_vals, sp_ids)
    names = [v["name"] for v in space["variables"]]
    problem = _resolve_problem(op_mode, op_path, op_vals, op_ids, names)
    return space, problem


def _try_both(*args):
    try:
        return _both(*args)
    except defs.DefinitionError:
        return None, None


SP_CELLS = {"type": "sp-cell", "row": ALL, "col": ALL}
OP_CELLS = {"type": "op-cell", "row": ALL, "col": ALL}
MAP_CELLS = {"type": "map", "col": ALL}
DEF_STATES = [
    State("new-space-mode", "value"),
    State("new-space", "value"),
    State(SP_CELLS, "value"),
    State(SP_CELLS, "id"),
    State("new-problem-mode", "value"),
    State("new-problem", "value"),
    State(OP_CELLS, "value"),
    State(OP_CELLS, "id"),
]
DEF_INPUTS = [
    Input("new-space-mode", "value"),
    Input("new-space", "value"),
    Input(SP_CELLS, "value"),
    State(SP_CELLS, "id"),
    Input("new-problem-mode", "value"),
    Input("new-problem", "value"),
    Input(OP_CELLS, "value"),
    State(OP_CELLS, "id"),
]


def _axis_label(axis: dict) -> str:
    """Short text such as ``max μ(titer)`` or ``titer ≤ 0.25``."""
    var, kind = axis["var_name"], axis["optimization_type"]
    if kind == "constraint":
        lo, hi = axis["lower_bound"], axis["upper_bound"]
        return " ".join(
            p
            for p in (
                f"{lo:g} ≤" if lo is not None else "",
                var,
                f"≤ {hi:g}" if hi is not None else "",
            )
            if p
        )
    sym = {
        "objective": "μ",
        "standard_deviation": "σ",
        "robustness": "R",
        "expected_improvement": "EI",
    }[kind]
    return f"{'min' if axis['minimize'] else 'max'} {sym}({var})"


@callback(
    Output("new-file-box", "style"),
    Output("new-lhs-box", "style"),
    Output("new-sim-box", "style"),
    Output("new-measure-hint", "children"),
    Output("new-space-file-box", "style"),
    Output("new-space-table-box", "style"),
    Output("new-space-hint", "children"),
    Output("new-problem-file-box", "style"),
    Output("new-problem-table-box", "style"),
    Output("new-problem-hint", "children"),
    Input("new-design", "value"),
    Input("new-measure", "value"),
    *DEF_INPUTS,
)
def new_form(
    design,
    measure,
    sp_mode,
    sp_path,
    sp_vals,
    sp_ids,
    op_mode,
    op_path,
    op_vals,
    op_ids,
):  # pylint: disable=too-many-arguments,too-many-locals
    """Show the fields that apply and check the definitions as they are edited."""
    hide, show = {"display": "none"}, {}
    names: list[str] = []
    try:
        space = _resolve_space(sp_mode, sp_path, sp_vals, sp_ids)
        names = [v["name"] for v in space["variables"]]
        space_hint = html.Span(
            f"✓ {len(names)} inputs: {', '.join(names)}", className="ok-text"
        )
    except defs.DefinitionError as exc:
        space_hint = html.Span(f"⚠ {exc}", className="err-text")
    try:
        problem = _resolve_problem(op_mode, op_path, op_vals, op_ids, names)
        parts = [_axis_label(a) for a in problem["problem"]]
        prob_hint = html.Span(f"✓ {' · '.join(parts)}", className="ok-text")
    except defs.DefinitionError as exc:
        prob_hint = html.Span(f"⚠ {exc}", className="err-text")
    if measure == "insilico":
        hint = "Outputs are simulated before iteration 1 is computed."
    elif design == "lhs":
        hint = (
            "An LHS has no measurements yet: download the design, run it in the"
            " lab, then load the filled sheet “From file” — or use the in-silico lab."
        )
    else:
        hint = "Map a column of the file to every output of the optimization problem."
    return (
        hide if design == "lhs" else {"gap": "10px"},
        {"gap": "10px", "alignItems": "end"} if design == "lhs" else hide,
        show if measure == "insilico" else hide,
        hint,
        hide if sp_mode == "table" else show,
        {"gap": "6px"} if sp_mode == "table" else hide,
        space_hint,
        hide if op_mode == "table" else show,
        {"gap": "6px"} if op_mode == "table" else hide,
        prob_hint,
    )


# --- column mapping of the initial-experiments file ------------------------------
def _file_columns(path) -> list[str]:
    try:
        return [str(c) for c in _read_initial(path).columns]
    except Exception:  # pylint: disable=broad-except
        return []


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower()).removesuffix("value")


def _guess(column: str, inputs: list[str], outputs: list[str]) -> str:
    """Default role of a column, matched by name.

    Exact (any case) first; otherwise a unique abbreviation such as
    ``Temp`` → ``temperature`` or ``pH`` → ``ph_value``.
    """
    targets = [(f"in:{x}", x) for x in inputs] + [(f"out:{y}", y) for y in outputs]
    for value, name in targets:
        if name.lower() == column.strip().lower():
            return value
    col = _norm(column)
    if len(col) >= 2:
        hits = [
            value
            for value, name in targets
            if _norm(name).startswith(col)
            or (len(_norm(name)) >= 2 and col.startswith(_norm(name)))
        ]
        if len(hits) == 1:
            return hits[0]
    return MAP_IGNORE


def _map_options(inputs, outputs) -> list[dict]:
    return (
        [{"label": f"Input · {x}", "value": f"in:{x}"} for x in inputs]
        + [{"label": f"Output · {y}", "value": f"out:{y}"} for y in outputs]
        + [
            {"label": "Extra measured output (keeps its name)", "value": MAP_EXTRA},
            {"label": "Ignore", "value": MAP_IGNORE},
        ]
    )


@callback(
    Output("new-map", "children"),
    Output("new-output-suggest", "children"),
    Input("new-data", "value"),
    *DEF_INPUTS,
    State(MAP_CELLS, "value"),
    State(MAP_CELLS, "id"),
)
def column_map(
    data_path,
    sp_mode,
    sp_path,
    sp_vals,
    sp_ids,
    op_mode,
    op_path,
    op_vals,
    op_ids,
    cur_vals,
    cur_ids,
):  # pylint: disable=too-many-arguments,too-many-locals
    """One "use as" dropdown per column of the initial-experiments file."""
    columns = _file_columns(data_path)
    space, problem = _try_both(
        sp_mode, sp_path, sp_vals, sp_ids, op_mode, op_path, op_vals, op_ids
    )
    inputs = [v["name"] for v in space["variables"]] if space else []
    if not inputs and sp_mode == "table":
        inputs = [
            str(r.get("name")).strip()
            for r in _rows_from(sp_vals, sp_ids)
            if r.get("name")
        ]
    outputs = _problem_outputs(problem) if problem else []
    suggestions = sorted(
        {c for c in columns if c not in inputs} | set(insilico.DBIOLAB_OUTPUTS)
    )
    datalist = [html.Option(value=s) for s in suggestions]
    if not columns:
        msg = (
            "Choose a readable CSV / dataset JSON to map its columns."
            if data_path
            else "No file chosen."
        )
        return html.Div(msg, className="field-hint"), datalist
    current = {cid["col"]: v for v, cid in zip(cur_vals or [], cur_ids or [])}
    options = _map_options(inputs, outputs)
    valid = {o["value"] for o in options}
    rows = []
    for col in columns:
        value = current.get(col)
        if value not in valid:
            value = _guess(col, inputs, outputs)
        rows.append(
            html.Div(
                className="map-row",
                children=[
                    html.Span(col, className="map-col mono", title=col),
                    html.Span("→", className="muted"),
                    dcc.Dropdown(
                        id={"type": "map", "col": col},
                        options=options,
                        value=value,
                        clearable=False,
                        className="dd",
                    ),
                ],
            )
        )
    return rows, datalist


def _apply_map(df, mapping: dict, inputs, outputs, need_outputs=True):
    """Columns renamed to the space / problem names; unmapped ones dropped."""
    keep, seen = {}, {}
    for col, role in mapping.items():
        if role in (None, MAP_IGNORE) or col not in df.columns:
            continue
        target = col if role == MAP_EXTRA else role.split(":", 1)[1]
        if target in seen:
            raise defs.DefinitionError(
                f"Columns '{seen[target]}' and '{col}' are both mapped to '{target}'."
            )
        if role == MAP_EXTRA and (target in inputs or target in outputs):
            raise defs.DefinitionError(
                f"Extra output '{col}' clashes with an input / output name — map it"
                " to that name instead."
            )
        seen[target] = col
        keep[col] = target
    missing = [x for x in inputs if x not in seen]
    if missing:
        raise defs.DefinitionError(f"No column is mapped to the input(s) {missing}.")
    lacking = [y for y in outputs if y not in seen]
    if need_outputs and lacking:
        raise defs.DefinitionError(
            f"No column is mapped to the output(s) {lacking} — map them or use"
            " the in-silico lab."
        )
    out = df[list(keep)].rename(columns=keep)
    for col in out.columns:
        num = pd.to_numeric(out[col], errors="coerce")
        bad = int(num.isna().sum() - out[col].isna().sum())
        if bad:
            raise defs.DefinitionError(
                f"Column '{keep_inv(keep)[col]}' (used as {col}) has {bad}"
                " non-numeric values."
            )
        out[col] = num
    return out


def keep_inv(keep: dict) -> dict:
    """Target name -> source column."""
    return {v: k for k, v in keep.items()}


@callback(
    Output("new-map-hint", "children"),
    Input(MAP_CELLS, "value"),
    State(MAP_CELLS, "id"),
    Input("new-measure", "value"),
    State("new-data", "value"),
    *DEF_STATES,
)
def map_check(
    values, ids, measure, data_path, *def_args
):  # pylint: disable=too-many-arguments
    """Is every input (and output) covered by a column?"""
    if not ids:
        return ""
    space, problem = _try_both(*def_args)
    if space is None:
        return html.Span(
            "Fix the investigation space / problem first.", className="err-text"
        )
    inputs = [v["name"] for v in space["variables"]]
    outputs = _problem_outputs(problem)
    mapping = {cid["col"]: v for v, cid in zip(values, ids)}
    try:
        df = _apply_map(
            _read_initial(data_path), mapping, inputs, outputs, measure != "insilico"
        )
    except (defs.DefinitionError, OSError, ValueError) as exc:
        return html.Span(f"⚠ {exc}", className="err-text")
    ys = [c for c in df.columns if c not in inputs]
    return html.Span(
        f"✓ {len(df)} experiments · GP inputs: {', '.join(inputs)} · outputs:"
        f" {', '.join(ys) or '(simulated)'}",
        className="ok-text",
    )


# --- design, saving, launching ------------------------------------------------
def _lab_sheet(design, problem) -> pd.DataFrame:
    """LHS design with an ID column and blank outputs, as the lab gets it."""
    sheet = design.copy()
    sheet.insert(0, "RecipeID", [f"lhs-{i + 1}" for i in range(len(sheet))])
    for y in _problem_outputs(problem):
        sheet[y] = None
    return sheet


def _lhs(space: dict, n, seed) -> pd.DataFrame:
    return insilico.lhs_design(
        space, int(n or 10), int(seed if seed is not None else 11)
    )


@callback(
    Output("new-download", "data"),
    Output("toast", "data", allow_duplicate=True),
    Input("new-lhs-dl", "n_clicks"),
    State("new-lhs-n", "value"),
    State("new-lhs-seed", "value"),
    *DEF_STATES,
    prevent_initial_call=True,
)
def download_lhs(n, lhs_n, seed, *def_args):
    """LHS design as a lab sheet (outputs left blank)."""
    if not n:
        return no_update, no_update
    try:
        space, problem = _both(*def_args)
        sheet = _lab_sheet(_lhs(space, lhs_n, seed), problem)
    except (defs.DefinitionError, insilico.SimulationError) as exc:
        return no_update, toast("Cannot build design", str(exc), "err")
    return dcc.send_data_frame(sheet.to_csv, "lhs_design.csv", index=False), no_update


CAMPAIGNS_DIR = "campaigns"
STORE_FILE = "mlflow.db"


def _campaign(value) -> tuple[str, Path]:
    """Campaign name and folder from one field: a name or a folder path.

    A plain name becomes ``./campaigns/<name>``; a path (with a slash, ``~`` or
    ``.``) is used as is and named after its last part. Definitions, design,
    every iteration's results and the MLflow store (``mlflow.db`` + artifacts)
    all go into that folder.
    """
    text = str(value or "").strip()
    if not text:
        raise defs.DefinitionError("Give the campaign a name or choose a folder.")
    if any(sep in text for sep in ("/", "\\")) or text.startswith(("~", ".")):
        folder = Path(text).expanduser().resolve()
        name = folder.name
    else:
        if not re.fullmatch(r"[\w.\- ]+", text):
            raise defs.DefinitionError(
                "Use letters, digits, spaces, '-', '_' or '.' in the campaign name."
            )
        name = text
        folder = (Path.cwd() / CAMPAIGNS_DIR / name).resolve()
    return name, folder


def _folder(value) -> Path:
    return _campaign(value)[1]


def _store_uri(folder: Path) -> str:
    return "sqlite:///" + str(folder / STORE_FILE)


@callback(Output("new-folder-hint", "children"), Input("new-folder", "value"))
def folder_hint(value):
    """Where the campaign will be saved."""
    try:
        name, folder = _campaign(value)
    except defs.DefinitionError as exc:
        return html.Span(f"⚠ {exc}", className="err-text")
    try:
        shown = folder.relative_to(Path.cwd())
    except ValueError:
        shown = folder
    taken = (folder / "Iteration_001").exists()
    return [
        f"Saved in {shown}/ (definitions, results and {STORE_FILE}) · "
        f"MLflow experiment “{name}”",
        (
            html.Span(" · already holds a campaign", className="err-text")
            if taken
            else None
        ),
    ]


def _save_definitions(folder: Path, space: dict, problem: dict) -> list[str]:
    defs.write_json(folder / defs.SPACE_FILE, space)
    defs.write_json(folder / defs.PROBLEM_FILE, problem)
    return [defs.SPACE_FILE, defs.PROBLEM_FILE]


@callback(
    Output("toast", "data", allow_duplicate=True),
    Input("new-save", "n_clicks"),
    State("new-folder", "value"),
    State("new-design", "value"),
    State("new-lhs-n", "value"),
    State("new-lhs-seed", "value"),
    *DEF_STATES,
    prevent_initial_call=True,
)
def save_definitions(
    n, folder, design, lhs_n, seed, *def_args
):  # pylint: disable=too-many-arguments
    """Write the definitions (and an LHS lab sheet) into the campaign folder."""
    if not n:
        return no_update
    try:
        target = _folder(folder)
        space, problem = _both(*def_args)
        written = _save_definitions(target, space, problem)
        if design == "lhs":
            sheet = _lab_sheet(_lhs(space, lhs_n, seed), problem)
            sheet.to_csv(target / defs.DESIGN_FILE, index=False)
            written.append(defs.DESIGN_FILE)
    except (defs.DefinitionError, insilico.SimulationError) as exc:
        return toast("Not saved", str(exc), "err")
    except OSError as exc:
        return toast("Not saved", f"Cannot write to {folder}: {exc}", "err")
    return toast("Saved", f"{', '.join(written)} → {target}", "ok")


@callback(
    Output("toast", "data", allow_duplicate=True),
    Output("active-job", "data", allow_duplicate=True),
    Output("url", "pathname", allow_duplicate=True),
    Output("refresh-signal", "data", allow_duplicate=True),
    Input("new-go", "n_clicks"),
    State("new-folder", "value"),
    State("new-design", "value"),
    State("new-data", "value"),
    State(MAP_CELLS, "value"),
    State(MAP_CELLS, "id"),
    State("new-lhs-n", "value"),
    State("new-lhs-seed", "value"),
    State("new-measure", "value"),
    State("new-sim-model", "value"),
    State("new-sim-celltype", "value"),
    State("new-sim-reactor", "value"),
    State("new-sim-noise", "value"),
    State("new-sim-seed", "value"),
    State("new-pop", "value"),
    State("new-gen", "value"),
    State("new-mesh", "value"),
    State("new-landscape", "value"),
    State("refresh-signal", "data"),
    *DEF_STATES,
    prevent_initial_call=True,
)
def create(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-return-statements,too-many-branches,too-many-statements
    n,
    folder,
    design,
    data_path,
    map_vals,
    map_ids,
    lhs_n,
    lhs_seed,
    measure,
    sim_model,
    sim_cell,
    sim_reactor,
    sim_noise,
    sim_seed,
    pop,
    gen,
    mesh,
    landscape,
    signal,
    *def_args,
):
    """Save the campaign files (and its MLflow store) to its folder; run iteration 1."""
    if not n:
        return no_update, no_update, no_update, no_update

    def fail(title, msg, tone="err"):
        return toast(title, msg, tone), no_update, no_update, no_update

    try:
        exp_name, target = _campaign(folder)
        space, problem = _both(*def_args)
    except defs.DefinitionError as exc:
        return fail("Check the campaign", str(exc))
    names = [v["name"] for v in space["variables"]]
    outputs = _problem_outputs(problem)
    if (target / "Iteration_001").exists():
        return fail(
            "Folder already holds a campaign",
            f"{target} has results already — choose a new folder.",
            "warn",
        )
    if design != "lhs" and (not data_path or not Path(data_path).expanduser().exists()):
        return fail("File not found", f"Experiments: {data_path or '(empty)'}")
    if design == "lhs" and measure != "insilico":
        return fail(
            "LHS needs measurements",
            "Download the design and run it in the lab (then load it “From file”),"
            " or choose the in-silico lab.",
            "warn",
        )
    try:
        if design == "lhs":
            df = _lhs(space, lhs_n, lhs_seed)
        else:
            mapping = {cid["col"]: v for v, cid in zip(map_vals or [], map_ids or [])}
            df = _apply_map(
                _read_initial(data_path),
                mapping,
                names,
                outputs,
                need_outputs=measure != "insilico",
            )
        model = None
        if measure == "insilico":
            model = insilico_ui.spec_from(
                sim_model, sim_cell, sim_reactor, sim_noise, sim_seed
            )
            df = df[names]  # simulated outputs replace whatever the file had
            # Fail fast on incompatible inputs/outputs (one cheap simulation).
            sim = insilico.simulate(model, df.head(1), space, outputs)
            lacking = [o for o in outputs if o not in sim.columns]
            if lacking:
                return fail(
                    "Model does not fit the problem",
                    f"{insilico.describe(model)} does not provide {lacking}.",
                )
        _save_definitions(target, space, problem)
        df.to_csv(target / defs.DESIGN_FILE, index=False)
        if model is not None:
            defs.write_json(target / defs.MODEL_FILE, model)
        job_dir = (
            SETTINGS.jobs_dir / f"new-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        job_dir.mkdir(parents=True, exist_ok=True)
        csv = job_dir / "experiments.csv"
        df.to_csv(csv, index=False)
        spec = {
            "run_id": None,
            "experiment_name": exp_name,
            "run_name": exp_name,
            "tracking_uri": _store_uri(target),
            "artifact_location": str(target / "mlartifacts"),
            "iteration": 1,
            "campaign_dir": str(target),
            "investigation_space": str(target / defs.SPACE_FILE),
            "optimization_problem": str(target / defs.PROBLEM_FILE),
            "experiments_csv": str(csv),
            "nsga2_config": {
                "pop_size_per_dim": int(pop or 50),
                "n_max_gen": int(gen or 300),
                "seed": 11,
                "robustness_confidence": 0.95,
            },
            "meshgrid_points_per_dim": int(mesh or 10),
            "meshgrid": bool(landscape),
        }
        if model is not None:
            spec["simulate"] = model
        job = JOBS.submit(f"New campaign · {exp_name}", spec)
        # show the campaign's own store from now on
        SETTINGS.set_tracking_uri(spec["tracking_uri"], remember=True)
        data.clear_caches()
    except defs.DefinitionError as exc:
        return fail("Check the file's columns", str(exc))
    except insilico.SimulationError as exc:
        return fail("In-silico lab", str(exc))
    except OSError as exc:
        return fail("Cannot write campaign folder", f"{target}: {exc}")
    except RuntimeError as exc:
        return fail("Busy", str(exc), "warn")
    except Exception as exc:  # pylint: disable=broad-except
        return fail("Could not start", str(exc))
    what = (
        f"{len(df)} recipes are simulated, then iteration 1 is computed."
        if model
        else "Iteration 1 is being computed."
    )
    return (
        toast("Campaign started", f"{what} Files and MLflow store: {target}", "ok"),
        job.job_id,
        "/run",
        {"n": (signal or {}).get("n", 0) + 1, "reset": True},
    )


@callback(Output("set-jobs", "children"), Input("set-jobs-poll", "n_intervals"))
def jobs(_n):
    """Table of jobs."""
    hist = JOBS.history()
    if not hist:
        return html.Div("No jobs yet.", className="tray-empty")
    rows = []
    for j in hist:
        tone = {"running": "warning", "succeeded": "success", "failed": "danger"}.get(
            j.status, "neutral"
        )
        rows.append(
            html.Tr(
                [
                    html.Td(dt.datetime.fromtimestamp(j.started).strftime("%H:%M:%S")),
                    html.Td(j.title, style={"fontWeight": 600}),
                    html.Td(badge(j.status, tone)),
                    html.Td(j.stage),
                    html.Td(
                        (
                            f"{((j.finished or j.started) - j.started):.0f}s"
                            if j.finished
                            else "…"
                        ),
                        className="mono",
                    ),
                    html.Td((j.run_id or "")[:8], className="mono muted"),
                ]
            )
        )
    return html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th(h)
                        for h in (
                            "Started",
                            "Job",
                            "Status",
                            "Stage",
                            "Duration",
                            "Run",
                        )
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        className="simple-table",
    )
