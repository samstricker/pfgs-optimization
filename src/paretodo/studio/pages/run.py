"""Next iteration: enter lab results for the batch and compute the next front."""

# One page = layout + its callbacks; splitting it would scatter related logic.
# pylint: disable=too-many-lines

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import time


import pandas as pd
from dash import (
    ALL,
    Input,
    Output,
    State,
    callback,
    ctx,
    dash_table,
    dcc,
    html,
    no_update,
)

from .. import analysis as an
from .. import data, insilico
from ..components import badge, card, empty_state, field, icon, page_header, segmented
from ..config import SETTINGS
from ..jobs import JOBS
from . import insilico_ui
from .common import no_context, sel_key, toast, unpack

NSGA_DEFAULTS = {
    "pop_size_per_dim": 50,
    "n_max_gen": 300,
    "seed": 11,
    "robustness_confidence": 0.95,
    "mesh": 10,
}


def layout():
    """Page layout."""
    return html.Div(
        className="page",
        children=[
            html.Div(id="run-header"),
            html.Div(id="run-stepper"),
            html.Div(
                className="grid split-wide",
                children=[
                    html.Div(
                        className="stack",
                        children=[
                            card(
                                [
                                    html.Div(
                                        id="run-batch-hint",
                                        className="field-hint",
                                        style={"marginBottom": "10px"},
                                    ),
                                    html.Div(
                                        dash_table.DataTable(
                                            id="run-table",
                                            data=[],
                                            columns=[],
                                            editable=True,
                                            row_deletable=True,
                                            style_as_list_view=True,
                                            style_table={"overflowX": "auto"},
                                            style_cell={
                                                "fontFamily": "inherit",
                                                "fontSize": "12.5px",
                                                "padding": "8px 10px",
                                                "textAlign": "right",
                                                "minWidth": "90px",
                                            },
                                            style_header={
                                                "fontWeight": 600,
                                                "textAlign": "right",
                                            },
                                            css=[
                                                {
                                                    "selector": ".dash-spreadsheet-menu",
                                                    "rule": "display:none",
                                                }
                                            ],
                                        ),
                                        className="table-scroll",
                                    ),
                                    html.Div(
                                        id="run-validation",
                                        className="callout",
                                        style={"marginTop": "12px"},
                                    ),
                                ],
                                title="Lab results",
                                subtitle=(
                                    "Type or paste measured outputs for each recipe —"
                                    " inputs can be adjusted to what was actually run"
                                ),
                                tools=[
                                    html.Button(
                                        [icon("download"), "Load batch"],
                                        id="run-load",
                                        className="btn btn-sm",
                                        title="Load the current selection / saved batch",
                                    ),
                                    html.Button(
                                        [icon("plus"), "Add recipe"],
                                        id="run-add",
                                        className="btn btn-sm",
                                        title="Add a hand-designed experiment",
                                    ),
                                    html.Button(
                                        [icon("download"), "Lab sheet"],
                                        id="run-sheet",
                                        className="btn btn-sm",
                                        title="Download the batch as CSV for the lab",
                                    ),
                                ],
                            ),
                            dcc.Upload(
                                id="run-upload",
                                children=html.Div(
                                    [
                                        icon("upload"),
                                        " Drop a results CSV here or ",
                                        html.A("browse"),
                                        html.Div(
                                            (
                                                "Columns are matched by RecipeID, or rows are"
                                                " appended if inputs and outputs are present."
                                            ),
                                            className="field-hint",
                                        ),
                                    ]
                                ),
                                className="upload",
                                multiple=False,
                            ),
                        ],
                    ),
                    html.Div(
                        className="stack",
                        children=[
                            card(
                                html.Div(
                                    className="stack",
                                    style={"gap": "12px"},
                                    children=[
                                        html.Div(id="run-sim-controls"),
                                        html.Div(
                                            className="row",
                                            style={"gap": "8px"},
                                            children=[
                                                html.Button(
                                                    [
                                                        icon("flask"),
                                                        "Run batch in silico",
                                                    ],
                                                    id="run-sim-go",
                                                    className="btn grow",
                                                    title=(
                                                        "Simulate every recipe in the"
                                                        " table and fill in its outputs"
                                                    ),
                                                ),
                                                html.Button(
                                                    [icon("grid"), "Add LHS"],
                                                    id="run-lhs-add",
                                                    className="btn",
                                                    title=(
                                                        "Append space-filling (Latin"
                                                        " hypercube) recipes"
                                                    ),
                                                ),
                                                dcc.Input(
                                                    id="run-lhs-n",
                                                    type="number",
                                                    min=1,
                                                    step=1,
                                                    value=5,
                                                    style={"width": "64px"},
                                                    # dcc.Input takes no `title`.
                                                    placeholder="n",
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                                title=html.Span(
                                    [icon("flask"), " In-silico lab"],
                                    style={
                                        "display": "inline-flex",
                                        "gap": "6px",
                                        "alignItems": "center",
                                    },
                                ),
                                subtitle=(
                                    "Run the batch on a simulator instead of the lab"
                                ),
                            ),
                        ],
                    ),
                ],
            ),
            # Compute settings and the job log side by side.
            html.Div(
                className="grid split-narrow mt",
                style={"alignItems": "start"},
                children=[
                    card(
                        html.Div(
                            className="stack",
                            style={"gap": "12px"},
                            children=[
                                field(
                                    "Mode",
                                    segmented(
                                        "run-mode",
                                        [
                                            {
                                                "label": "Next iteration",
                                                "value": "next",
                                            },
                                            {
                                                "label": "Recompute current",
                                                "value": "recompute",
                                            },
                                        ],
                                        "next",
                                    ),
                                    hint=html.Span(id="run-mode-hint"),
                                ),
                                html.Div(
                                    className="grid cols-2",
                                    style={"gap": "10px"},
                                    children=[
                                        field(
                                            "Population / dim",
                                            dcc.Input(
                                                id="run-pop",
                                                type="number",
                                                min=2,
                                                step=1,
                                                value=NSGA_DEFAULTS["pop_size_per_dim"],
                                            ),
                                        ),
                                        field(
                                            "Generations",
                                            dcc.Input(
                                                id="run-gen",
                                                type="number",
                                                min=1,
                                                step=1,
                                                value=NSGA_DEFAULTS["n_max_gen"],
                                            ),
                                        ),
                                        field(
                                            "Seed",
                                            dcc.Input(
                                                id="run-seed",
                                                type="number",
                                                step=1,
                                                value=NSGA_DEFAULTS["seed"],
                                            ),
                                        ),
                                        field(
                                            "Robust conf.",
                                            dcc.Input(
                                                id="run-conf",
                                                type="number",
                                                min=0.5,
                                                max=0.999,
                                                step=0.01,
                                                value=NSGA_DEFAULTS[
                                                    "robustness_confidence"
                                                ],
                                            ),
                                        ),
                                        field(
                                            "Grid points / dim",
                                            dcc.Input(
                                                id="run-mesh",
                                                type="number",
                                                min=2,
                                                max=60,
                                                step=1,
                                                value=NSGA_DEFAULTS["mesh"],
                                            ),
                                            hint=html.Span(id="run-mesh-hint"),
                                        ),
                                    ],
                                ),
                                dcc.Checklist(
                                    id="run-fronts",
                                    options=[
                                        {
                                            "label": (
                                                "Also compute the manufacturing"
                                                " front (minimise σ)"
                                            ),
                                            "value": "manufacturing",
                                        }
                                    ],
                                    value=[],
                                    className="switch-list",
                                ),
                                dcc.Checklist(
                                    id="run-landscape",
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
                                html.Div(id="run-summary", className="callout"),
                                html.Button(
                                    [
                                        icon("rocket"),
                                        html.Span("Run iteration", id="run-go-label"),
                                    ],
                                    id="run-go",
                                    className="btn btn-primary btn-lg",
                                ),
                            ],
                        ),
                        title="Compute",
                        subtitle="Train the GP on all data and build the next Pareto front",
                    ),
                    html.Div(id="run-job"),
                ],
            ),
            dcc.Download(id="run-download"),
        ],
    )


insilico_ui.register("run-sim")


# --- Batch table -----------------------------------------------------------
def _labels(run_id, iteration):
    xs = data.x_labels(run_id)
    ys = data.y_labels(run_id, iteration)
    return xs, ys


def _rows_from_source(run_id, iteration, selection):
    """Batch rows: current selection → saved batch → empty."""
    xs, ys = _labels(run_id, iteration)
    pf = data.load_csv(run_id, iteration, "pareto")
    ids = (selection or {}).get(sel_key(run_id, iteration), [])
    src = None
    origin = ""
    if pf is not None and ids:
        src = pf[pf["RecipeID"].isin(ids)]
        origin = "current selection"
    if src is None or src.empty:
        saved = data.load_csv(run_id, iteration, "selected")
        if saved is not None:
            src, origin = saved, "batch saved in MLflow"
    if src is None or src.empty:
        return [], "nothing selected"
    cats = data.categories(run_id)
    rows = []
    for _, r in src.iterrows():
        row = {
            "RecipeID": (
                str(int(r["RecipeID"]))
                if "RecipeID" in r and pd.notna(r["RecipeID"])
                else ""
            )
        }
        for x in xs:
            if x not in r or pd.isna(r[x]):
                row[x] = None
            else:
                row[x] = str(r[x]) if x in cats else float(r[x])
        for y in ys:
            row[y] = None
            if f"true_{y}" in r and pd.notna(r[f"true_{y}"]):
                row[y] = None  # never prefill with simulator truth
        rows.append(row)
    return rows, origin


def _cell_value(col, value, cats):
    """Table value: category labels stay text, everything else is a number."""
    return str(value).strip() if col in cats else float(value)


def _columns(xs, ys, cats=None):
    cats = cats or {}
    cols = [{"name": ["", "Recipe"], "id": "RecipeID", "editable": False}]
    num = {"specifier": ".6~g"}
    cols += [
        {"name": ["Measured outputs", y], "id": y, "type": "numeric", "format": num}
        for y in ys
    ]
    cols += [
        (
            {"name": ["Inputs (as run)", x], "id": x, "type": "text"}
            if x in cats
            else {
                "name": ["Inputs (as run)", x],
                "id": x,
                "type": "numeric",
                "format": num,
            }
        )
        for x in xs
    ]
    return cols


@callback(
    Output("run-header", "children"),
    Output("run-table", "columns"),
    Output("run-table", "data"),
    Output("run-table", "merge_duplicate_headers"),
    Output("run-table", "style_data_conditional"),
    Output("run-mode", "value"),
    Output("run-mesh", "value"),
    Output("run-sim-controls", "children"),
    Input("ctx", "data"),
    State("batch", "data"),
    State("selection", "data"),
)
def init(context, batch, selection):  # pylint: disable=too-many-locals
    """Prepare the batch table for the current iteration."""
    _e, run_id, iteration = unpack(context)
    if not run_id or iteration is None:
        return (
            html.Div([page_header("Next Iteration"), no_context()]),
            [],
            [],
            True,
            [],
            "next",
            no_update,
            insilico_ui.controls("run-sim"),
        )
    # Default to the model the campaign was created with, if any.
    sim_controls = insilico_ui.controls(
        "run-sim", data.load_json(run_id, "insilico_model.json")
    )
    xs, ys = _labels(run_id, iteration)
    has_front = data.artifact_path(run_id, iteration, "pareto") is not None
    stored = (batch or {}).get(sel_key(run_id, iteration))
    if stored and stored.get("rows"):
        rows, origin = stored["rows"], "your draft"
    else:
        rows, origin = _rows_from_source(run_id, iteration, selection)
    header = page_header(
        "Next Iteration",
        html.Span(
            [
                "Close the loop: ",
                html.B(f"iteration {iteration}"),
                " batch → lab results → ",
                html.B(f"iteration {iteration + 1}"),
            ]
        ),
        eyebrow="Act",
        actions=[
            dcc.Link(
                [icon("pareto"), "Back to Pareto front"],
                href="/pareto",
                className="btn",
            )
        ],
    )
    cond = [
        {
            "if": {"column_id": y, "filter_query": f"{{{y}}} is blank"},
            "backgroundColor": "var(--warning-soft)",
        }
        for y in ys
    ]
    cond += [
        {"if": {"column_id": y}, "fontWeight": 600, "color": "var(--text)"} for y in ys
    ]
    cond += [
        {"if": {"column_id": "RecipeID"}, "color": "var(--muted)", "textAlign": "left"}
    ]
    del origin
    mode = "next" if has_front else "recompute"
    mesh = max(3, min(30, int(20000 ** (1 / max(len(xs), 1)))))
    return (
        header,
        _columns(xs, ys, data.categories(run_id)),
        rows,
        True,
        cond,
        mode,
        mesh,
        sim_controls,
    )


@callback(
    Output("run-table", "data", allow_duplicate=True),
    Output("toast", "data", allow_duplicate=True),
    Input("run-sim-go", "n_clicks"),
    State("run-table", "data"),
    State("run-sim-model", "value"),
    State("run-sim-celltype", "value"),
    State("run-sim-reactor", "value"),
    State("run-sim-noise", "value"),
    State("run-sim-seed", "value"),
    State("ctx", "data"),
    prevent_initial_call=True,
    running=[(Output("run-sim-go", "disabled"), True, False)],
)
def simulate_batch(
    n, rows, model, celltype, reactor, noise, seed, context
):  # pylint: disable=too-many-arguments,too-many-locals
    """Run every recipe of the table on the chosen in-silico model."""
    _e, run_id, iteration = unpack(context)
    if not n or not run_id:
        return no_update, no_update
    if not rows:
        return no_update, toast(
            "Nothing to simulate", "Load a batch or add recipes first.", "warn"
        )
    _xs, ys = _labels(run_id, iteration)
    spec = insilico_ui.spec_from(model, celltype, reactor, noise, seed)
    usable = [y for y in ys if y in insilico.outputs(spec)]
    if not usable:
        return no_update, toast(
            "Outputs do not match",
            f"{insilico.describe(spec)} provides {insilico.outputs(spec)},"
            f" the campaign measures {ys}.",
            "err",
        )
    t0 = time.time()
    try:
        out = insilico.simulate(
            spec,
            pd.DataFrame(rows),
            data.investigation_space(run_id) or {},
            usable,
        )
    except insilico.SimulationError as exc:
        return no_update, toast("Cannot simulate", str(exc), "err")
    except Exception as exc:  # pylint: disable=broad-except
        return no_update, toast("Simulation failed", str(exc)[:300], "err")
    rows = [dict(r) for r in rows]
    for i, row in enumerate(rows):
        for y in usable:
            row[y] = float(out.iloc[i][y])
    missing = [y for y in ys if y not in usable]
    msg = (
        f"{len(rows)} recipes on {insilico.describe(spec)} in {time.time() - t0:.1f}s."
    )
    if missing:
        msg += f" Not simulated (enter by hand): {', '.join(missing)}."
    return rows, toast("In-silico results in", msg, "warn" if missing else "ok")


@callback(
    Output("run-table", "data", allow_duplicate=True),
    Output("toast", "data", allow_duplicate=True),
    Input("run-lhs-add", "n_clicks"),
    State("run-lhs-n", "value"),
    State("run-sim-seed", "value"),
    State("run-table", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def add_lhs(n, n_samples, seed, rows, context):  # pylint: disable=too-many-arguments
    """Append Latin-hypercube recipes over the investigation space."""
    _e, run_id, iteration = unpack(context)
    if not n or not run_id:
        return no_update, no_update
    xs, ys = _labels(run_id, iteration)
    rows = list(rows or [])
    n_lhs = sum(1 for r in rows if str(r.get("RecipeID", "")).startswith("lhs"))
    try:
        design = insilico.lhs_design(
            data.investigation_space(run_id) or {},
            int(n_samples or 5),
            int(seed if seed is not None else 11) + n_lhs + iteration,
        )
    except insilico.SimulationError as exc:
        return no_update, toast("Cannot build design", str(exc), "err")
    for i, rec in design.iterrows():
        row = {"RecipeID": f"lhs-{n_lhs + i + 1}"}
        cats = data.categories(run_id)
        row.update({x: _cell_value(x, rec[x], cats) for x in xs})
        row.update({y: None for y in ys})
        rows.append(row)
    return rows, toast("LHS added", f"{len(design)} space-filling recipes.", "ok")


@callback(
    Output("run-table", "data", allow_duplicate=True),
    Output("toast", "data", allow_duplicate=True),
    Input("run-load", "n_clicks"),
    Input("run-add", "n_clicks"),
    Input("run-upload", "contents"),
    State("run-upload", "filename"),
    State("run-table", "data"),
    State("selection", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def modify_rows(
    _load, _add, upload, filename, rows, selection, context
):  # pylint: disable=too-many-arguments,too-many-locals
    """Load selection, add a blank recipe or merge an uploaded CSV."""
    _e, run_id, iteration = unpack(context)
    if not run_id:
        return no_update, no_update
    xs, ys = _labels(run_id, iteration)
    cats = data.categories(run_id)
    rows = list(rows or [])
    trig = ctx.triggered_id
    if not ctx.triggered or not ctx.triggered[0].get("value"):
        return no_update, no_update
    if trig == "run-load":
        new, origin = _rows_from_source(run_id, iteration, selection)
        if not new:
            return no_update, toast(
                "Nothing to load", "Select recipes on the Pareto front first.", "warn"
            )
        return new, toast("Batch loaded", f"{len(new)} recipes from {origin}.", "ok")
    if trig == "run-add":
        space = {
            v["name"]: v
            for v in (data.investigation_space(run_id) or {}).get("variables", [])
        }
        n_custom = sum(
            1 for r in rows if str(r.get("RecipeID", "")).startswith("custom")
        )
        row = {"RecipeID": f"custom-{n_custom + 1}"}
        for x in xs:
            v = space.get(x)
            if v and v.get("categories"):
                row[x] = str(v["categories"][0])
            elif v and v.get("values"):
                row[x] = float(v["values"][len(v["values"]) // 2])
            else:
                row[x] = round((v["min"] + v["max"]) / 2, 6) if v else None
        for y in ys:
            row[y] = None
        return rows + [row], no_update
    if trig == "run-upload" and upload:
        try:
            _ctype, content = upload.split(",", 1)
            df = pd.read_csv(io.StringIO(base64.b64decode(content).decode("utf-8")))
        except Exception as exc:  # pylint: disable=broad-except
            return no_update, toast("Could not read file", str(exc), "err")
        updated = 0
        if "RecipeID" in df.columns and rows:
            df["RecipeID"] = df["RecipeID"].astype(str)
            lookup = df.set_index("RecipeID")
            for row in rows:
                rid = str(row.get("RecipeID"))
                if rid in lookup.index:
                    rec = lookup.loc[rid]
                    if isinstance(rec, pd.DataFrame):
                        rec = rec.iloc[0]
                    for col in xs + ys:
                        if col in rec.index and pd.notna(rec[col]):
                            row[col] = _cell_value(col, rec[col], cats)
                    updated += 1
            return rows, toast(
                "Results merged",
                f"Updated {updated} of {len(rows)} recipes from {filename}.",
                "ok" if updated else "warn",
            )
        if set(xs) <= set(df.columns):
            for i, rec in df.iterrows():
                row = {"RecipeID": str(rec.get("RecipeID", f"upload-{i + 1}"))}
                for col in xs + ys:
                    row[col] = (
                        _cell_value(col, rec[col], cats)
                        if col in rec.index and pd.notna(rec[col])
                        else None
                    )
                rows.append(row)
            return rows, toast(
                "Rows appended", f"Added {len(df)} rows from {filename}.", "ok"
            )
        return no_update, toast(
            "Columns not recognised",
            f"Expected RecipeID or the input columns {xs}.",
            "err",
        )
    return no_update, no_update


@callback(
    Output("batch", "data"),
    Input("run-table", "data"),
    State("batch", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def persist_draft(rows, batch, context):
    """Keep the operator's draft across page switches and reloads."""
    _e, run_id, iteration = unpack(context)
    if not run_id:
        return no_update
    batch = dict(batch or {})
    batch[sel_key(run_id, iteration)] = {"rows": rows or [], "saved": time.time()}
    return batch


@callback(
    Output("run-download", "data"),
    Input("run-sheet", "n_clicks"),
    State("run-table", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def lab_sheet(n, rows, context):
    """CSV for the lab (outputs left blank to be filled in)."""
    _e, _run, iteration = unpack(context)
    if not n or not rows:
        return no_update
    df = pd.DataFrame(rows)
    return dcc.send_data_frame(
        df.to_csv, f"lab_sheet_iteration_{iteration:03d}.csv", index=False
    )


# --- Validation / summary / stepper ----------------------------------------
def _validate(run_id, iteration, rows, mode):
    """Return (ok, issues, warnings, n_complete)."""
    xs, ys = _labels(run_id, iteration)
    issues, warns = [], []
    space = {
        v["name"]: v
        for v in (data.investigation_space(run_id) or {}).get("variables", [])
    }
    complete = 0
    for i, r in enumerate(rows or []):
        missing_y = [y for y in ys if r.get(y) in (None, "")]
        missing_x = [x for x in xs if r.get(x) in (None, "")]
        if missing_x:
            issues.append(f"Row {i + 1}: missing inputs {', '.join(missing_x)}")
        if missing_y:
            issues.append(
                f"Recipe {r.get('RecipeID') or i + 1}: missing {', '.join(missing_y)}"
            )
        if not missing_x and not missing_y:
            complete += 1
        for x in xs:
            v, sp = r.get(x), space.get(x)
            if sp and sp.get("categories") and v not in (None, ""):
                labels = [str(c) for c in sp["categories"]]
                if str(v).strip() not in labels:
                    issues.append(
                        f"Recipe {r.get('RecipeID') or i + 1}: {x}={v!r} is not"
                        f" one of {', '.join(labels)}"
                    )
                continue
            levels = (sp or {}).get("values")
            if levels and isinstance(v, (int, float)):
                if not any(abs(v - lv) <= 1e-9 for lv in levels):
                    warns.append(
                        f"Recipe {r.get('RecipeID') or i + 1}: {x}={an.fmt(v)} is"
                        f" not one of the listed values"
                        f" ({', '.join(an.fmt(lv) for lv in levels)})"
                    )
                continue
            if (
                sp
                and isinstance(v, (int, float))
                and not sp["min"] - 1e-9 <= v <= sp["max"] + 1e-9
            ):
                warns.append(
                    (
                        f"Recipe {r.get('RecipeID') or i + 1}: {x}={an.fmt(v)}"
                        f" outside [{an.fmt(sp['min'])}, {an.fmt(sp['max'])}]"
                    )
                )
    if mode == "next" and not rows:
        issues.append(
            "The batch is empty — add measured recipes before running the next iteration."
        )
    return not issues, issues, warns, complete


@callback(
    Output("run-validation", "children"),
    Output("run-validation", "className"),
    Output("run-summary", "children"),
    Output("run-go", "disabled"),
    Output("run-go-label", "children"),
    Output("run-stepper", "children"),
    Output("run-mode-hint", "children"),
    Output("run-mesh-hint", "children"),
    Output("run-batch-hint", "children"),
    Input("run-table", "data"),
    Input("run-mode", "value"),
    Input("run-mesh", "value"),
    Input("run-landscape", "value"),
    Input("job-poll", "n_intervals"),
    State("ctx", "data"),
    State("selection", "data"),
)
def validate(
    rows, mode, mesh, landscape, _tick, context, selection
):  # pylint: disable=too-many-locals
    """Live validation, summary and stepper state."""
    _e, run_id, iteration = unpack(context)
    if not run_id or iteration is None:
        return None, "callout", None, True, "Run iteration", None, "", "", ""
    ok, issues, warns, complete = _validate(run_id, iteration, rows, mode)
    exp = data.load_csv(run_id, iteration, "experiments")
    n_prev = len(exp) if exp is not None else 0
    n_x = len(data.x_labels(run_id))
    n_mesh = int(mesh or 0) ** n_x if mesh else 0
    target = iteration + 1 if mode == "next" else iteration
    if mode == "recompute":
        ok = n_prev >= 2
        issues = [] if ok else ["This iteration has fewer than two experiments."]
    if issues:
        msg = [
            icon("alert"),
            html.Div(
                [
                    html.B(f"{len(issues)} issue(s) to resolve"),
                    html.Ul(
                        [html.Li(t) for t in issues[:6]],
                        style={"margin": "4px 0 0", "paddingLeft": "18px"},
                    ),
                ]
            ),
        ]
        cls = "callout warn"
    elif warns:
        msg = [
            icon("info"),
            html.Div(
                [
                    html.B("Ready, with warnings"),
                    html.Ul(
                        [html.Li(t) for t in warns[:6]],
                        style={"margin": "4px 0 0", "paddingLeft": "18px"},
                    ),
                ]
            ),
        ]
        cls = "callout warn"
    else:
        msg = [
            icon("check"),
            html.Div(
                "All recipes have measured outputs."
                if mode == "next"
                else "Iteration will be recomputed with its existing data."
            ),
        ]
        cls = "callout ok"
    n_new = len(rows or []) if mode == "next" else 0
    summary = [
        icon("info"),
        html.Div(
            [
                html.Div(
                    [
                        html.B(f"{n_prev + n_new}"),
                        f" training experiments ({n_prev} existing + {n_new} new)",
                    ]
                ),
                html.Div(
                    [
                        "Writes to ",
                        html.B(f"Iteration {target}"),
                        " of ",
                        html.B(
                            data.get_run(run_id).info.run_name
                            if data.get_run(run_id)
                            else run_id
                        ),
                    ]
                ),
            ]
        ),
    ]
    busy = JOBS.active() is not None
    label = (
        "Iteration running…"
        if busy
        else (
            f"Run iteration {target}"
            if mode == "next"
            else f"Recompute iteration {target}"
        )
    )

    n_sel = len((selection or {}).get(sel_key(run_id, iteration), [])) or len(
        rows or []
    )
    job = JOBS.latest()
    done = (
        job is not None
        and job.status == "succeeded"
        and job.spec.get("run_id") == run_id
        and int(job.spec.get("iteration", -1)) == target
    )
    steps = [
        ("Choose batch", f"{n_sel} recipes", n_sel > 0, mode == "next" and n_sel == 0),
        (
            "Enter lab results",
            f"{complete}/{len(rows or [])} complete",
            ok and n_new > 0,
            mode == "next" and n_sel > 0 and not ok,
        ),
        ("Compute", "GP + NSGA-II", done, ok and not done),
        ("Review", f"iteration {target}", done, done),
    ]
    stepper = html.Div(
        className="stepper",
        children=[
            html.Div(
                className="step"
                + (" done" if is_done else "")
                + (" current" if is_cur else ""),
                children=[
                    html.Div(
                        icon("check") if is_done else str(i + 1), className="step-num"
                    ),
                    html.Div(
                        [
                            html.Div(t, className="step-title"),
                            html.Div(s, className="step-sub"),
                        ],
                        className="step-text",
                    ),
                ],
            )
            for i, (t, s, is_done, is_cur) in enumerate(steps)
        ],
    )
    mode_hint = (
        f"Appends the batch to the data and creates iteration {iteration + 1}."
        if mode == "next"
        else f"Re-trains on iteration {iteration}'s data and overwrites its front."
    )
    mesh_hint = (
        f"{n_mesh:,} grid points" + (" — large!" if n_mesh > 200_000 else "")
        if landscape
        else "landscape off"
    )
    hint = (
        f"{len(rows)} recipe(s) in this batch · your edits are kept as a draft until you run."
        if rows
        else "No batch yet — select recipes on the Pareto front, click “Load batch”, "
        "or add hand-designed recipes."
    )
    return (
        msg,
        cls,
        summary,
        (not ok) or busy,
        label,
        stepper,
        mode_hint,
        mesh_hint,
        hint,
    )


@callback(Output("run-mesh", "disabled"), Input("run-landscape", "value"))
def _mesh_enabled(landscape):
    """Grid points only matter when the landscape is computed."""
    return not landscape


# --- Launch + monitor ------------------------------------------------------
@callback(
    Output("active-job", "data"),
    Output("toast", "data", allow_duplicate=True),
    Input("run-go", "n_clicks"),
    State("run-table", "data"),
    State("run-mode", "value"),
    State("run-pop", "value"),
    State("run-gen", "value"),
    State("run-seed", "value"),
    State("run-conf", "value"),
    State("run-mesh", "value"),
    State("run-fronts", "value"),
    State("run-landscape", "value"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def launch(
    n, rows, mode, pop, gen, seed, conf, mesh, extra_fronts, landscape, context
):  # pylint: disable=too-many-arguments,too-many-locals
    """Assemble the data and start the worker."""
    if not n:
        return no_update, no_update
    _e, run_id, iteration = unpack(context)
    ok, issues, _w, _c = _validate(run_id, iteration, rows, mode)
    if mode == "next" and not ok:
        return no_update, toast("Cannot start", issues[0], "err")
    xs, ys = _labels(run_id, iteration)
    exp = data.load_csv(run_id, iteration, "experiments")
    if exp is None:
        return no_update, toast(
            "Cannot start", "Iteration has no experiments.csv.", "err"
        )
    target = iteration + 1 if mode == "next" else iteration
    new = (
        pd.DataFrame(rows or [], columns=["RecipeID"] + xs + ys)
        if mode == "next"
        else pd.DataFrame(columns=xs + ys)
    )
    cats = data.categories(run_id)
    new = new.astype({c: (str if c in cats else float) for c in xs + ys})
    combined = pd.concat([exp[xs + ys], new[xs + ys]], ignore_index=True)

    try:
        job_dir = (
            SETTINGS.jobs_dir / f"input-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        job_dir.mkdir(parents=True, exist_ok=True)
        exp_path = job_dir / "experiments.csv"
        combined.to_csv(exp_path, index=False)
        if mode == "next" and len(new):
            # Record what was actually run (with measurements) in the source iteration.
            pf = data.load_csv(run_id, iteration, "pareto")
            batch = new.copy()
            if pf is not None:
                batch["RecipeID"] = pd.to_numeric(batch["RecipeID"], errors="coerce")
            data.log_iteration_csv(run_id, iteration, "selected", batch)
        inv = data.artifact_path(run_id, None, "investigation_space.json")
        prob = data.artifact_path(run_id, None, "optimization_problem.json")
        if inv is None or prob is None:
            return no_update, toast(
                "Cannot start",
                "Run is missing investigation_space.json or optimization_problem.json.",
                "err",
            )
        spec = {
            "run_id": run_id,
            "iteration": target,
            "investigation_space": str(inv),
            "optimization_problem": str(prob),
            "experiments_csv": str(exp_path),
            "nsga2_config": {
                "pop_size_per_dim": int(pop or NSGA_DEFAULTS["pop_size_per_dim"]),
                "n_max_gen": int(gen or NSGA_DEFAULTS["n_max_gen"]),
                "seed": int(seed if seed is not None else NSGA_DEFAULTS["seed"]),
                "robustness_confidence": float(
                    conf or NSGA_DEFAULTS["robustness_confidence"]
                ),
            },
            "meshgrid_points_per_dim": int(mesh or NSGA_DEFAULTS["mesh"]),
            "meshgrid": bool(landscape),
            "fronts": ["pfgs"] + list(extra_fronts or []),
        }
        run = data.get_run(run_id)
        campaign_dir = run.data.tags.get("campaign_dir") if run is not None else None
        if campaign_dir:
            # Results of this iteration are also written to the campaign folder.
            spec["campaign_dir"] = campaign_dir
        (job_dir / "spec_preview.json").write_text(
            json.dumps(spec, indent=2), encoding="utf-8"
        )
        job = JOBS.submit(f"Iteration {target}", spec)
    except RuntimeError as exc:
        return no_update, toast("Busy", str(exc), "warn")
    except Exception as exc:  # pylint: disable=broad-except
        return no_update, toast("Could not start", str(exc), "err")
    return job.job_id, toast(
        "Iteration started",
        f"Computing iteration {target} in the background — you can keep exploring.",
        "ok",
    )


def job_panel(job):
    """Render a job card."""
    if job is None:
        return None
    tone = {
        "running": "warning",
        "succeeded": "success",
        "failed": "danger",
        "cancelled": "neutral",
    }.get(job.status, "neutral")
    bar_cls = "progress-bar" + {
        "running": " live",
        "succeeded": " ok",
        "failed": " err",
    }.get(job.status, "")
    elapsed = (job.finished or time.time()) - job.started
    lines = []
    for ln in reversed(job.lines[-300:]):
        cls = (
            "ln-stage"
            if ln.startswith("[STAGE]")
            else (
                "ln-err"
                if ("Error" in ln or ln.startswith("[ERROR]") or "Traceback" in ln)
                else "ln-dim" if "Warning" in ln else ""
            )
        )
        lines.append(html.Div(ln, className=cls))
    actions = []
    if job.status == "running":
        actions.append(
            html.Button(
                [icon("stop"), "Cancel"],
                id={"type": "job-cancel", "id": job.job_id},
                className="btn btn-sm btn-danger",
            )
        )
    if job.status == "succeeded":
        actions.append(
            html.Button(
                [icon("pareto"), f"Open {job.title}"],
                id={"type": "job-open", "id": job.job_id},
                className="btn btn-sm btn-success",
            )
        )
    return card(
        [
            html.Div(
                className="row between",
                children=[
                    html.Div(
                        [
                            badge(job.status.title(), tone),
                            html.Span(f"  {job.stage}", style={"fontWeight": 600}),
                        ]
                    ),
                    html.Span(
                        f"{job.progress:.0f}% · {elapsed:.0f}s", className="muted mono"
                    ),
                ],
            ),
            html.Div(
                html.Div(
                    className=bar_cls, style={"width": f"{max(job.progress, 3):.0f}%"}
                ),
                className="progress",
                style={"margin": "10px 0 12px"},
            ),
            (
                html.Div(
                    job.error, className="callout err", style={"marginBottom": "10px"}
                )
                if job.error
                else None
            ),
            html.Div(lines, className="console"),
        ],
        title=html.Span(
            [icon("history"), f" {job.title}"],
            style={"display": "inline-flex", "gap": "6px", "alignItems": "center"},
        ),
        subtitle=f"Job {job.job_id}",
        tools=actions,
    )


@callback(
    Output("run-job", "children"),
    Input("job-poll", "n_intervals"),
    Input("active-job", "data"),
)
def monitor(_n, job_id):
    """Live job view."""
    job = JOBS.get(job_id) or JOBS.active() or JOBS.latest()
    if job is None:
        return card(
            empty_state(
                "No iteration has been run from the Studio yet",
                "When you start one, its progress and log stream appear here.",
                icon_name="history",
            ),
            title="Job",
        )
    return job_panel(job)


@callback(
    Output("refresh-signal", "data", allow_duplicate=True),
    Output("url", "pathname", allow_duplicate=True),
    Input({"type": "job-open", "id": ALL}, "n_clicks"),
    State("refresh-signal", "data"),
    prevent_initial_call=True,
)
def open_result(clicks, signal):
    """Jump to the freshly computed iteration."""
    if not ctx.triggered or not ctx.triggered[0].get("value") or not any(clicks):
        return no_update, no_update
    job = JOBS.get(ctx.triggered_id["id"])
    if job is None:
        return no_update, no_update
    return {
        "n": (signal or {}).get("n", 0) + 1,
        "run": job.run_id,
        "iteration": int(job.spec["iteration"]),
    }, "/pareto"


@callback(
    Output("toast", "data", allow_duplicate=True),
    Input({"type": "job-cancel", "id": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def cancel(clicks):
    """Cancel a running job."""
    if not ctx.triggered or not ctx.triggered[0].get("value") or not any(clicks):
        return no_update
    JOBS.cancel(ctx.triggered_id["id"])
    return toast("Job cancelled", "The worker process was terminated.", "warn")


@callback(
    Output("refresh-signal", "data", allow_duplicate=True),
    Output("toast", "data", allow_duplicate=True),
    Output("active-job", "data", allow_duplicate=True),
    Input("job-poll", "n_intervals"),
    State("active-job", "data"),
    State("refresh-signal", "data"),
    prevent_initial_call=True,
)
def watch_completion(_n, job_id, signal):
    """Global: when a job finishes, refresh context and notify (from any page)."""
    job = JOBS.get(job_id)
    if job is None or job.status in ("running", "queued"):
        return no_update, no_update, no_update
    signal = dict(signal or {"n": 0})
    if job.status == "succeeded":
        new_signal = {
            "n": signal.get("n", 0) + 1,
            "experiment": None,
            "run": job.run_id,
            "iteration": int(job.spec["iteration"]),
        }
        exp_run = data.get_run(job.run_id) if job.run_id else None
        if exp_run is not None:
            new_signal["experiment"] = exp_run.info.experiment_id
        what = (
            "The manufacturing front is available."
            if job.spec.get("fronts") == ["manufacturing"]
            else "The new Pareto front is available."
        )
        return new_signal, toast(f"{job.title} ready", what, "ok"), None
    return (
        no_update,
        toast(f"{job.title} {job.status}", job.error or "See the job log.", "err"),
        None,
    )
