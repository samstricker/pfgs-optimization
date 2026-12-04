"""Pareto front: inspect trade-offs, apply requirements, pick the next batch."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update

from .. import analysis as an
from .. import data
from ..components import (
    table_columns,
    card,
    data_table,
    dropdown,
    empty_state,
    field,
    icon,
    page_header,
    segmented,
    plot_export,
    plot_note,
)
from ..theme import COLORS, GRAPH_CONFIG, empty_figure
from .compare_views import new_experiments
from .common import no_context, sel_key, toast, unpack
from .requirements import panel as req_panel
from .requirements import sync as req_sync
from .pareto_views import (
    PF_NOTES,
    auto_select,
    pairs_height,
    pairs_view,
    parallel_view,
    single_view,
)


def layout():
    """Page layout."""
    return html.Div(
        className="page",
        children=[
            page_header(
                "Pareto Front",
                html.Span(id="pf-subtitle"),
                eyebrow="Decide",
                actions=[
                    html.Button(
                        [icon("download"), "Export"], id="pf-export", className="btn"
                    ),
                    html.Button(
                        [icon("save"), "Save batch to MLflow"],
                        id="pf-save",
                        className="btn btn-primary",
                    ),
                ],
            ),
            html.Div(id="pf-header"),
            html.Div(
                id="pf-main",
                className="stack",
                children=[
                    card(
                        [
                            html.Div(
                                className="pf-toolbar",
                                children=[
                                    html.Div(
                                        id="pf-xy-fields",
                                        className="row grow",
                                        style={"alignItems": "flex-end"},
                                        children=[
                                            field(
                                                "X axis",
                                                dropdown("pf-x"),
                                                class_name="grow",
                                            ),
                                            field(
                                                "Y axis",
                                                dropdown("pf-y"),
                                                class_name="grow",
                                            ),
                                            field(
                                                "Colour",
                                                dropdown("pf-color"),
                                                class_name="grow",
                                            ),
                                        ],
                                    ),
                                    dcc.Checklist(
                                        id="pf-overlays",
                                        options=[
                                            {"label": "Pareto front", "value": "front"},
                                            {
                                                "label": "Dominated points",
                                                "value": "dominated",
                                            },
                                            {
                                                "label": "Excluded points",
                                                "value": "excluded",
                                            },
                                            {
                                                "label": "Selected / saved batch",
                                                "value": "sel",
                                            },
                                            {
                                                "label": "Attainment line",
                                                "value": "stair",
                                            },
                                            {"label": "Experiments", "value": "exp"},
                                            {
                                                "label": "New experiments",
                                                "value": "new",
                                            },
                                        ],
                                        # Experiments are hidden by default: the
                                        # front is about the predicted trade-offs.
                                        value=[
                                            "front",
                                            "dominated",
                                            "excluded",
                                            "sel",
                                            "stair",
                                        ],
                                        className="switch-list",
                                        inline=True,
                                        labelStyle={
                                            "display": "inline-flex",
                                            "marginRight": "14px",
                                        },
                                    ),
                                ],
                            ),
                            dcc.Graph(
                                id="pf-graph",
                                config=GRAPH_CONFIG,
                                className="graph",
                                style={"height": "560px"},
                            ),
                            html.Div(
                                id="pf-legend",
                                className="legend-inline",
                                style={"padding": "4px 10px 2px"},
                            ),
                            plot_note("", id_="pf-note"),
                        ],
                        title="Pareto front",
                        subtitle=(
                            "Click a point to add/remove it · lasso or box to add"
                            " many · double-click to reset zoom"
                        ),
                        tools=[
                            segmented(
                                "pf-view",
                                [
                                    {"label": "Pairs", "value": "pairs"},
                                    {"label": "Single 2-D", "value": "2d"},
                                    {"label": "Parallel", "value": "parallel"},
                                ],
                                "pairs",
                            ),
                            plot_export("pf-graph", "pareto_front"),
                        ],
                        body_class="tight",
                    ),
                    html.Div(
                        className="grid pf-panels",
                        children=[
                            html.Div(
                                className="stack",
                                children=[
                                    card(
                                        html.Div(id="pf-tray"),
                                        title="Next batch",
                                        subtitle="Recipes queued for the lab",
                                        tools=[
                                            html.Button(
                                                icon("trash"),
                                                id="pf-clear",
                                                className="btn btn-sm btn-ghost",
                                                title="Clear selection",
                                            ),
                                        ],
                                    ),
                                    card(
                                        [
                                            html.Div(
                                                className="row",
                                                children=[
                                                    dcc.Input(
                                                        id="pf-auto-n",
                                                        type="number",
                                                        min=1,
                                                        max=50,
                                                        step=1,
                                                        value=5,
                                                        style={"width": "70px"},
                                                    ),
                                                    html.Button(
                                                        [
                                                            icon("sparkles"),
                                                            "Auto-select",
                                                        ],
                                                        id="pf-auto",
                                                        className="btn grow",
                                                    ),
                                                ],
                                            ),
                                            html.Div(
                                                (
                                                    "Picks the recipe closest to the"
                                                    " utopia point, then spreads the"
                                                    " rest across the front (away from"
                                                    " existing experiments). Only points"
                                                    " meeting your requirements are used."
                                                ),
                                                className="field-hint",
                                                style={"marginTop": "6px"},
                                            ),
                                        ],
                                        title="Assist",
                                    ),
                                ],
                            ),
                            card(
                                html.Div(id="pf-inspector"),
                                title="Recipe inspector",
                                subtitle="Hover a point",
                            ),
                            card(
                                html.Div(id="pf-reqs", className="req-scroll"),
                                title=html.Span(
                                    [icon("filter"), " Requirements"],
                                    style={
                                        "display": "inline-flex",
                                        "gap": "6px",
                                        "alignItems": "center",
                                    },
                                ),
                                subtitle="Narrow the front with domain knowledge",
                                tools=[
                                    html.Button(
                                        "Reset",
                                        id="pf-req-reset",
                                        className="btn btn-sm btn-ghost",
                                    )
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            card(
                data_table(pd.DataFrame({"RecipeID": []}), id_="pf-sel-table"),
                title="Selected recipes",
                subtitle=html.Span(id="pf-sel-sub"),
                class_name="mt",
                body_class="flush",
                id="pf-sel-card",
            ),
            card(
                data_table(
                    pd.DataFrame({"RecipeID": []}),
                    id_="pf-table",
                    page_size=10,
                    row_selectable="multi",
                    filter_action="native",
                ),
                title="Candidate recipes",
                subtitle=html.Span(id="pf-table-sub"),
                class_name="mt",
                body_class="flush",
                id="pf-table-card",
            ),
            dcc.Download(id="pf-download"),
        ],
    )


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _front(run_id, iteration):
    df = data.load_csv(run_id, iteration, "pareto")
    if df is None:
        return None
    if "RecipeID" not in df.columns:
        df.insert(0, "RecipeID", np.arange(len(df)))
    df["RecipeID"] = df["RecipeID"].astype(int)
    return df


def _reqs_for(requirements, run_id) -> dict:
    return (requirements or {}).get(run_id or "", {}) or {}


def _feasible(df, requirements, run_id):
    return an.apply_requirements(df, _reqs_for(requirements, run_id))


def _new_since_previous(run_id, iteration, exp):
    """Experiments added since the previous iteration (None on the first one)."""
    earlier = [i for i in data.list_iterations(run_id) if i < iteration]
    if exp is None or not earlier:
        return None
    prev = data.load_csv(run_id, max(earlier), "experiments")
    return new_experiments(prev, exp, data.x_labels(run_id))


def _measured_col(obj: an.Objective, exp: pd.DataFrame | None):
    if exp is None:
        return None
    if obj.kind in (None, "μ", "R") and obj.var in exp.columns:
        return obj.var
    return None


# ---------------------------------------------------------------------------
# Header / selectors / requirements
# ---------------------------------------------------------------------------
@callback(
    Output("pf-subtitle", "children"),
    Output("pf-header", "children"),
    Output("pf-main", "style"),
    Output("pf-table-card", "style"),
    Output("pf-x", "options"),
    Output("pf-x", "value"),
    Output("pf-y", "options"),
    Output("pf-y", "value"),
    Output("pf-color", "options"),
    Output("pf-color", "value"),
    Input("ctx", "data"),
)
def init(context):
    """Header + axis options for the current front."""
    _e, run_id, iteration = unpack(context)
    blank = [[], None] * 3
    hidden = {"display": "none"}
    if not run_id or iteration is None:
        return ["", no_context(), hidden, hidden, *blank]
    df = _front(run_id, iteration)
    if df is None:
        return [
            f"Iteration {iteration}",
            card(
                empty_state(
                    "No Pareto front for this iteration",
                    [
                        "This iteration has experiments but no front yet. Generate one on the ",
                        dcc.Link("Next Iteration", href="/run"),
                        " page (mode “Recompute current”).",
                    ],
                    icon_name="pareto",
                )
            ),
            hidden,
            hidden,
            *blank,
        ]
    objs = an.objectives(df)
    xs = data.x_labels(run_id)
    preds = [
        c
        for c in df.columns
        if c not in xs and c != "RecipeID" and not c.startswith("obj:")
    ]
    obj_opts = [{"label": o.label, "value": o.column} for o in objs]
    color_opts = (
        [{"label": "None", "value": "__none__"}]
        + obj_opts
        + [{"label": f"pred. {c}", "value": c} for c in preds]
        + [{"label": c, "value": c} for c in xs]
    )
    x0 = objs[0].column if objs else None
    y0 = objs[1].column if len(objs) > 1 else x0
    c0 = "__none__"
    subtitle = (
        f"Iteration {iteration} · {len(df)} non-dominated"
        f" candidate recipes · {len(objs)} objectives"
    )
    return [subtitle, None, {}, {}, obj_opts, x0, obj_opts, y0, color_opts, c0]


@callback(
    Output("pf-reqs", "children"),
    Input("ctx", "data"),
    Input("pf-req-reset", "n_clicks"),
    State("requirements", "data"),
)
def requirement_panel(context, _reset, requirements):
    """Sliders for every objective and input variable."""
    _e, run_id, iteration = unpack(context)
    df = _front(run_id, iteration) if run_id else None
    if df is None:
        return html.Div("No front loaded.", className="tray-empty")
    reqs = {} if ctx.triggered_id == "pf-req-reset" else _reqs_for(requirements, run_id)
    return req_panel(df, data.x_labels(run_id), reqs, "req")


@callback(
    Output("requirements", "data"),
    Output({"type": "req", "col": ALL}, "value"),
    Output({"type": "req-lo", "col": ALL}, "value"),
    Output({"type": "req-hi", "col": ALL}, "value"),
    Input({"type": "req", "col": ALL}, "value"),
    Input({"type": "req-lo", "col": ALL}, "value"),
    Input({"type": "req-hi", "col": ALL}, "value"),
    Input("pf-req-reset", "n_clicks"),
    State({"type": "req", "col": ALL}, "id"),
    State({"type": "req", "col": ALL}, "min"),
    State({"type": "req", "col": ALL}, "max"),
    State("requirements", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def store_requirements(
    values, typed_lo, typed_hi, _reset, ids, mins, maxs, requirements, context
):  # pylint: disable=too-many-arguments,too-many-locals
    """Single writer for requirement ranges: slider and number boxes stay in sync."""
    _e, run_id, _it = unpack(context)
    requirements = dict(requirements or {})
    trig = ctx.triggered_id
    reqs, sliders, los, his = req_sync(
        trig,
        values,
        typed_lo,
        typed_hi,
        ids,
        mins,
        maxs,
        trig == "pf-req-reset",
        "req",
    )
    if run_id:
        requirements[run_id] = reqs
    return requirements, sliders, los, his


# ---------------------------------------------------------------------------
# Selection logic (single writer)
# ---------------------------------------------------------------------------
@callback(
    Output("selection", "data"),
    Output("toast", "data", allow_duplicate=True),
    Input("pf-graph", "clickData"),
    Input("pf-graph", "selectedData"),
    Input("pf-table", "selected_row_ids"),
    Input("pf-auto", "n_clicks"),
    Input("pf-clear", "n_clicks"),
    Input({"type": "chip-x", "id": ALL}, "n_clicks"),
    State("pf-table", "data"),
    State("pf-auto-n", "value"),
    State("selection", "data"),
    State("requirements", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def update_selection(
    click,
    lasso,
    table_ids,
    _auto,
    _clear,
    chip_clicks,
    table_data,
    auto_n,
    selection,
    requirements,
    context,
):  # pylint: disable=too-many-arguments,too-many-locals,too-many-branches
    """Every way of changing the batch funnels through here."""
    _e, run_id, iteration = unpack(context)
    if not run_id or iteration is None:
        return no_update, no_update
    key = sel_key(run_id, iteration)
    selection = dict(selection or {})
    current = list(selection.get(key, []))
    trig = ctx.triggered_id
    message = no_update

    if trig == "pf-graph" and ctx.triggered[0]["prop_id"].endswith("clickData"):
        pts = (click or {}).get("points", [])
        ids = [
            (
                int(p["customdata"][0])
                if isinstance(p.get("customdata"), list)
                else int(p["customdata"])
            )
            for p in pts
            if p.get("customdata") is not None
        ]
        for rid in ids:
            if rid in current:
                current.remove(rid)
            else:
                current.append(rid)
    elif trig == "pf-graph":
        pts = (lasso or {}).get("points", [])
        for p in pts:
            cd = p.get("customdata")
            if cd is None:
                continue
            rid = int(cd[0]) if isinstance(cd, list) else int(cd)
            if rid not in current:
                current.append(rid)
    elif trig == "pf-table":
        visible = {int(r["RecipeID"]) for r in (table_data or [])}
        chosen = [int(i) for i in (table_ids or [])]
        current = [r for r in current if r not in visible or r in chosen] + [
            r for r in chosen if r not in current
        ]
    elif trig == "pf-clear":
        current = []
    elif isinstance(trig, dict) and trig.get("type") == "chip-x":
        if not ctx.triggered or not ctx.triggered[0].get("value"):
            return no_update, no_update
        del chip_clicks
        current = [r for r in current if r != trig["id"]]
    elif trig == "pf-auto":
        df = _front(run_id, iteration)
        if df is None:
            return no_update, no_update
        try:
            picked = auto_select(df, run_id, iteration, int(auto_n or 5), requirements)
        except Exception as exc:  # pylint: disable=broad-except
            return no_update, toast("Auto-select failed", str(exc), "err")
        current = list(dict.fromkeys(current + picked))
        message = toast(
            "Auto-selected recipes",
            f"Added {len(picked)} recipes spread across the feasible front.",
            "ok",
        )

    if current == selection.get(key, []):
        return no_update, message
    selection[key] = current
    return selection, message


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
@callback(
    Output("pf-xy-fields", "style"),
    Output("pf-note", "children"),
    Input("pf-view", "value"),
)
def toggle_axis_fields(view):
    """Axis/colour pickers only matter for the single 2-D view."""
    note = [icon("info"), html.Span(PF_NOTES.get(view or "pairs", ""))]
    if view == "2d":
        return {"alignItems": "flex-end"}, note
    return {"display": "none"}, note


def _swatch(label, color, hollow=False):
    style_ = (
        {"background": "transparent", "border": f"1.5px solid {color}"}
        if hollow
        else {"background": color}
    )
    return html.Span([html.Span(className="swatch", style=style_), label])


@callback(
    Output("pf-graph", "figure"),
    Output("pf-legend", "children"),
    Output("pf-graph", "style"),
    Input("pf-x", "value"),
    Input("pf-y", "value"),
    Input("pf-color", "value"),
    Input("pf-view", "value"),
    Input("pf-overlays", "value"),
    Input("selection", "data"),
    Input("requirements", "data"),
    Input("theme", "data"),
    State("ctx", "data"),
)
def figure(
    x, y, color, view, overlays, selection, requirements, theme, context
):  # pylint: disable=too-many-arguments,too-many-locals
    """Render the front in the chosen view."""
    fig, legend, height = _figure(
        x, y, color, view, overlays, selection, requirements, theme, context
    )
    return fig, legend, {"height": f"{height}px"}


def _figure(
    x, y, color, view, overlays, selection, requirements, theme, context
):  # pylint: disable=too-many-arguments,too-many-locals
    _e, run_id, iteration = unpack(context)
    if not run_id or iteration is None:
        return empty_figure("No run selected", theme, 560), None, 560
    df = _front(run_id, iteration)
    if df is None:
        return empty_figure("No Pareto front for this iteration", theme, 560), None, 560
    objs = an.objective_lookup(df)
    feas = _feasible(df, requirements, run_id)
    selected = set((selection or {}).get(sel_key(run_id, iteration), []))
    is_sel = df["RecipeID"].isin(selected)
    overlays = overlays or []
    exp = data.load_csv(run_id, iteration, "experiments")
    new = _new_since_previous(run_id, iteration, exp)

    legend = [
        html.Span(
            [
                html.Span(className="swatch", style={"background": COLORS["pareto"]}),
                f"Feasible ({int(feas.sum())})",
            ]
        ),
        html.Span(
            [
                html.Span(className="swatch", style={"background": COLORS["excluded"]}),
                f"Excluded ({int((~feas).sum())})",
            ]
        ),
        html.Span(
            [
                html.Span(className="swatch", style={"background": COLORS["selected"]}),
                f"Selected ({int(is_sel.sum())})",
            ]
        ),
    ]

    saved = data.load_csv(run_id, iteration, "selected")
    saved_ids = (
        saved["RecipeID"].astype(int).tolist()
        if saved is not None and "RecipeID" in saved.columns
        else []
    )
    if view == "pairs" or not view:
        legend = [
            _swatch("Non-dominated in that 2-D view", COLORS["pareto"]),
            *(
                [_swatch("Rest of the front", COLORS["pareto"], hollow=True)]
                if "dominated" in overlays
                else []
            ),
            _swatch(f"Excluded ({int((~feas).sum())})", COLORS["excluded"]),
            _swatch(f"Selected ({int(is_sel.sum())})", COLORS["selected"]),
        ]
        if saved_ids:
            legend.append(
                _swatch(f"Saved batch ({len(saved_ids)})", COLORS["selected"], True)
            )
        objs_list = list(objs.values())
        fig = pairs_view(
            df,
            objs_list,
            feas,
            is_sel,
            saved_ids,
            overlays,
            exp,
            lambda o: _measured_col(o, exp),
            theme,
            _reqs_for(requirements, run_id),
            new,
        )
        drawn = {t.name for t in fig.data}
        if "Experiments (measured)" in drawn:
            legend.append(_swatch("Experiments (measured)", COLORS["experiment"]))
        if any(str(n).startswith("New experiments") for n in drawn):
            legend.append(
                _swatch(f"New experiments ({len(new)})", COLORS["new_experiment"])
            )
        return fig, legend, pairs_height(len(objs_list))
    if view == "parallel":
        return (
            parallel_view(
                df,
                list(objs.values()),
                data.x_labels(run_id),
                feas,
                is_sel,
                theme,
                _reqs_for(requirements, run_id),
                overlays,
                categories=data.categories(run_id),
            ),
            legend,
            560,
        )

    if not x or not y or x not in df or y not in df:
        return empty_figure("Choose X and Y axes", theme, 560), legend, 560
    fig = single_view(
        df,
        x,
        y,
        color,
        objs,
        feas,
        is_sel,
        overlays,
        exp,
        saved_ids,
        legend,
        theme,
        f"{run_id}:{iteration}:{x}:{y}",
        _reqs_for(requirements, run_id),
        new,
    )
    return fig, legend, 560


# ---------------------------------------------------------------------------
# Tray, inspector, table
# ---------------------------------------------------------------------------
@callback(
    Output("pf-tray", "children"),
    Input("selection", "data"),
    Input("ctx", "data"),
)
def tray(selection, context):
    """Chips of the selected recipes."""
    _e, run_id, iteration = unpack(context)
    ids = (selection or {}).get(sel_key(run_id, iteration), [])
    saved = data.load_csv(run_id, iteration, "selected") if run_id else None
    saved_ids = (
        sorted(saved["RecipeID"].astype(int).tolist())
        if saved is not None and "RecipeID" in saved
        else None
    )
    status = None
    if saved is not None:
        same = saved_ids == sorted(ids)
        status = html.Div(
            [
                icon("check" if same else "info"),
                html.Span(
                    f"{len(saved)} recipes saved in MLflow"
                    + ("" if same else " · differs from current selection")
                ),
            ],
            className="callout ok" if same else "callout warn",
            style={"marginTop": "10px"},
        )
    if not ids:
        return [
            html.Div(
                (
                    "No recipes selected yet. Click points on the"
                    " front, lasso a region, or use Auto-select."
                ),
                className="tray-empty",
            ),
            status,
        ]
    chips = [
        html.Span(
            [
                f"#{rid}",
                html.Button(
                    icon("x"), id={"type": "chip-x", "id": rid}, title="Remove"
                ),
            ],
            className="chip",
        )
        for rid in ids
    ]
    return [
        html.Div(
            f"{len(ids)} selected",
            className="field-label",
            style={"marginBottom": "8px"},
        ),
        html.Div(chips, className="chips"),
        status,
        dcc.Link(
            [icon("arrow-right"), "Continue to lab results"],
            href="/run",
            className="btn btn-sm",
            style={"marginTop": "12px"},
        ),
    ]


@callback(
    Output("pf-inspector", "children"),
    Input("pf-graph", "hoverData"),
    State("ctx", "data"),
)
def inspector(hover, context):
    """Details of the hovered recipe."""
    _e, run_id, iteration = unpack(context)
    pts = (hover or {}).get("points", [])
    if not pts or pts[0].get("customdata") is None:
        return html.Div(
            "Hover a point to see its recipe and predictions.", className="tray-empty"
        )
    cd = pts[0]["customdata"]
    rid = int(cd[0]) if isinstance(cd, list) else int(cd)
    df = _front(run_id, iteration)
    if df is None:
        return None
    row = df[df["RecipeID"] == rid]
    if row.empty:
        return None
    row = row.iloc[0]
    xs = data.x_labels(run_id)
    objs = an.objectives(df)
    preds = [
        c
        for c in df.columns
        if c not in xs and c != "RecipeID" and not c.startswith("obj:")
    ]
    items = [
        html.Div(
            f"Recipe #{rid}", className="card-title", style={"marginBottom": "8px"}
        )
    ]
    for title, cols, fmtr in (
        ("Inputs", xs, lambda c: c),
        ("Objectives", [o.column for o in objs], an.pretty),
        ("Predicted outputs", preds, lambda c: c),
    ):
        cols = [c for c in cols if c in row.index]
        if not cols:
            continue
        items.append(
            html.Div(title, className="field-label", style={"marginTop": "6px"})
        )
        items.append(
            html.Dl(
                sum(
                    (
                        [html.Dt(fmtr(c)), html.Dd(an.fmt(row[c], 5), className="mono")]
                        for c in cols
                    ),
                    [],
                ),
                className="deflist small",
            )
        )
    return items


@callback(
    Output("pf-table", "data"),
    Output("pf-table", "columns"),
    Output("pf-table-sub", "children"),
    Input("ctx", "data"),
    Input("requirements", "data"),
)
def table(context, requirements):
    """Table of feasible candidates."""
    _e, run_id, iteration = unpack(context)
    df = _front(run_id, iteration) if run_id else None
    if df is None:
        return [], [], ""
    feas = _feasible(df, requirements, run_id)
    view = _table_view(df.loc[feas], run_id)
    records = view.assign(id=view["RecipeID"]).to_dict("records")
    sub = (
        f"{int(feas.sum())} of {len(df)} meet the"
        " requirements · tick rows to add them to the batch"
    )
    return records, table_columns(view), sub


def _table_view(df, run_id):
    """RecipeID, objectives, inputs, then the other predictions."""
    xs = data.x_labels(run_id)
    objs = [o.column for o in an.objectives(df)]
    preds = [c for c in df.columns if c not in xs and c != "RecipeID" and c not in objs]
    return df[["RecipeID"] + objs + xs + preds].copy()


@callback(
    Output("pf-sel-table", "data"),
    Output("pf-sel-table", "columns"),
    Output("pf-sel-sub", "children"),
    Output("pf-sel-card", "style"),
    Input("selection", "data"),
    Input("ctx", "data"),
)
def selected_table(selection, context):
    """The recipes in the batch, in the order they were selected."""
    _e, run_id, iteration = unpack(context)
    sel = _selected_frame(run_id, iteration, selection) if run_id else None
    if sel is None:
        return [], [], "", {"display": "none"}
    view = _table_view(sel, run_id)
    sub = f"{len(view)} in the next batch · remove them in the batch panel above"
    return view.to_dict("records"), table_columns(view), sub, None


@callback(
    Output("pf-table", "selected_rows"),
    Input("selection", "data"),
    Input("pf-table", "data"),
    State("ctx", "data"),
)
def sync_table(selection, rows, context):
    """Reflect selection in the table checkboxes."""
    _e, run_id, iteration = unpack(context)
    ids = set((selection or {}).get(sel_key(run_id, iteration), []))
    return [i for i, r in enumerate(rows or []) if int(r["RecipeID"]) in ids]


# ---------------------------------------------------------------------------
# Save / export
# ---------------------------------------------------------------------------
def _selected_frame(run_id, iteration, selection):
    df = _front(run_id, iteration)
    ids = (selection or {}).get(sel_key(run_id, iteration), [])
    if df is None or not ids:
        return None
    order = {rid: i for i, rid in enumerate(ids)}
    out = df[df["RecipeID"].isin(ids)].copy()
    out["_o"] = out["RecipeID"].map(order)
    return out.sort_values("_o").drop(columns="_o")


@callback(
    Output("toast", "data", allow_duplicate=True),
    Output("pf-tray", "children", allow_duplicate=True),
    Input("pf-save", "n_clicks"),
    State("selection", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def save(n, selection, context):
    """Log the batch as selected_recipes.csv into the iteration."""
    if not n:
        return no_update, no_update
    _e, run_id, iteration = unpack(context)
    sel = _selected_frame(run_id, iteration, selection)
    if sel is None:
        return (
            toast("Nothing to save", "Select at least one recipe first.", "warn"),
            no_update,
        )
    try:
        data.log_iteration_csv(run_id, iteration, "selected", sel)
    except Exception as exc:  # pylint: disable=broad-except
        return toast("Saving failed", str(exc), "err"), no_update
    return toast(
        "Batch saved",
        f"{len(sel)} recipes logged to iteration {iteration} in MLflow.",
        "ok",
    ), tray(selection, context)


@callback(
    Output("pf-download", "data"),
    Input("pf-export", "n_clicks"),
    State("selection", "data"),
    State("requirements", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def export(n, selection, requirements, context):
    """Download the selected batch (or the feasible front if nothing selected)."""
    if not n:
        return no_update
    _e, run_id, iteration = unpack(context)
    sel = _selected_frame(run_id, iteration, selection)
    if sel is not None:
        return dcc.send_data_frame(
            sel.to_csv, f"selected_recipes_iteration_{iteration:03d}.csv", index=False
        )
    df = _front(run_id, iteration)
    if df is None:
        return no_update
    df = df[_feasible(df, requirements, run_id)]
    return dcc.send_data_frame(
        df.to_csv, f"pareto_front_iteration_{iteration:03d}.csv", index=False
    )
