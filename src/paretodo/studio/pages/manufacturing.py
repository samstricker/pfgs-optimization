"""Manufacturing front: exploit the model by minimising the uncertainty (σ)."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update

from .. import analysis as an
from .. import data
from ..components import (
    card,
    data_table,
    definition_list,
    empty_state,
    icon,
    kpi,
    page_header,
    dropdown,
    field,
    plot_export,
    plot_note,
    segmented,
    table_columns,
)
from ..config import SETTINGS
from ..jobs import JOBS
from ..theme import COLORS, GRAPH_CONFIG, empty_figure
from .common import no_context, toast, unpack
from .compare_views import new_experiments
from .requirements import panel as req_panel
from .requirements import sync as req_sync
from .requirements import translate
from .pareto_views import _legend_swatch as swatch
from .pareto_views import pairs_height, pairs_view, parallel_view, single_view

MFG_NOTES = {
    "pairs": (
        "Same pairs view as the Pareto page, for the exploitation front (σ"
        " minimised). Light-blue points are the exploration (PFGS) front for"
        " comparison — the manufacturing front trades exploration for confidence,"
        " so it sits at lower uncertainty. Red lines and shading mark your"
        " requirements."
    ),
    "2d": (
        "One projection with freely chosen axes and optional colour. Light-blue"
        " points are the PFGS front; the line is the 2-D attainment front of the"
        " recipes meeting your requirements."
    ),
    "parallel": (
        "One line per manufacturing candidate through the objectives and the process"
        " inputs. Blue = meets your requirements, grey = excluded, orange = marked."
        " Red bars show your requirements; drag along an axis to highlight a range."
    ),
}


def layout():
    """Page layout."""
    return html.Div(
        className="page",
        children=[
            page_header(
                "Manufacturing Front",
                html.Span(id="mfg-subtitle"),
                eyebrow="Exploit",
                actions=[
                    html.Button(
                        [icon("download"), "Export CSV"],
                        id="mfg-export",
                        className="btn",
                    ),
                    html.Button(
                        [icon("play"), html.Span("Compute", id="mfg-compute-label")],
                        id="mfg-compute",
                        className="btn btn-primary",
                    ),
                ],
            ),
            html.Div(
                [
                    icon("info"),
                    html.Span(
                        "The manufacturing front uses the same objectives as the"
                        " PFGS front, but every uncertainty axis σ is minimised"
                        " instead of maximised. It therefore exploits the model:"
                        " recipes that perform well where the GP is confident —"
                        " candidates for production rather than for learning."
                    ),
                ],
                className="callout",
            ),
            html.Div(id="mfg-empty", className="mt"),
            html.Div(id="mfg-kpis", className="mt"),
            html.Div(
                id="mfg-main",
                className="stack mt",
                children=[
                    card(
                        [
                            html.Div(
                                className="pf-toolbar",
                                children=[
                                    html.Div(
                                        id="mfg-xy-fields",
                                        className="row grow",
                                        style={"display": "none"},
                                        children=[
                                            field(
                                                "X axis",
                                                dropdown("mfg-x"),
                                                class_name="grow",
                                            ),
                                            field(
                                                "Y axis",
                                                dropdown("mfg-y"),
                                                class_name="grow",
                                            ),
                                            field(
                                                "Colour",
                                                dropdown("mfg-color"),
                                                class_name="grow",
                                            ),
                                        ],
                                    ),
                                    dcc.Checklist(
                                        id="mfg-overlays",
                                        options=[
                                            {
                                                "label": "Manufacturing front",
                                                "value": "front",
                                            },
                                            {
                                                "label": "Dominated points",
                                                "value": "dominated",
                                            },
                                            {
                                                "label": "PFGS front (light blue)",
                                                "value": "pfgs",
                                            },
                                            {
                                                "label": "Excluded points",
                                                "value": "excluded",
                                            },
                                            {"label": "Marked", "value": "sel"},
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
                                        value=[
                                            "front",
                                            "dominated",
                                            "pfgs",
                                            "excluded",
                                            "sel",
                                            "stair",
                                        ],
                                        className="switch-list",
                                        inline=True,
                                    ),
                                ],
                            ),
                            dcc.Graph(
                                id="mfg-graph",
                                config=GRAPH_CONFIG,
                                className="graph",
                                style={"height": "440px"},
                            ),
                            html.Div(
                                id="mfg-legend",
                                className="legend-inline",
                                style={"padding": "4px 10px 2px"},
                            ),
                        ],
                        title="Manufacturing front",
                        footer=plot_note("", id_="mfg-note"),
                        subtitle=(
                            "Click a point to mark it for manufacturing · filled ="
                            " non-dominated in that 2-D view"
                        ),
                        tools=[
                            segmented(
                                "mfg-view",
                                [
                                    {"label": "Pairs", "value": "pairs"},
                                    {"label": "Single 2-D", "value": "2d"},
                                    {"label": "Parallel", "value": "parallel"},
                                ],
                                "pairs",
                            ),
                            plot_export("mfg-graph", "manufacturing_front"),
                        ],
                        body_class="tight",
                    ),
                    html.Div(
                        className="grid pf-panels",
                        children=[
                            card(
                                html.Div(id="mfg-best"),
                                title="Recommended recipe",
                                subtitle=(
                                    "Closest to the utopia point (all objectives"
                                    " scaled to their range on this front)"
                                ),
                            ),
                            card(
                                html.Div(id="mfg-tray"),
                                title="Marked for manufacturing",
                                subtitle="Exported with “Export CSV”",
                                tools=[
                                    html.Button(
                                        icon("trash"),
                                        id="mfg-clear",
                                        className="btn btn-sm btn-ghost",
                                        title="Clear",
                                    )
                                ],
                            ),
                            card(
                                html.Div(id="mfg-reqs", className="req-scroll"),
                                title=html.Span(
                                    [icon("filter"), " Requirements"],
                                    style={
                                        "display": "inline-flex",
                                        "gap": "6px",
                                        "alignItems": "center",
                                    },
                                ),
                                subtitle="Restrict the manufacturing candidates",
                                tools=[
                                    html.Button(
                                        "Copy from Pareto page",
                                        id="mfg-req-copy",
                                        className="btn btn-sm btn-ghost",
                                        title=(
                                            "Use the requirements set on the Pareto"
                                            " page (σ bounds are matched by variable)"
                                        ),
                                    ),
                                    html.Button(
                                        "Reset",
                                        id="mfg-req-reset",
                                        className="btn btn-sm btn-ghost",
                                    ),
                                ],
                            ),
                        ],
                    ),
                    card(
                        data_table(
                            pd.DataFrame({"RecipeID": []}),
                            id_="mfg-table",
                            page_size=10,
                            row_selectable="multi",
                            filter_action="native",
                        ),
                        title="Manufacturing candidates",
                        subtitle=html.Span(id="mfg-table-sub"),
                        body_class="flush",
                    ),
                ],
            ),
            dcc.Download(id="mfg-download"),
        ],
    )


# --- helpers ---------------------------------------------------------------
def _front(run_id, iteration):
    df = data.load_csv(run_id, iteration, "manufacturing")
    if df is None:
        return None
    if "RecipeID" not in df.columns:
        df.insert(0, "RecipeID", np.arange(len(df)))
    df["RecipeID"] = df["RecipeID"].astype(int)
    return df


def utopia_distance(df: pd.DataFrame, objs: list) -> np.ndarray:
    """Distance of each recipe to the utopia point in range-scaled objectives."""
    if not objs:
        return np.zeros(len(df))
    mat = an.to_minimization(df, objs)
    lo, hi = np.nanmin(mat, axis=0), np.nanmax(mat, axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return np.sqrt((((mat - lo) / span) ** 2).sum(axis=1))


def _reqs(mfg_requirements, run_id) -> dict:
    return (mfg_requirements or {}).get(run_id or "", {}) or {}


def _key(run_id, iteration):
    return f"{run_id}:{iteration}"


def _measured(obj, exp):
    if exp is None or obj is None:
        return None
    return obj.var if obj.kind in (None, "μ", "R") and obj.var in exp else None


# --- header / kpis / recommended -----------------------------------------------
@callback(
    Output("mfg-subtitle", "children"),
    Output("mfg-empty", "children"),
    Output("mfg-kpis", "children"),
    Output("mfg-main", "style"),
    Output("mfg-compute-label", "children"),
    Output("mfg-best", "children"),
    Input("ctx", "data"),
    Input("refresh-signal", "data"),
    Input("mfg-requirements", "data"),
)
def summary(context, _signal, mfg_requirements):  # pylint: disable=too-many-locals
    """Header, KPIs and the recommended recipe."""
    _e, run_id, iteration = unpack(context)
    hidden = {"display": "none"}
    if not run_id or iteration is None:
        return "", no_context(), None, hidden, "Compute", None
    df = _front(run_id, iteration)
    if df is None:
        empty = card(
            empty_state(
                "No manufacturing front for this iteration",
                "Compute it from this iteration's experiments with the button"
                " above (same GP, σ axes minimised), or tick “Also compute the"
                " manufacturing front” on the Next Iteration page.",
                icon_name="factory",
            )
        )
        return (
            f"Iteration {iteration}",
            empty,
            None,
            hidden,
            "Compute manufacturing front",
            None,
        )
    objs = an.objectives(df)
    feas = an.apply_requirements(df, _reqs(mfg_requirements, run_id))
    ok = df[feas]
    xs = data.x_labels(run_id)
    tiles = [
        kpi(
            "Candidates",
            f"{len(ok)} / {len(df)}" if len(ok) < len(df) else str(len(df)),
            (
                "meet your requirements"
                if len(ok) < len(df)
                else "on the manufacturing front"
            ),
            icon_name="factory",
        )
    ]
    for o in objs[:3]:
        if ok.empty:
            break
        val = ok[o.column].min() if o.minimize else ok[o.column].max()
        tiles.append(
            kpi(
                f"Best {o.label}",
                an.fmt(float(val)),
                "minimised" if o.minimize else "maximised",
                icon_name="target",
            )
        )
    kpis = html.Div(className=f"grid cols-{len(tiles)}", children=tiles)
    subtitle = (
        f"Iteration {iteration} · {len(df)} candidate recipes · exploitation"
        " (σ minimised)"
    )
    if ok.empty:
        msg = html.Div(
            "No recipe meets the current requirements — relax them on the right.",
            className="tray-empty",
        )
        return subtitle, None, kpis, {}, "Recompute", msg
    best = ok.iloc[int(np.argmin(utopia_distance(ok, objs)))]
    preds = [c for c in df.columns if c not in xs and c != "RecipeID"]
    best_card = html.Div(
        [
            html.Div(
                [html.Span(f"Recipe #{int(best['RecipeID'])}", className="chip")],
                style={"marginBottom": "8px"},
            ),
            html.Div("Process inputs", className="field-label"),
            definition_list([(x, an.fmt(float(best[x]))) for x in xs if x in best]),
            html.Div("Predicted", className="field-label", style={"marginTop": "8px"}),
            definition_list([(an.pretty(c), an.fmt(float(best[c]))) for c in preds]),
        ]
    )
    return subtitle, None, kpis, {}, "Recompute", best_card


# --- figure ------------------------------------------------------------------
@callback(
    Output("mfg-xy-fields", "style"),
    Output("mfg-note", "children"),
    Input("mfg-view", "value"),
)
def view_controls(view):
    """Axis pickers only for the single 2-D view; note follows the view."""
    note = [icon("info"), html.Span(MFG_NOTES.get(view or "pairs", ""))]
    style_ = {"alignItems": "flex-end"} if view == "2d" else {"display": "none"}
    return style_, note


@callback(
    Output("mfg-x", "options"),
    Output("mfg-x", "value"),
    Output("mfg-y", "options"),
    Output("mfg-y", "value"),
    Output("mfg-color", "options"),
    Output("mfg-color", "value"),
    Input("ctx", "data"),
    Input("refresh-signal", "data"),
    State("mfg-x", "value"),
    State("mfg-y", "value"),
    State("mfg-color", "value"),
)
def axis_options(
    context, _signal, cur_x, cur_y, cur_c
):  # pylint: disable=too-many-arguments
    """Objective / colour choices for the single 2-D view."""
    _e, run_id, iteration = unpack(context)
    df = _front(run_id, iteration) if run_id and iteration is not None else None
    if df is None:
        return [], None, [], None, [], None
    objs = an.objectives(df)
    xs = data.x_labels(run_id)
    opts = [{"label": o.label, "value": o.column} for o in objs]
    cols = [o.column for o in objs]
    colour = (
        [{"label": "None", "value": "__none__"}]
        + opts
        + [{"label": x, "value": x} for x in xs if x in df.columns]
    )
    x = cur_x if cur_x in cols else (cols[0] if cols else None)
    y = cur_y if cur_y in cols else (cols[1] if len(cols) > 1 else x)
    c = cur_c if cur_c in {o["value"] for o in colour} else "__none__"
    return opts, x, opts, y, colour, c


def _pfgs_trace(fig, pfgs, cx, cy, axes=None):
    """PFGS front (exploration) behind the manufacturing points."""
    fig.add_scatter(
        x=pfgs[cx].astype(float),
        y=pfgs[cy].astype(float),
        mode="markers",
        name="PFGS front",
        marker={"size": 6, "color": COLORS["auto"], "opacity": 0.45},
        hoverinfo="skip",
        **(axes or {}),
    )


@callback(
    Output("mfg-graph", "figure"),
    Output("mfg-graph", "style"),
    Output("mfg-legend", "children"),
    Input("ctx", "data"),
    Input("mfg-view", "value"),
    Input("mfg-x", "value"),
    Input("mfg-y", "value"),
    Input("mfg-color", "value"),
    Input("mfg-overlays", "value"),
    Input("mfg-selection", "data"),
    Input("mfg-requirements", "data"),
    Input("theme", "data"),
    Input("refresh-signal", "data"),
)
def figure(
    context, view, x, y, color, overlays, selection, mfg_requirements, theme, _signal
):  # pylint: disable=too-many-arguments,too-many-locals,too-many-branches
    """Manufacturing front as pairs, a single projection or parallel coordinates."""
    _e, run_id, iteration = unpack(context)
    df = _front(run_id, iteration) if run_id and iteration is not None else None
    if df is None:
        return (
            empty_figure("No manufacturing front", theme, 400),
            {"height": "400px"},
            None,
        )
    view = view or "pairs"
    overlays = overlays or []
    objs = an.objectives(df)
    xs = data.x_labels(run_id)
    reqs = _reqs(mfg_requirements, run_id)
    feas = an.apply_requirements(df, reqs)
    marked = set((selection or {}).get(_key(run_id, iteration), []))
    is_sel = df["RecipeID"].isin(marked)
    legend = [
        swatch("Non-dominated in that 2-D view", COLORS["pareto"]),
        *(
            [swatch("Rest of the manufacturing front", COLORS["pareto"], True)]
            if "dominated" in overlays
            else []
        ),
        swatch(f"Excluded ({int((~feas).sum())})", COLORS["excluded"]),
        swatch(f"Marked ({len(marked)})", COLORS["selected"]),
    ]
    if view == "parallel":
        legend = [
            swatch(f"Meet requirements ({int(feas.sum())})", COLORS["pareto"]),
            swatch(f"Excluded ({int((~feas).sum())})", COLORS["excluded"]),
            swatch(f"Marked ({len(marked)})", COLORS["selected"]),
        ]
        fig = parallel_view(
            df,
            objs,
            xs,
            feas,
            is_sel,
            theme,
            reqs,
            overlays,
            categories=data.categories(run_id),
        )
        return fig, {"height": "560px"}, legend

    exp = data.load_csv(run_id, iteration, "experiments")
    earlier = [i for i in data.list_iterations(run_id) if i < iteration]
    new = (
        new_experiments(data.load_csv(run_id, max(earlier), "experiments"), exp, xs)
        if earlier and exp is not None
        else None
    )
    pfgs = data.load_csv(run_id, iteration, "pareto")
    pf_cols = (
        {(o.kind, o.var): o.column for o in an.objectives(pfgs)}
        if pfgs is not None
        else {}
    )
    if view == "2d":
        lookup = an.objective_lookup(df)
        if not x or not y or x not in df or y not in df:
            return (
                empty_figure("Choose X and Y axes", theme, 560),
                {"height": "560px"},
                legend,
            )
        legend = [
            swatch(f"Meet requirements ({int(feas.sum())})", COLORS["pareto"]),
            swatch(f"Excluded ({int((~feas).sum())})", COLORS["excluded"]),
            swatch(f"Marked ({len(marked)})", COLORS["selected"]),
        ]
        fig = single_view(
            df,
            x,
            y,
            color,
            lookup,
            feas,
            is_sel,
            overlays,
            exp,
            [],
            legend,
            theme,
            f"mfg:{run_id}:{iteration}:{x}:{y}",
            reqs,
            new,
        )
        ox, oy = lookup.get(x), lookup.get(y)
        cx = pf_cols.get((ox.kind, ox.var)) if ox else None
        cy = pf_cols.get((oy.kind, oy.var)) if oy else None
        if "pfgs" in overlays and cx and cy:
            n_before = len(fig.data)
            _pfgs_trace(fig, pfgs, cx, cy)
            fig.data = tuple(fig.data[n_before:]) + tuple(fig.data[:n_before])
            legend.append(swatch("PFGS front (exploration)", COLORS["auto"]))
        return fig, {"height": "560px"}, legend

    fig = pairs_view(
        df,
        objs,
        feas,
        is_sel,
        [],
        overlays,
        exp,
        lambda o: _measured(o, exp),
        theme,
        reqs,
        new,
    )
    n_before = len(fig.data)
    if "pfgs" in overlays and pf_cols:
        k = 0
        for i, ox in enumerate(objs):
            for oy in objs[i + 1 :]:
                cx, cy = pf_cols.get((ox.kind, ox.var)), pf_cols.get((oy.kind, oy.var))
                suffix = "" if k == 0 else str(k + 1)
                k += 1
                if cx and cy:
                    _pfgs_trace(
                        fig,
                        pfgs,
                        cx,
                        cy,
                        {"xaxis": "x" + suffix, "yaxis": "y" + suffix},
                    )
        fig.data = tuple(fig.data[n_before:]) + tuple(fig.data[:n_before])
    names = {t.name for t in fig.data}
    if "PFGS front" in names:
        legend.append(swatch("PFGS front (exploration)", COLORS["auto"]))
    if "Experiments (measured)" in names:
        legend.append(swatch("Experiments", COLORS["experiment"]))
    if any(str(n).startswith("New experiments") for n in names):
        legend.append(swatch("New experiments", COLORS["new_experiment"]))
    return fig, {"height": f"{pairs_height(len(objs))}px"}, legend


# --- selection, table, tray --------------------------------------------------
@callback(
    Output("mfg-selection", "data"),
    Input("mfg-graph", "clickData"),
    Input("mfg-table", "selected_row_ids"),
    Input("mfg-clear", "n_clicks"),
    State("mfg-table", "data"),
    State("mfg-selection", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def update_marked(
    click, table_ids, _clear, table_data, selection, context
):  # pylint: disable=too-many-arguments
    """Single writer for the manufacturing selection."""
    _e, run_id, iteration = unpack(context)
    if not run_id or iteration is None:
        return no_update
    key = _key(run_id, iteration)
    selection = dict(selection or {})
    current = list(selection.get(key, []))
    trig = ctx.triggered_id
    if trig == "mfg-graph":
        for p in (click or {}).get("points", []):
            cd = p.get("customdata")
            if cd is None:
                continue
            rid = int(cd[0]) if isinstance(cd, list) else int(cd)
            if rid in current:
                current.remove(rid)
            else:
                current.append(rid)
    elif trig == "mfg-table":
        visible = {int(r["RecipeID"]) for r in (table_data or [])}
        chosen = [int(i) for i in (table_ids or [])]
        current = [r for r in current if r not in visible or r in chosen] + [
            r for r in chosen if r not in current
        ]
    elif trig == "mfg-clear":
        if not ctx.triggered[0].get("value"):
            return no_update
        current = []
    if current == selection.get(key, []):
        return no_update
    selection[key] = current
    return selection


@callback(
    Output("mfg-table", "data"),
    Output("mfg-table", "columns"),
    Output("mfg-table", "selected_rows"),
    Output("mfg-tray", "children"),
    Output("mfg-table-sub", "children"),
    Input("ctx", "data"),
    Input("mfg-selection", "data"),
    Input("mfg-requirements", "data"),
    Input("refresh-signal", "data"),
)
def table(context, selection, mfg_requirements, _signal):
    """Candidates meeting the requirements, sorted by utopia distance."""
    _e, run_id, iteration = unpack(context)
    df = _front(run_id, iteration) if run_id and iteration is not None else None
    if df is None:
        return [], [], [], None, ""
    objs = an.objectives(df)
    feas = an.apply_requirements(df, _reqs(mfg_requirements, run_id))
    view = df[feas].copy()
    view.insert(1, "utopia_distance", utopia_distance(view, objs))
    view = view.sort_values("utopia_distance").reset_index(drop=True)
    view["id"] = view["RecipeID"]
    marked = list((selection or {}).get(_key(run_id, iteration), []))
    rows = [i for i, r in enumerate(view["RecipeID"]) if r in marked]
    tray = (
        html.Div(
            [html.Span(f"#{r}", className="chip") for r in marked],
            className="chips",
        )
        if marked
        else html.Div(
            "Nothing marked yet. Click points or tick rows.", className="tray-empty"
        )
    )
    cols = [c for c in table_columns(view) if c["id"] != "id"]
    sub = (
        f"{len(view)} of {len(df)} meet the requirements · sorted by distance to"
        " the utopia point"
    )
    return view.to_dict("records"), cols, rows, tray, sub


@callback(
    Output("mfg-download", "data"),
    Input("mfg-export", "n_clicks"),
    State("mfg-selection", "data"),
    State("mfg-requirements", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def export(n, selection, mfg_requirements, context):
    """Marked recipes, or every recipe meeting the requirements."""
    if not n:
        return no_update
    _e, run_id, iteration = unpack(context)
    df = _front(run_id, iteration) if run_id else None
    if df is None:
        return no_update
    marked = (selection or {}).get(_key(run_id, iteration), [])
    feasible = df[an.apply_requirements(df, _reqs(mfg_requirements, run_id))]
    out = df[df["RecipeID"].isin(marked)] if marked else feasible
    tag = "marked" if marked else ("feasible" if len(feasible) < len(df) else "front")
    return dcc.send_data_frame(
        out.to_csv, f"manufacturing_{tag}_iteration_{iteration:03d}.csv", index=False
    )


# --- requirements ------------------------------------------------------------
def _button_reqs(trig, run_id, iteration, df, mfg_requirements, pareto_requirements):
    """Requirements after a Reset / Copy click (None when neither was clicked)."""
    if trig == "mfg-req-reset":
        return {}
    if trig == "mfg-req-copy":
        source = data.load_csv(run_id, iteration, "pareto")
        return translate((pareto_requirements or {}).get(run_id, {}) or {}, source, df)
    del mfg_requirements
    return None


@callback(
    Output("mfg-reqs", "children"),
    Input("ctx", "data"),
    Input("mfg-req-reset", "n_clicks"),
    Input("mfg-req-copy", "n_clicks"),
    Input("refresh-signal", "data"),
    State("mfg-requirements", "data"),
    State("requirements", "data"),
)
def requirement_panel(
    context, _reset, _copy, _signal, mfg_requirements, pareto_requirements
):  # pylint: disable=too-many-arguments
    """Sliders + min/max boxes (rebuilt on context change, Reset or Copy)."""
    _e, run_id, iteration = unpack(context)
    df = _front(run_id, iteration) if run_id and iteration is not None else None
    if df is None:
        return html.Div("No manufacturing front loaded.", className="tray-empty")
    clicked = (
        ctx.triggered_id if ctx.triggered and ctx.triggered[0].get("value") else None
    )
    reqs = _button_reqs(
        clicked, run_id, iteration, df, mfg_requirements, pareto_requirements
    )
    if reqs is None:
        reqs = _reqs(mfg_requirements, run_id)
    return req_panel(df, data.x_labels(run_id), reqs, "mreq")


@callback(
    Output("mfg-requirements", "data", allow_duplicate=True),
    Input("mfg-req-reset", "n_clicks"),
    Input("mfg-req-copy", "n_clicks"),
    State("mfg-requirements", "data"),
    State("requirements", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def requirement_buttons(_reset, _copy, mfg_requirements, pareto_requirements, context):
    """Persist Reset / Copy (page-local inputs only, so it never fires elsewhere)."""
    if not ctx.triggered or not ctx.triggered[0].get("value"):
        return no_update
    _e, run_id, iteration = unpack(context)
    df = _front(run_id, iteration) if run_id and iteration is not None else None
    if df is None:
        return no_update
    reqs = _button_reqs(
        ctx.triggered_id, run_id, iteration, df, mfg_requirements, pareto_requirements
    )
    store = dict(mfg_requirements or {})
    store[run_id] = reqs or {}
    return store


@callback(
    Output("mfg-requirements", "data"),
    Output({"type": "mreq", "col": ALL}, "value"),
    Output({"type": "mreq-lo", "col": ALL}, "value"),
    Output({"type": "mreq-hi", "col": ALL}, "value"),
    Input({"type": "mreq", "col": ALL}, "value"),
    Input({"type": "mreq-lo", "col": ALL}, "value"),
    Input({"type": "mreq-hi", "col": ALL}, "value"),
    State({"type": "mreq", "col": ALL}, "id"),
    State({"type": "mreq", "col": ALL}, "min"),
    State({"type": "mreq", "col": ALL}, "max"),
    State("mfg-requirements", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def store_requirements(
    values, typed_lo, typed_hi, ids, mins, maxs, mfg_requirements, context
):  # pylint: disable=too-many-arguments
    """Single writer for slider / number-box edits."""
    _e, run_id, _it = unpack(context)
    reqs, sliders, los, his = req_sync(
        ctx.triggered_id, values, typed_lo, typed_hi, ids, mins, maxs, False, "mreq"
    )
    store = dict(mfg_requirements or {})
    if run_id:
        store[run_id] = reqs
    return store, sliders, los, his


# --- compute -----------------------------------------------------------------
@callback(
    Output("active-job", "data", allow_duplicate=True),
    Output("toast", "data", allow_duplicate=True),
    Input("mfg-compute", "n_clicks"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def compute(n, context):
    """Train the GP on this iteration's experiments and build the σ-min front."""
    if not n:
        return no_update, no_update
    from .run import NSGA_DEFAULTS  # pylint: disable=import-outside-toplevel

    _e, run_id, iteration = unpack(context)
    if not run_id or iteration is None:
        return no_update, toast("No run selected", "", "warn")
    exp = data.artifact_path(run_id, iteration, "experiments")
    inv = data.artifact_path(run_id, None, "investigation_space.json")
    prob = data.artifact_path(run_id, None, "optimization_problem.json")
    if exp is None or inv is None or prob is None:
        return no_update, toast(
            "Cannot compute",
            "This iteration needs experiments.csv plus the investigation space"
            " and optimization problem.",
            "err",
        )
    spec = {
        "run_id": run_id,
        "iteration": int(iteration),
        "investigation_space": str(inv),
        "optimization_problem": str(prob),
        "experiments_csv": str(exp),
        "nsga2_config": {
            k: NSGA_DEFAULTS[k]
            for k in ("pop_size_per_dim", "n_max_gen", "seed", "robustness_confidence")
        },
        "meshgrid_points_per_dim": NSGA_DEFAULTS["mesh"],
        "meshgrid": False,
        "fronts": ["manufacturing"],
    }
    try:
        job_dir = SETTINGS.jobs_dir / f"mfg-{dt.datetime.now():%Y%m%d-%H%M%S}"
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "spec_preview.json").write_text(json.dumps(spec, indent=2), "utf-8")
        job = JOBS.submit(f"Manufacturing front · iteration {iteration}", spec)
    except RuntimeError as exc:
        return no_update, toast("Busy", str(exc), "warn")
    return job.job_id, toast(
        "Manufacturing front started",
        "Running in the background — progress is shown in the top bar.",
        "ok",
    )
