"""Surrogate model: GP mean / uncertainty landscapes from the logged meshgrid."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import ALL, Input, Output, State, callback, dcc, html

from .. import data
from ..components import (
    card,
    dropdown,
    empty_state,
    field,
    page_header,
    segmented,
    plot_export,
    plot_note,
)
from ..theme import BLUES, COLORS, ORANGES, GRAPH_CONFIG, empty_figure, style
from .common import no_context, sel_key, unpack


def layout():
    """Page layout."""
    return html.Div(
        className="page",
        children=[
            html.Div(id="md-header"),
            html.Div(
                className="grid split",
                children=[
                    card(
                        [
                            html.Div(
                                className="pf-toolbar",
                                children=[
                                    dcc.Checklist(
                                        id="md-overlays",
                                        options=[
                                            {"label": "Experiments", "value": "exp"},
                                            {
                                                "label": "Pareto recipes",
                                                "value": "pareto",
                                            },
                                            {"label": "Selected batch", "value": "sel"},
                                        ],
                                        value=["exp", "sel"],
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
                                id="md-contour",
                                config=GRAPH_CONFIG,
                                className="graph",
                                style={"height": "560px"},
                            ),
                        ],
                        title="Response surface",
                        footer=plot_note(
                            "Gaussian-process prediction (mean μ or uncertainty σ)"
                            " of the chosen output over two inputs; the remaining"
                            " inputs are averaged, maximised or held fixed (slice)."
                            " Squares are experiments, orange marks the selected"
                            " batch."
                        ),
                        subtitle="GP prediction over two inputs",
                        tools=[
                            segmented(
                                "md-stat",
                                [
                                    {"label": "Mean μ", "value": "mean"},
                                    {"label": "Uncertainty σ", "value": "std"},
                                ],
                                "mean",
                            ),
                            plot_export("md-contour", "response_surface"),
                        ],
                        body_class="tight",
                    ),
                    html.Div(
                        className="stack",
                        children=[
                            card(
                                html.Div(
                                    className="stack",
                                    style={"gap": "12px"},
                                    children=[
                                        field("Output", dropdown("md-out")),
                                        field("X input", dropdown("md-x")),
                                        field("Y input", dropdown("md-y")),
                                        field(
                                            "Other inputs",
                                            segmented(
                                                "md-agg",
                                                [
                                                    {
                                                        "label": "Average",
                                                        "value": "mean",
                                                    },
                                                    {"label": "Max", "value": "max"},
                                                    {
                                                        "label": "Slice",
                                                        "value": "slice",
                                                    },
                                                ],
                                                "mean",
                                            ),
                                            hint="How the remaining dimensions are collapsed.",
                                        ),
                                        html.Div(id="md-slices"),
                                    ],
                                ),
                                title="View",
                            ),
                        ],
                    ),
                ],
            ),
            card(
                dcc.Graph(id="md-profiles", config=GRAPH_CONFIG, className="graph"),
                title="Main-effect profiles",
                footer=plot_note(
                    "Effect of one input at a time with all others averaged. The band"
                    " is ±σ of the prediction; dots are the experiments."
                ),
                tools=[plot_export("md-profiles", "main_effect_profiles")],
                subtitle=(
                    "Prediction along each input, averaged over"
                    " the others (band = ±σ where available)"
                ),
                class_name="mt",
                body_class="tight",
            ),
        ],
    )


def _grids(run_id, iteration):
    mean = data.load_csv(run_id, iteration, "meshgrid")
    std = data.load_csv(run_id, iteration, "meshgrid_std")
    return mean, std


@callback(
    Output("md-header", "children"),
    Output("md-out", "options"),
    Output("md-out", "value"),
    Output("md-x", "options"),
    Output("md-x", "value"),
    Output("md-y", "options"),
    Output("md-y", "value"),
    Output("md-stat", "options"),
    Input("ctx", "data"),
)
def init(context):
    """Header and selector options."""
    _e, run_id, iteration = unpack(context)
    stat_opts = [
        {"label": "Mean μ", "value": "mean"},
        {"label": "Uncertainty σ", "value": "std"},
    ]
    blank = [[], None, [], None, [], None, stat_opts]
    if not run_id or iteration is None:
        return [html.Div([page_header("Surrogate Model"), no_context()]), *blank]
    mean, std = _grids(run_id, iteration)
    xs = [x for x in data.x_labels(run_id) if mean is not None and x in mean.columns]
    if mean is None or not xs:
        return [
            html.Div(
                [
                    page_header("Surrogate Model", f"Iteration {iteration}"),
                    empty_state(
                        "No surrogate landscape for this iteration",
                        "It is off by default: tick “Compute the surrogate "
                        "landscape” on the Next Iteration page and re-run "
                        "(or recompute) this iteration.",
                        icon_name="model",
                    ),
                ]
            ),
            *blank,
        ]
    ys = [c for c in mean.columns if c not in xs]
    if std is None:
        stat_opts[1]["disabled"] = True
        stat_opts[1]["label"] = "Uncertainty σ (not logged)"
    n_pts = len(mean)
    header = page_header(
        "Surrogate Model",
        (
            f"Iteration {iteration} · Gaussian-process predictions"
            f" on a {n_pts:,}-point grid over {len(xs)} inputs"
        ),
        eyebrow="Decide",
    )
    xo = [{"label": x, "value": x} for x in xs]
    return [
        header,
        [{"label": y, "value": y} for y in ys],
        ys[0] if ys else None,
        xo,
        xs[0],
        xo,
        xs[1] if len(xs) > 1 else xs[0],
        stat_opts,
    ]


@callback(
    Output("md-slices", "children"),
    Input("md-agg", "value"),
    Input("md-x", "value"),
    Input("md-y", "value"),
    State("ctx", "data"),
)
def slice_controls(agg, x, y, context):
    """Sliders for the dimensions not shown when slicing."""
    if agg != "slice":
        return None
    _e, run_id, iteration = unpack(context)
    mean, _ = _grids(run_id, iteration)
    if mean is None:
        return None
    others = [c for c in data.x_labels(run_id) if c in mean.columns and c not in (x, y)]
    out = []
    for col in others:
        vals = np.sort(mean[col].unique())
        out.append(
            field(
                col,
                dcc.Slider(
                    id={"type": "md-slice", "col": col},
                    min=0,
                    max=len(vals) - 1,
                    step=1,
                    value=len(vals) // 2,
                    marks=(
                        {i: f"{v:.3g}" for i, v in enumerate(vals)}
                        if len(vals) <= 6
                        else {0: f"{vals[0]:.3g}", len(vals) - 1: f"{vals[-1]:.3g}"}
                    ),
                    allow_direct_input=False,
                ),
            )
        )
    return out or html.Div("No other inputs to slice.", className="field-hint")


def _collapse(df, x, y, z, agg, slices):
    if agg == "slice" and slices:
        for col, idx in slices.items():
            vals = np.sort(df[col].unique())
            df = df[np.isclose(df[col], vals[min(idx, len(vals) - 1)])]
    fn = "max" if agg == "max" else "mean"
    piv = df.groupby([y, x])[z].agg(fn).unstack(x)
    return piv


@callback(
    Output("md-contour", "figure"),
    Input("md-out", "value"),
    Input("md-x", "value"),
    Input("md-y", "value"),
    Input("md-stat", "value"),
    Input("md-agg", "value"),
    Input({"type": "md-slice", "col": ALL}, "value"),
    Input("md-overlays", "value"),
    Input("theme", "data"),
    State({"type": "md-slice", "col": ALL}, "id"),
    State("selection", "data"),
    State("ctx", "data"),
)
def contour(
    out, x, y, stat, agg, slice_vals, overlays, theme, slice_ids, selection, context
):  # pylint: disable=too-many-arguments,too-many-locals
    """Contour of the GP prediction."""
    _e, run_id, iteration = unpack(context)
    if not run_id or not out or not x or not y:
        return empty_figure("Choose an output and two inputs", theme, 560)
    if x == y:
        return empty_figure("Pick two different inputs", theme, 560)
    mean, std = _grids(run_id, iteration)
    grid = std if stat == "std" and std is not None else mean
    if grid is None or out not in grid.columns:
        return empty_figure("No prediction data", theme, 560)
    slices = {
        i["col"]: v for i, v in zip(slice_ids or [], slice_vals or []) if v is not None
    }
    piv = _collapse(grid, x, y, out, agg, slices)
    label = f"σ({out})" if grid is std else out
    fig = go.Figure(
        go.Contour(
            x=piv.columns.to_numpy(),
            y=piv.index.to_numpy(),
            z=piv.to_numpy(),
            colorscale=ORANGES if grid is std else BLUES,
            contours={
                "coloring": "heatmap",
                "showlabels": True,
                "labelfont": {"size": 10, "color": "white"},
            },
            line={"width": 0.5, "color": "rgba(255,255,255,.35)"},
            colorbar={"title": {"text": label, "side": "right"}, "thickness": 12},
            hovertemplate=(
                f"{x}: %{{x:.4g}}<br>{y}: %{{y:.4g}}"
                f"<br>{label}: %{{z:.4g}}<extra></extra>"
            ),
        )
    )
    overlays = overlays or []
    if "pareto" in overlays:
        pf = data.load_csv(run_id, iteration, "pareto")
        if pf is not None and x in pf and y in pf:
            fig.add_scatter(
                x=pf[x],
                y=pf[y],
                mode="markers",
                name="Pareto recipes",
                marker={
                    "size": 5,
                    "color": "rgba(255,255,255,.75)",
                    "line": {"width": 0.5, "color": COLORS["outline"]},
                },
            )
    if "exp" in overlays:
        exp = data.load_csv(run_id, iteration, "experiments")
        if exp is not None and x in exp and y in exp:
            fig.add_scatter(
                x=exp[x],
                y=exp[y],
                mode="markers",
                name="Experiments",
                marker={
                    "size": 10,
                    "symbol": "square",
                    "color": COLORS["experiment"],
                    "line": {"width": 1.5, "color": "white"},
                },
                hovertemplate=f"Experiment<br>{x}: %{{x:.4g}}<br>{y}: %{{y:.4g}}"
                + (f"<br>{out}: %{{text}}" if out in exp else "")
                + "<extra></extra>",
                text=exp[out].map(lambda v: f"{v:.4g}") if out in exp else None,
            )
    if "sel" in overlays:
        ids = (selection or {}).get(sel_key(run_id, iteration), [])
        pf = data.load_csv(run_id, iteration, "pareto")
        if ids and pf is not None and x in pf and y in pf:
            sub = pf[pf["RecipeID"].isin(ids)]
            fig.add_scatter(
                x=sub[x],
                y=sub[y],
                mode="markers+text",
                name="Selected",
                text=sub["RecipeID"].astype(str),
                textposition="top center",
                textfont={"color": "white", "size": 10},
                marker={
                    "size": 15,
                    "symbol": "star",
                    "color": COLORS["selected"],
                    "line": {"width": 1, "color": COLORS["selected_line"]},
                },
            )
    style(fig, theme, 560)
    fig.update_layout(dragmode="zoom", legend={"y": 1.02})
    fig.update_xaxes(title_text=x, showgrid=False)
    fig.update_yaxes(title_text=y, showgrid=False)
    return fig


@callback(
    Output("md-profiles", "figure"),
    Input("md-out", "value"),
    Input("theme", "data"),
    State("ctx", "data"),
)
def profiles(out, theme, context):
    """Main-effect line per input."""
    _e, run_id, iteration = unpack(context)
    if not run_id or not out:
        return empty_figure("Choose an output", theme, 260)
    mean, std = _grids(run_id, iteration)
    if mean is None or out not in mean:
        return empty_figure("No prediction data", theme, 260)
    xs = [x for x in data.x_labels(run_id) if x in mean.columns]
    fig = make_subplots(
        rows=1,
        cols=len(xs),
        shared_yaxes=True,
        horizontal_spacing=0.03,
        subplot_titles=xs,
    )
    exp = data.load_csv(run_id, iteration, "experiments")
    for i, x in enumerate(xs, start=1):
        m = mean.groupby(x)[out].mean()
        if std is not None and out in std:
            s = std.groupby(x)[out].mean()
            fig.add_scatter(
                x=np.concatenate([m.index, m.index[::-1]]),
                y=np.concatenate([m.values + s.values, (m.values - s.values)[::-1]]),
                fill="toself",
                fillcolor="rgba(31,78,121,.14)",
                line={"width": 0},
                hoverinfo="skip",
                showlegend=False,
                row=1,
                col=i,
            )
        fig.add_scatter(
            x=m.index,
            y=m.values,
            mode="lines",
            line={"color": COLORS["pareto"], "width": 2.5},
            showlegend=False,
            row=1,
            col=i,
            hovertemplate=f"{x}: %{{x:.4g}}<br>{out}: %{{y:.4g}}<extra></extra>",
        )
        if exp is not None and x in exp and out in exp:
            fig.add_scatter(
                x=exp[x],
                y=exp[out],
                mode="markers",
                marker={"size": 6, "color": COLORS["experiment"], "opacity": 0.7},
                showlegend=False,
                row=1,
                col=i,
                hovertemplate=f"{x}: %{{x:.4g}}<br>{out}: %{{y:.4g}}<extra>experiment</extra>",
            )
    style(fig, theme, 280)
    fig.update_layout(dragmode="zoom", margin={"l": 8, "r": 8, "t": 36, "b": 8})
    fig.update_annotations(font={"size": 11})
    fig.update_yaxes(title_text=out, row=1, col=1)
    return fig
