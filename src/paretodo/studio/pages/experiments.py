"""Experiments: the measured data that trains the surrogate."""

from __future__ import annotations

import plotly.graph_objects as go
from dash import Input, Output, State, callback, dcc, html, no_update

from .. import data
from ..analysis import experiment_provenance
from ..components import (
    card,
    data_table,
    dropdown,
    empty_state,
    icon,
    kpi,
    page_header,
    plot_export,
    plot_note,
)
from ..theme import BLUES, COLORS, GRAPH_CONFIG, empty_figure, style
from .pareto_views import add_parallel_labels, parallel_figure
from .common import experiments_by_iteration, no_context, unpack

ORIGIN = "added_in_iteration"


def layout():
    """Page layout."""
    return html.Div(
        className="page",
        children=[
            html.Div(id="exp-header"),
            html.Div(id="exp-kpis"),
            html.Div(
                className="grid cols-2 mt",
                children=[
                    card(
                        dcc.Graph(
                            id="exp-scatter", config=GRAPH_CONFIG, className="graph"
                        ),
                        title="Explore",
                        footer=plot_note(
                            "Each point is one measured experiment. Choose any two"
                            " columns; by default the colour shows the iteration in"
                            " which the experiment was added."
                        ),
                        subtitle="Any column against any other",
                        tools=[
                            dropdown(
                                "exp-x", placeholder="x", style={"width": "170px"}
                            ),
                            dropdown(
                                "exp-y", placeholder="y", style={"width": "170px"}
                            ),
                            dropdown(
                                "exp-color",
                                placeholder="colour",
                                style={"width": "170px"},
                            ),
                            plot_export("exp-scatter", "experiments_scatter"),
                        ],
                        body_class="tight",
                    ),
                    card(
                        dcc.Graph(
                            id="exp-parcoords", config=GRAPH_CONFIG, className="graph"
                        ),
                        title="Parallel coordinates",
                        footer=plot_note(
                            "One line per experiment through its inputs and measured"
                            " outputs. Blue = earlier iterations, green = added in"
                            " this iteration. Drag along an axis to highlight a range."
                        ),
                        subtitle="Drag along an axis to filter",
                        tools=[
                            plot_export("exp-parcoords", "experiments_parallel"),
                        ],
                        body_class="tight",
                    ),
                ],
            ),
            html.Div(id="exp-table", className="mt"),
            dcc.Download(id="exp-download"),
        ],
    )


def _frame(run_id, iteration):
    frames = experiments_by_iteration(run_id)
    if iteration not in frames:
        return None, []
    df = frames[iteration].copy()
    xs = data.x_labels(run_id)
    sub = {k: v for k, v in frames.items() if k <= iteration}
    df[ORIGIN] = experiment_provenance(sub, xs).to_numpy()
    return df, xs


@callback(
    Output("exp-header", "children"),
    Output("exp-kpis", "children"),
    Output("exp-table", "children"),
    Output("exp-x", "options"),
    Output("exp-x", "value"),
    Output("exp-y", "options"),
    Output("exp-y", "value"),
    Output("exp-color", "options"),
    Output("exp-color", "value"),
    Input("ctx", "data"),
)
def render(context):
    """Header, KPIs, table and selector options."""
    _e, run_id, iteration = unpack(context)
    blank = [[], None] * 3
    if not run_id or iteration is None:
        return [page_header("Experiments"), no_context(), None, *blank]
    df, xs = _frame(run_id, iteration)
    if df is None:
        return [
            page_header("Experiments"),
            empty_state("No experiments in this iteration"),
            None,
            *blank,
        ]
    ys = [c for c in df.columns if c not in xs and c != ORIGIN]
    first = int(df[ORIGIN].min())
    n_new = int((df[ORIGIN] == iteration).sum()) if iteration != first else 0
    header = page_header(
        "Experiments",
        (
            f"Training data available at iteration {iteration}"
            " — the surrogate was fit to these measurements."
        ),
        eyebrow="Campaign data",
        actions=[
            html.Button(
                [icon("download"), "Export CSV"], id="exp-export", className="btn"
            )
        ],
    )
    kpis = html.Div(
        className="grid cols-4",
        children=[
            kpi(
                "Experiments",
                str(len(df)),
                "in training set",
                icon_name="flask",
                tone="accent",
            ),
            kpi(
                "New this iteration",
                str(n_new),
                "measured since previous iteration",
                icon_name="plus",
            ),
            kpi(
                "Process inputs",
                str(len(xs)),
                ", ".join(xs[:3]) + ("…" if len(xs) > 3 else ""),
                icon_name="settings",
            ),
            kpi(
                "Measured outputs",
                str(len(ys)),
                ", ".join(ys[:3]) + ("…" if len(ys) > 3 else ""),
                icon_name="target",
            ),
        ],
    )
    table = card(
        data_table(
            df[[ORIGIN] + xs + ys],
            id_="exp-datatable",
            page_size=15,
            filter_action="native",
            style_data_conditional=(
                [
                    {
                        "if": {"filter_query": f"{{{ORIGIN}}} = {iteration}"},
                        "backgroundColor": "var(--success-soft)",
                    },
                ]
                if n_new
                else []
            ),
        ),
        title="All experiments",
        subtitle=(
            "Rows highlighted in green were added in this"
            " iteration. Use the filter row to search."
        ),
        body_class="flush",
    )
    cols = xs + ys
    opts = [{"label": c, "value": c} for c in cols]
    color_opts = [{"label": "Iteration added", "value": ORIGIN}] + opts
    x_val = xs[0] if xs else None
    y_val = ys[0] if ys else (xs[1] if len(xs) > 1 else None)
    return [
        header,
        kpis,
        table,
        opts,
        x_val,
        opts,
        y_val,
        color_opts,
        ORIGIN,
    ]


@callback(
    Output("exp-scatter", "figure"),
    Input("exp-x", "value"),
    Input("exp-y", "value"),
    Input("exp-color", "value"),
    Input("theme", "data"),
    State("ctx", "data"),
)
def scatter(x, y, color, theme, context):
    """Scatter of two columns."""
    _e, run_id, iteration = unpack(context)
    if not run_id or not x or not y:
        return empty_figure("Select axes", theme, 420)
    df, _xs = _frame(run_id, iteration)
    if df is None or x not in df or y not in df:
        return empty_figure("No data", theme, 420)
    fig = go.Figure()
    if color == ORIGIN or not color:
        for it in sorted(df[ORIGIN].unique()):
            sub = df[df[ORIGIN] == it]
            latest = it == iteration and it != df[ORIGIN].min()
            fig.add_scatter(
                x=sub[x],
                y=sub[y],
                mode="markers",
                name=f"it. {it}" + (" (new)" if latest else ""),
                marker={
                    "size": 11 if latest else 9,
                    "color": COLORS["new_experiment"] if latest else None,
                    "line": {"width": 1.5, "color": "white"},
                    "symbol": "diamond" if latest else "circle",
                },
                hovertemplate=f"{x}: %{{x:.4g}}<br>{y}: %{{y:.4g}}<extra>it. {it}</extra>",
            )
    else:
        fig.add_scatter(
            x=df[x],
            y=df[y],
            mode="markers",
            marker={
                "size": 10,
                "color": df[color].astype(float),
                "colorscale": BLUES,
                "showscale": True,
                "colorbar": {
                    "title": {"text": color, "side": "right"},
                    "thickness": 10,
                },
                "line": {"width": 1, "color": "white"},
            },
            hovertemplate=(
                f"{x}: %{{x:.4g}}<br>{y}: %{{y:.4g}}<br>{color}:"
                f" %{{marker.color:.4g}}<extra></extra>"
            ),
            showlegend=False,
        )
    style(fig, theme, 420)
    fig.update_layout(dragmode="zoom")
    fig.update_xaxes(title_text=x)
    fig.update_yaxes(title_text=y)
    return fig


@callback(
    Output("exp-parcoords", "figure"),
    Input("ctx", "data"),
    Input("theme", "data"),
)
def parcoords(context, theme):
    """Parallel coordinates of the experiments."""
    _e, run_id, iteration = unpack(context)
    if not run_id:
        return empty_figure("No data", theme, 420)
    df, xs = _frame(run_id, iteration)
    if df is None:
        return empty_figure("No data", theme, 420)
    ys = [c for c in df.columns if c not in xs and c != ORIGIN]
    # Two flat colours: earlier runs vs. this iteration (drawn on top).
    is_new = (df[ORIGIN] == iteration) if iteration else df[ORIGIN] != df[ORIGIN]
    fig = parallel_figure(
        df.reset_index(drop=True),
        xs + ys,
        [
            (~is_new.to_numpy(), COLORS["pareto"], "Earlier iterations"),
            (is_new.to_numpy(), COLORS["new_experiment"], "This iteration"),
        ],
        theme,
        460,
        categories=data.categories(run_id),
    )
    fig.update_layout(margin={"l": 50, "r": 90, "b": 20})
    add_parallel_labels(
        fig,
        xs + ys,
        theme,
        width_px=480,
        tones={**{c: "neutral" for c in xs}, **{c: "primary" for c in ys}},
    )
    return fig


@callback(
    Output("exp-download", "data"),
    Input("exp-export", "n_clicks"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def export(n, context):
    """Download the experiments table (only on an actual click)."""
    # The button is created by ``render``; Dash fires callbacks of freshly
    # inserted components even with prevent_initial_call, so check clicks.
    if not n:
        return no_update
    _e, run_id, iteration = unpack(context)
    df, _ = _frame(run_id, iteration)
    if df is None:
        return no_update
    return dcc.send_data_frame(
        df.to_csv, f"experiments_iteration_{iteration:03d}.csv", index=False
    )
