"""Compare two iterations — above all, how the Pareto front moved."""

from __future__ import annotations

import numpy as np
from plotly.subplots import make_subplots
from dash import Input, Output, State, callback, ctx, dcc, html

from .. import analysis as an
from .. import data
from ..components import (
    card,
    dropdown,
    empty_state,
    field,
    icon,
    kpi,
    page_header,
    segmented,
    plot_export,
    plot_note,
)
from ..theme import COLORS, GRAPH_CONFIG, empty_figure, style
from .common import unpack
from .compare_views import new_experiments, overlay_figure


def layout():
    """Page layout."""
    return html.Div(
        className="page",
        children=[
            page_header(
                "Compare Iterations",
                "Overlay two Pareto fronts to see what the new experiments changed.",
                eyebrow="Decide",
                actions=[
                    html.Button(
                        [icon("compare"), "Swap A ↔ B"], id="cmp-swap", className="btn"
                    )
                ],
            ),
            html.Div(
                className="row",
                style={"alignItems": "stretch", "gap": "12px", "flexWrap": "nowrap"},
                children=[
                    html.Div(
                        className="compare-pick a grow",
                        children=[
                            html.Div("A · baseline", className="pick-tag"),
                            dropdown("cmp-a-run", placeholder="Run"),
                            dropdown("cmp-a-it", placeholder="Iteration"),
                        ],
                    ),
                    html.Div("vs", className="vs"),
                    html.Div(
                        className="compare-pick b grow",
                        children=[
                            html.Div("B · candidate", className="pick-tag"),
                            dropdown("cmp-b-run", placeholder="Run"),
                            dropdown("cmp-b-it", placeholder="Iteration"),
                        ],
                    ),
                ],
            ),
            html.Div(id="cmp-kpis", className="mt"),
            card(
                [
                    html.Div(
                        className="pf-toolbar",
                        children=[
                            html.Div(
                                id="cmp-xy",
                                className="row grow",
                                style={"alignItems": "flex-end"},
                                children=[
                                    field(
                                        "X axis",
                                        dropdown("cmp-x", placeholder="X"),
                                        class_name="grow",
                                    ),
                                    field(
                                        "Y axis",
                                        dropdown("cmp-y", placeholder="Y"),
                                        class_name="grow",
                                    ),
                                ],
                            ),
                            dcc.Checklist(
                                id="cmp-overlays",
                                options=[
                                    {"label": "Front A", "value": "a"},
                                    {"label": "Front B", "value": "b"},
                                    {
                                        "label": "Dominated points (open markers)",
                                        "value": "dominated",
                                    },
                                    {"label": "Attainment lines", "value": "stair"},
                                    {"label": "All experiments", "value": "exp"},
                                    {"label": "New experiments in B", "value": "new"},
                                    {
                                        "label": "Ignore σ axes in hypervolume",
                                        "value": "nosigma",
                                    },
                                ],
                                # Experiments are hidden by default on fronts.
                                value=["a", "b", "dominated", "stair", "nosigma"],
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
                        id="cmp-graph",
                        config=GRAPH_CONFIG,
                        className="graph",
                        style={"height": "540px"},
                    ),
                ],
                title="Pareto fronts overlaid",
                footer=plot_note(
                    "A (blue circles) vs B (orange diamonds), projected onto pairs of"
                    " shared objectives. Filled = non-dominated in that 2-D view;"
                    " lines = each front's 2-D attainment front. Where the orange"
                    " line lies beyond the blue one, B improved that trade-off."
                    " Use the switches above the plot to show or hide each group."
                ),
                subtitle=(
                    "A in blue, B in orange · filled = non-dominated in that 2-D"
                    " view, open = rest of the front · lines = 2-D attainment fronts"
                ),
                tools=[
                    segmented(
                        "cmp-view",
                        [
                            {"label": "Pairs", "value": "pairs"},
                            {"label": "Single 2-D", "value": "2d"},
                        ],
                        "pairs",
                    ),
                    plot_export("cmp-graph", "pareto_fronts_compared"),
                ],
                class_name="mt",
                body_class="tight",
            ),
            card(
                html.Div(id="cmp-ideal"),
                title="Best value per objective",
                subtitle="Extreme point of each front",
                class_name="mt",
            ),
            card(
                [
                    html.Div(
                        className="pf-toolbar",
                        children=[
                            dcc.Checklist(
                                id="cmp-dist-show",
                                options=[
                                    {"label": "Front A", "value": "a"},
                                    {"label": "Front B", "value": "b"},
                                    {"label": "Box & mean", "value": "box"},
                                    {"label": "Points", "value": "points"},
                                ],
                                value=["a", "b", "box"],
                                className="switch-list",
                                inline=True,
                                labelStyle={
                                    "display": "inline-flex",
                                    "marginRight": "14px",
                                },
                            ),
                        ],
                    ),
                    dcc.Graph(id="cmp-dist", config=GRAPH_CONFIG, className="graph"),
                ],
                title="Objective distributions",
                footer=plot_note(
                    "Spread of every objective over the candidates of A and B. A"
                    " shift shows where the front moved between the iterations."
                ),
                tools=[plot_export("cmp-dist", "objective_distributions")],
                subtitle="How the spread of each objective on the front shifted",
                class_name="mt",
                body_class="tight",
            ),
        ],
    )


def _it_options(run_id):
    its = data.list_iterations(run_id) if run_id else []
    return [
        {
            "label": f"Iteration {i}",
            "value": i,
            "disabled": data.artifact_path(run_id, i, "pareto") is None,
        }
        for i in its
    ]


def _run_options(experiment_id):
    return [{"label": r.name, "value": r.run_id} for r in data.list_runs(experiment_id)]


@callback(
    Output("cmp-a-run", "options"),
    Output("cmp-b-run", "options"),
    Output("cmp-a-run", "value"),
    Output("cmp-b-run", "value"),
    Output("cmp-a-it", "options", allow_duplicate=True),
    Output("cmp-b-it", "options", allow_duplicate=True),
    Output("cmp-a-it", "value", allow_duplicate=True),
    Output("cmp-b-it", "value", allow_duplicate=True),
    Input("ctx", "data"),
    Input("cmp-swap", "n_clicks"),
    State("cmp-a-run", "value"),
    State("cmp-b-run", "value"),
    State("cmp-a-it", "value"),
    State("cmp-b-it", "value"),
    prevent_initial_call="initial_duplicate",
)
def defaults(
    context, _swap, a_run, b_run, a_it, b_it
):  # pylint: disable=too-many-arguments
    """Default to (previous, current) iteration of the active run."""
    exp_id, run_id, iteration = unpack(context)
    opts = _run_options(exp_id)
    if ctx.triggered_id == "cmp-swap":
        return (
            opts,
            opts,
            b_run,
            a_run,
            _it_options(b_run),
            _it_options(a_run),
            b_it,
            a_it,
        )
    if not run_id:
        return opts, opts, None, None, [], [], None, None
    its = _it_options(run_id)
    with_front = [o["value"] for o in its if not o.get("disabled")]
    if not with_front:
        return opts, opts, run_id, run_id, its, its, None, None
    b = iteration if iteration in with_front else with_front[-1]
    earlier = [i for i in with_front if i < b]
    a = earlier[-1] if earlier else b
    return opts, opts, run_id, run_id, its, its, a, b


def _on_run_change(run_id, current):
    opts = _it_options(run_id)
    valid = [o["value"] for o in opts if not o.get("disabled")]
    value = current if current in valid else (valid[-1] if valid else None)
    return opts, value


@callback(
    Output("cmp-a-it", "options"),
    Output("cmp-a-it", "value"),
    Input("cmp-a-run", "value"),
    State("cmp-a-it", "value"),
    prevent_initial_call=True,
)
def a_its(run_id, current):
    """Iterations for A when its run changes."""
    return _on_run_change(run_id, current)


@callback(
    Output("cmp-b-it", "options"),
    Output("cmp-b-it", "value"),
    Input("cmp-b-run", "value"),
    State("cmp-b-it", "value"),
    prevent_initial_call=True,
)
def b_its(run_id, current):
    """Iterations for B when its run changes."""
    return _on_run_change(run_id, current)


def _load(run_id, it):
    if not run_id or it is None:
        return None
    return data.load_csv(run_id, it, "pareto")


def _shared_objectives(fa, fb):
    oa = an.objective_lookup(fa)
    ob = an.objective_lookup(fb)
    return [oa[c] for c in oa if c in ob]


@callback(
    Output("cmp-x", "options"),
    Output("cmp-x", "value"),
    Output("cmp-y", "options"),
    Output("cmp-y", "value"),
    Input("cmp-a-run", "value"),
    Input("cmp-a-it", "value"),
    Input("cmp-b-run", "value"),
    Input("cmp-b-it", "value"),
    State("cmp-x", "value"),
    State("cmp-y", "value"),
)
def axes(a_run, a_it, b_run, b_it, cur_x, cur_y):
    """Objective options shared by both fronts."""
    fa, fb = _load(a_run, a_it), _load(b_run, b_it)
    if fa is None or fb is None:
        return [], None, [], None
    objs = _shared_objectives(fa, fb)
    opts = [{"label": o.label, "value": o.column} for o in objs]
    cols = [o.column for o in objs]
    x = cur_x if cur_x in cols else (cols[0] if cols else None)
    y = cur_y if cur_y in cols else (cols[1] if len(cols) > 1 else x)
    return opts, x, opts, y


def _coverage(front_a: np.ndarray, front_b: np.ndarray) -> float:
    """Share of B weakly dominated by some point of A (minimization)."""
    if len(front_b) == 0:
        return float("nan")
    covered = 0
    for p in front_b:
        if np.any(np.all(front_a <= p, axis=1)):
            covered += 1
    return covered / len(front_b)


@callback(
    Output("cmp-kpis", "children"),
    Output("cmp-ideal", "children"),
    Input("cmp-a-run", "value"),
    Input("cmp-a-it", "value"),
    Input("cmp-b-run", "value"),
    Input("cmp-b-it", "value"),
    Input("cmp-x", "value"),
    Input("cmp-y", "value"),
    Input("cmp-overlays", "value"),
)
def metrics(
    a_run, a_it, b_run, b_it, x, y, overlays
):  # pylint: disable=too-many-locals,too-many-arguments
    """Hypervolume, coverage and sizes."""
    fa, fb = _load(a_run, a_it), _load(b_run, b_it)
    if fa is None or fb is None:
        return (
            empty_state(
                "Pick two iterations that both have a Pareto front", icon_name="compare"
            ),
            None,
        )
    objs = _shared_objectives(fa, fb)
    if not objs:
        return (
            empty_state("The two fronts share no objectives", icon_name="compare"),
            None,
        )
    hv_objs = (
        [o for o in objs if o.kind != "σ"] if "nosigma" in (overlays or []) else objs
    )
    hv_objs = hv_objs or objs
    hv_note = f"{len(hv_objs)} axes" + (
        " (σ excluded)" if len(hv_objs) < len(objs) else ""
    )
    bounds = an.common_bounds([fa, fb], hv_objs)
    hv_a, hv_b = an.hypervolume(fa, hv_objs, bounds), an.hypervolume(
        fb, hv_objs, bounds
    )
    pair = [o for o in objs if o.column in (x, y)]
    if len(pair) == 2:
        b2 = an.common_bounds([fa, fb], pair)
        hv2_a, hv2_b = an.hypervolume(fa, pair, b2), an.hypervolume(fb, pair, b2)
    else:
        hv2_a = hv2_b = float("nan")
    ma, mb = an.to_minimization(fa, objs), an.to_minimization(fb, objs)
    cov_ba = _coverage(mb, ma)  # share of A dominated by B
    cov_ab = _coverage(ma, mb)

    def delta(a, b):
        if not np.isfinite(a) or not np.isfinite(b) or a == 0:
            return "—"
        d = (b - a) / abs(a) * 100
        return html.Span(
            f"{'+' if d >= 0 else ''}{d:.1f}% B vs A",
            className="delta-up" if d >= 0 else "delta-down",
        )

    kpis = html.Div(
        className="grid cols-4",
        children=[
            kpi(
                f"Hypervolume · {hv_note}",
                html.Span(
                    [
                        html.Span(an.fmt(hv_a, 3), style={"color": COLORS["a"]}),
                        html.Span(" → ", className="muted"),
                        html.Span(an.fmt(hv_b, 3), style={"color": COLORS["b"]}),
                    ]
                ),
                delta(hv_a, hv_b),
                icon_name="layers",
                tone="accent",
            ),
            kpi(
                "Hypervolume (this 2-D view)",
                html.Span(
                    [
                        html.Span(an.fmt(hv2_a, 3), style={"color": COLORS["a"]}),
                        html.Span(" → ", className="muted"),
                        html.Span(an.fmt(hv2_b, 3), style={"color": COLORS["b"]}),
                    ]
                ),
                delta(hv2_a, hv2_b),
                icon_name="pareto",
            ),
            kpi(
                "Front dominance",
                f"{cov_ba * 100:.0f}% / {cov_ab * 100:.0f}%",
                "of A covered by B / of B covered by A",
                icon_name="target",
            ),
            kpi(
                "Front size",
                html.Span(
                    [
                        html.Span(str(len(fa)), style={"color": COLORS["a"]}),
                        html.Span(" → ", className="muted"),
                        html.Span(str(len(fb)), style={"color": COLORS["b"]}),
                    ]
                ),
                "candidate recipes",
                icon_name="grid",
            ),
        ],
    )
    rows = []
    for o in objs:
        a_best = fa[o.column].min() if o.minimize else fa[o.column].max()
        b_best = fb[o.column].min() if o.minimize else fb[o.column].max()
        better = (b_best < a_best) if o.minimize else (b_best > a_best)
        same = np.isclose(a_best, b_best)
        rows.append(
            html.Tr(
                [
                    html.Td(o.label, style={"fontWeight": 600}),
                    html.Td(
                        an.fmt(a_best), className="mono", style={"color": COLORS["a"]}
                    ),
                    html.Td(
                        an.fmt(b_best), className="mono", style={"color": COLORS["b"]}
                    ),
                    html.Td(
                        "=" if same else ("▲" if better else "▼"),
                        className=(
                            "delta-up"
                            if better and not same
                            else ("muted" if same else "delta-down")
                        ),
                    ),
                ]
            )
        )
    ideal = html.Table(
        [
            html.Thead(
                html.Tr([html.Th("Objective"), html.Th("A"), html.Th("B"), html.Th("")])
            ),
            html.Tbody(rows),
        ],
        className="simple-table",
    )
    return kpis, ideal


@callback(
    Output("cmp-xy", "style"),
    Input("cmp-view", "value"),
)
def toggle_axes(view):
    """X/Y pickers only apply to the single 2-D view."""
    return {"alignItems": "flex-end"} if view == "2d" else {"display": "none"}


@callback(
    Output("cmp-graph", "figure"),
    Output("cmp-graph", "style"),
    Input("cmp-a-run", "value"),
    Input("cmp-a-it", "value"),
    Input("cmp-b-run", "value"),
    Input("cmp-b-it", "value"),
    Input("cmp-x", "value"),
    Input("cmp-y", "value"),
    Input("cmp-view", "value"),
    Input("cmp-overlays", "value"),
    Input("theme", "data"),
)
def overlay(
    a_run, a_it, b_run, b_it, x, y, view, overlays, theme
):  # pylint: disable=too-many-arguments
    """Both fronts, side by side for every objective pair or in one projection."""
    fa, fb = _load(a_run, a_it), _load(b_run, b_it)
    if fa is None or fb is None:
        fig = empty_figure("Pick two iterations with a Pareto front", theme, 540)
        return fig, {"height": "540px"}

    def label(tag, run, it):
        if run == a_run:
            return f"{tag} · it. {it}"
        info = data.get_run(run)
        return f"{tag} · it. {it}" + (f" ({info.info.run_name})" if info else "")

    names = {"A": label("A", a_run, a_it), "B": label("B", b_run, b_it)}
    eb = data.load_csv(b_run, b_it, "experiments")
    ea = data.load_csv(a_run, a_it, "experiments")
    new = new_experiments(ea, eb, data.x_labels(b_run))
    fig, height = overlay_figure(
        view or "pairs",
        fa,
        fb,
        names,
        _shared_objectives(fa, fb),
        x,
        y,
        overlays,
        eb,
        new,
        theme,
    )
    return fig, {"height": f"{height}px"}


@callback(
    Output("cmp-dist", "figure"),
    Input("cmp-a-run", "value"),
    Input("cmp-a-it", "value"),
    Input("cmp-b-run", "value"),
    Input("cmp-b-it", "value"),
    Input("cmp-dist-show", "value"),
    Input("theme", "data"),
)
def distributions(
    a_run, a_it, b_run, b_it, show, theme
):  # pylint: disable=too-many-arguments,too-many-locals
    """Violin per objective; ``show`` switches fronts, box and points."""
    show = ["a", "b", "box"] if show is None else show
    fa, fb = _load(a_run, a_it), _load(b_run, b_it)
    if fa is None or fb is None:
        return empty_figure("Pick two iterations", theme, 280)
    objs = _shared_objectives(fa, fb)
    if not objs:
        return empty_figure("No shared objectives", theme, 280)
    fig = make_subplots(
        rows=1,
        cols=len(objs),
        subplot_titles=[o.label for o in objs],
        horizontal_spacing=0.05,
    )
    groups = [
        (tag, df, col)
        for tag, df, col in (("A", fa, COLORS["a"]), ("B", fb, COLORS["b"]))
        if tag.lower() in show
    ]
    if not groups:
        return empty_figure("All fronts are switched off", theme, 280)
    for i, o in enumerate(objs, start=1):
        for tag, df, col in groups:
            fig.add_violin(
                y=df[o.column],
                name=tag,
                line={"color": col},
                fillcolor=col,
                opacity=0.55,
                box={"visible": "box" in show},
                meanline={"visible": "box" in show},
                points="all" if "points" in show else False,
                marker={"size": 3, "color": col},
                showlegend=False,
                row=1,
                col=i,
                spanmode="hard",
            )
    style(fig, theme, 300)
    fig.update_layout(
        dragmode="zoom", margin={"l": 8, "r": 8, "t": 36, "b": 8}, violingap=0.25
    )
    fig.update_annotations(font={"size": 11})
    return fig
