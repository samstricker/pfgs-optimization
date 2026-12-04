"""Overview: campaign health at a glance."""

from __future__ import annotations

import datetime as dt

from plotly.subplots import make_subplots
from dash import Input, Output, callback, dcc, html

from .. import analysis as an
from .. import definitions as defs
from .. import data
from ..components import (
    badge,
    card,
    empty_state,
    icon,
    kpi,
    page_header,
    plot_export,
    plot_note,
)
from ..theme import COLORS, GRAPH_CONFIG, style
from .common import experiments_by_iteration, no_context, problem_axes, sel_key, unpack

TYPE_TONES = {
    "objective": "primary",
    "standard_deviation": "warning",
    "constraint": "danger",
    "robustness": "success",
}
TYPE_NAMES = {
    "objective": "Objective (μ)",
    "standard_deviation": "Uncertainty (σ)",
    "constraint": "Constraint P(·)",
    "robustness": "Robustness",
    "expected_improvement": "Exp. improvement",
}


def layout():
    """Page layout."""
    return html.Div(className="page", children=html.Div(id="overview-body"))


def _problem_card(run_id: str):
    axes = problem_axes(run_id)
    if not axes:
        return card(
            empty_state("No optimization problem logged"), title="Optimization problem"
        )
    rows = []
    for ax in axes:
        bounds = []
        if ax.get("lower_bound") is not None:
            bounds.append(f"≥ {an.fmt(ax['lower_bound'])}")
        if ax.get("upper_bound") is not None:
            bounds.append(f"≤ {an.fmt(ax['upper_bound'])}")
        rows.append(
            html.Tr(
                [
                    html.Td(html.Span(ax["var_name"], style={"fontWeight": 600})),
                    html.Td(
                        badge(
                            TYPE_NAMES.get(
                                ax["optimization_type"], ax["optimization_type"]
                            ),
                            TYPE_TONES.get(ax["optimization_type"], "neutral"),
                        )
                    ),
                    html.Td(
                        "minimize ↓" if ax.get("minimize") else "maximize ↑",
                        className="muted",
                    ),
                    html.Td(" · ".join(bounds) or "—", className="mono"),
                ]
            )
        )
    table = html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("Output"),
                        html.Th("Axis"),
                        html.Th("Direction"),
                        html.Th("Bounds"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        className="simple-table",
    )
    return card(
        table, title="Optimization problem", subtitle=f"{len(axes)} Pareto axes"
    )


def _space_cells(v: dict) -> list:
    """Table cells of one investigation-space variable."""
    var_type = defs.space_rows({"variables": [v]})[0]["type"]
    cells = [
        html.Td(v["name"], style={"fontWeight": 600}),
        html.Td(var_type.capitalize()),
    ]
    if var_type == "categorical":
        return cells + [
            html.Td(", ".join(str(c) for c in v.get("categories") or []), colSpan=4)
        ]
    if var_type == "discrete":
        return cells + [
            html.Td(
                ", ".join(an.fmt(x) for x in v.get("values") or []),
                colSpan=3,
                className="mono",
            ),
            html.Td(an.fmt(v.get("expected_error")), className="mono"),
        ]
    return cells + [
        html.Td(an.fmt(v["min"]), className="mono"),
        html.Td(an.fmt(v["max"]), className="mono"),
        html.Td(an.fmt(v.get("discretization")), className="mono"),
        html.Td(an.fmt(v.get("expected_error")), className="mono"),
    ]


def _space_card(run_id: str):
    space = data.investigation_space(run_id) or {}
    variables = space.get("variables", [])
    if not variables:
        return card(
            empty_state("No investigation space logged"), title="Investigation space"
        )
    rows = [html.Tr(_space_cells(v)) for v in variables]
    table = html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th("Variable"),
                        html.Th("Type"),
                        html.Th("Min"),
                        html.Th("Max"),
                        html.Th("Step"),
                        html.Th("Exp. error"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
        className="simple-table",
    )
    return card(
        table,
        title="Investigation space",
        subtitle=f"{len(variables)} process parameters",
    )


def _progress_figure(run_id: str, frames: dict, theme: str):
    axes = [
        a
        for a in problem_axes(run_id)
        if a["optimization_type"] in ("objective", "constraint")
    ]
    its = sorted(frames)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(
        x=its,
        y=[len(frames[i]) for i in its],
        name="Experiments",
        marker={"color": "rgba(148,163,184,.35)", "line": {"width": 0}},
        hovertemplate="Iteration %{x}<br>%{y} experiments<extra></extra>",
        secondary_y=True,
    )
    palette = [
        COLORS["pareto"],
        COLORS["b"],
        COLORS["new_experiment"],
        COLORS["experiment"],
    ]
    seen = set()
    for k, ax in enumerate(a for a in axes if a["optimization_type"] == "objective"):
        var = ax["var_name"]
        if var in seen:
            continue
        seen.add(var)
        ys: list = []
        for i in its:
            col = frames[i].get(var)
            if col is None or col.dropna().empty:
                ys.append(None)
            else:
                ys.append(col.min() if ax.get("minimize") else col.max())
        fig.add_scatter(
            x=its,
            y=ys,
            mode="lines+markers",
            name=f"best {var}",
            line={"width": 2.5, "shape": "hv", "color": palette[k % len(palette)]},
            marker={"size": 7},
            hovertemplate=f"Iteration %{{x}}<br>best {var}: %{{y:.4g}}<extra></extra>",
            secondary_y=False,
        )
    style(fig, theme, 300)
    fig.update_layout(dragmode="zoom", bargap=0.35)
    fig.update_xaxes(title_text="Iteration", dtick=1 if len(its) < 25 else None)
    fig.update_yaxes(title_text="Best observed", secondary_y=False)
    fig.update_yaxes(title_text="# experiments", secondary_y=True, showgrid=False)
    return fig


@callback(
    Output("overview-body", "children"),
    Input("ctx", "data"),
    Input("theme", "data"),
    Input("selection", "data"),
)
def render(context, theme, selection):  # pylint: disable=too-many-locals
    """Render overview for the current context."""
    _exp, run_id, iteration = unpack(context)
    if not run_id:
        return [page_header("Overview"), no_context()]
    run = data.get_run(run_id)
    if run is None:
        return [page_header("Overview"), no_context()]

    its = data.list_iterations(run_id)
    frames = experiments_by_iteration(run_id)
    current = iteration if iteration is not None else (its[-1] if its else None)
    exp_now = frames.get(current)
    pareto = data.load_csv(run_id, current, "pareto")
    problem = data.optimization_problem(run_id)

    started = dt.datetime.fromtimestamp((run.info.start_time or 0) / 1000).strftime(
        "%d %b %Y, %H:%M"
    )
    status_tone = {"FINISHED": "success", "RUNNING": "warning", "FAILED": "danger"}.get(
        run.info.status, "neutral"
    )
    header = page_header(
        run.info.run_name,
        html.Span(
            [
                badge(run.info.status.title(), status_tone),
                html.Span(f"  Started {started}", className="muted"),
                html.Span(f" · {run.info.run_id[:8]}", className="mono muted"),
            ]
        ),
        eyebrow="Campaign overview",
        actions=[
            dcc.Link(
                [icon("pareto"), "Explore Pareto front"],
                href="/pareto",
                className="btn",
            ),
            dcc.Link(
                [icon("rocket"), "Run next iteration"],
                href="/run",
                className="btn btn-primary",
            ),
        ],
    )

    # KPIs ---------------------------------------------------------------
    n_exp = len(exp_now) if exp_now is not None else 0
    prev = frames.get(current - 1) if current is not None else None
    new_exp = n_exp - len(prev) if prev is not None else None
    best = an.best_observed(exp_now, problem)
    best_prev = an.best_observed(prev, problem) if prev is not None else []
    best_tile = kpi("Best observed", "—", "no objective axis", icon_name="target")
    if best:
        b = best[0]
        hint = f"{b['var']} ({'min' if b['minimize'] else 'max'})"
        if best_prev:
            delta = b["best"] - best_prev[0]["best"]
            good = (delta < 0) if b["minimize"] else (delta > 0)
            if abs(delta) > 0:
                hint = html.Span(
                    [
                        html.Span(
                            f"{'+' if delta > 0 else ''}{an.fmt(delta, 3)} ",
                            className="delta-up" if good else "delta-down",
                        ),
                        f"vs it. {current - 1}",
                    ]
                )
        best_tile = kpi(
            "Best " + b["var"],
            an.fmt(b["best"], 5),
            hint,
            tone="accent",
            icon_name="target",
        )
    cons = an.constraint_satisfaction(exp_now, problem)
    if cons:
        c = cons[0]
        cons_tile = kpi(
            "Feasible experiments",
            f"{c['n_ok']}/{c['n']}",
            f"{c['var']} within bounds",
            icon_name="check",
        )
    else:
        cons_tile = kpi("Constraints", "—", "none defined", icon_name="check")
    n_sel = len((selection or {}).get(sel_key(run_id, current), []))
    saved = data.load_csv(run_id, current, "selected")
    kpis = html.Div(
        className="grid cols-5",
        children=[
            kpi(
                "Iterations",
                str(len(its)),
                f"viewing iteration {current}" if current is not None else "none yet",
                icon_name="layers",
            ),
            kpi(
                "Experiments",
                str(n_exp),
                (f"+{new_exp} new this iteration" if new_exp else "in training set"),
                icon_name="flask",
            ),
            kpi(
                "Pareto candidates",
                str(len(pareto)) if pareto is not None else "—",
                (
                    f"{len(an.objectives(pareto))} objectives"
                    if pareto is not None
                    else "not computed"
                ),
                icon_name="pareto",
            ),
            best_tile,
            cons_tile,
        ],
    )

    # Progress -------------------------------------------------------------
    if frames:
        progress = dcc.Graph(
            id="ov-progress",
            figure=_progress_figure(run_id, frames, theme),
            config=GRAPH_CONFIG,
            className="graph",
        )
    else:
        progress = empty_state("No experiments logged yet", icon_name="trend")

    # Next steps -----------------------------------------------------------
    steps = []
    if pareto is None:
        steps.append(
            (
                "Compute a Pareto front",
                (
                    "This iteration has no Pareto front yet. Run"
                    " the iteration from the Next Iteration page."
                ),
                "/run",
            )
        )
    elif n_sel == 0 and saved is None:
        steps.append(
            (
                "Choose the next batch",
                "Select candidate recipes on the Pareto front (click, lasso, or auto-select).",
                "/pareto",
            )
        )
    elif saved is None:
        steps.append(
            (
                "Save your selection",
                f"{n_sel} recipes are selected but not yet saved to MLflow.",
                "/pareto",
            )
        )
    else:
        steps.append(
            (
                "Enter lab results",
                (
                    f"{len(saved)} recipes were selected. Enter their"
                    f" measured outputs and run iteration {current + 1}."
                ),
                "/run",
            )
        )
    if len(its) >= 2:
        steps.append(
            (
                "Compare iterations",
                f"See how the Pareto front moved between iteration {its[-2]} and {its[-1]}.",
                "/compare",
            )
        )
    next_card = card(
        html.Div(
            [
                dcc.Link(
                    html.Div(
                        [
                            html.Div(icon("arrow-right"), className="next-icon"),
                            html.Div(
                                [
                                    html.Div(t, className="next-title"),
                                    html.Div(b, className="next-body"),
                                ]
                            ),
                        ],
                        className="next-step",
                    ),
                    href=h,
                    style={"textDecoration": "none"},
                )
                for t, b, h in steps
            ],
            className="stack",
            style={"gap": "8px"},
        ),
        title="Next steps",
        subtitle="Human-in-the-loop workflow",
    )

    return [
        header,
        kpis,
        html.Div(
            className="grid split-wide mt",
            children=[
                card(
                    progress,
                    title="Campaign progress",
                    footer=plot_note(
                        "Bars: experiments in the training set per iteration. Line:"
                        " best measured value of the main objective so far."
                    ),
                    tools=[plot_export("ov-progress", "campaign_progress")],
                    subtitle="Best measured objective and dataset size per iteration",
                    body_class="tight",
                ),
                next_card,
            ],
        ),
        html.Div(
            className="grid cols-2 mt",
            children=[_problem_card(run_id), _space_card(run_id)],
        ),
    ]
