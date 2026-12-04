"""Design space: where experiments were run and where the Pareto candidates sit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, dcc, html, no_update

from .. import analysis as an
from .. import data
from ..components import (
    card,
    dropdown,
    empty_state,
    icon,
    kpi,
    page_header,
    plot_export,
    segmented,
    plot_note,
)
from ..embedding import embed, explained_variance, nearest_distance, normalise
from ..theme import COLORS, GRAPH_CONFIG, empty_figure, label_box, style
from .common import experiments_by_iteration, no_context, sel_key, toast, unpack

MFG = "#7aa3cc"
TYPE = "__type__"
# Continuous scale without a near-white end, so open markers stay visible.
DESIGN_SCALE = [
    [0.0, "#16304f"],
    [0.35, "#3f6e9a"],
    [0.65, "#c7a36a"],
    [1.0, "#d9731f"],
]


def layout():
    """Page layout."""
    return html.Div(
        className="page",
        children=[
            html.Div(id="ds-header"),
            html.Div(id="ds-kpis"),
            card(
                [
                    html.Div(
                        className="pf-toolbar",
                        children=[
                            html.Div(
                                className="row",
                                style={"alignItems": "center", "gap": "14px"},
                                children=[
                                    html.Span("Perplexity", className="field-label"),
                                    html.Div(
                                        dcc.Slider(
                                            id="ds-perplexity",
                                            min=5,
                                            max=50,
                                            step=5,
                                            value=30,
                                            marks=None,
                                            tooltip={"placement": "bottom"},
                                            updatemode="mouseup",
                                        ),
                                        style={"width": "220px"},
                                    ),
                                ],
                                id="ds-perp-row",
                            ),
                            html.Div(
                                [
                                    html.Span("Colour by", className="field-label"),
                                    dropdown("ds-color", style={"width": "230px"}),
                                ],
                                className="row",
                                style={"alignItems": "center", "gap": "10px"},
                            ),
                            dcc.Checklist(
                                id="ds-layers",
                                options=[
                                    {"label": "Experiments", "value": "exp"},
                                    {"label": "Pareto front", "value": "pf"},
                                    {"label": "Manufacturing front", "value": "mfg"},
                                    {"label": "Selected batch", "value": "sel"},
                                ],
                                value=["exp", "pf", "mfg", "sel"],
                                className="switch-list",
                                inline=True,
                            ),
                        ],
                    ),
                    dcc.Loading(
                        dcc.Graph(
                            id="ds-graph",
                            config=GRAPH_CONFIG,
                            className="graph",
                            style={"height": "620px"},
                        ),
                        type="dot",
                        delay_show=300,
                    ),
                    plot_note("", id_="ds-note"),
                ],
                title="Design space map",
                subtitle="Experiments performed vs. where the Pareto candidates are now",
                tools=[
                    segmented(
                        "ds-method",
                        [
                            {"label": "t-SNE", "value": "tsne"},
                            {"label": "PCA", "value": "pca"},
                        ],
                        "tsne",
                    ),
                    plot_export("ds-graph", "design_space"),
                ],
                body_class="tight",
            ),
            card(
                [
                    html.Div(
                        className="pf-toolbar",
                        children=[
                            html.Div(
                                [
                                    html.Span(
                                        "Colour points by", className="field-label"
                                    ),
                                    dropdown("ds-cov-color", style={"width": "260px"}),
                                ],
                                className="row",
                                style={"alignItems": "center", "gap": "10px"},
                            ),
                            dcc.Checklist(
                                id="ds-cov-layers",
                                options=[
                                    {"label": "Experiments", "value": "exp"},
                                    {"label": "Pareto front", "value": "pf"},
                                    {"label": "Manufacturing front", "value": "mfg"},
                                ],
                                value=["exp", "pf", "mfg"],
                                className="switch-list",
                                inline=True,
                            ),
                        ],
                    ),
                    dcc.Graph(id="ds-coverage", config=GRAPH_CONFIG, className="graph"),
                ],
                title="Coverage per input",
                footer=plot_note(
                    "Every input scaled to its range (0 = min, 1 = max). Where"
                    " candidates sit but no experiment has been run, the model is"
                    " extrapolating — those are unexplored regions."
                ),
                subtitle=(
                    "Each input scaled to its range: where experiments were run"
                    " vs. where the Pareto candidates sit"
                ),
                tools=[plot_export("ds-coverage", "input_coverage")],
                class_name="mt",
                body_class="tight",
            ),
        ],
    )


# --- data ------------------------------------------------------------------
def _bounds(run_id, xs):
    space = data.investigation_space(run_id) or {}
    by_name = {v["name"]: (v["min"], v["max"]) for v in space.get("variables", [])}
    return [by_name[x] for x in xs] if all(x in by_name for x in xs) else None


def _points(run_id, iteration):  # pylint: disable=too-many-locals
    """All recipes to embed, tagged by kind, with normalised inputs.

    Objective values are stored as ``_o_<kind>|<var>`` so the PFGS front
    (σ maximised) and the manufacturing front (σ minimised) share a column;
    experiments get the measured value for μ / R / plain objectives.
    """
    xs = data.x_labels(run_id)
    frames = experiments_by_iteration(run_id)
    exp = frames.get(iteration)
    fronts = {
        kind: data.load_csv(run_id, iteration, name)
        for kind, name in (("pf", "pareto"), ("mfg", "manufacturing"))
    }
    okeys: dict[str, str] = {}
    for df in fronts.values():
        for o in an.objectives(df):
            okeys.setdefault(f"{o.kind or ''}|{o.var}", o.label)
    parts = []
    if exp is not None and set(xs) <= set(exp.columns):
        sub = {k: v for k, v in frames.items() if k <= iteration}
        e = exp[xs].copy()
        e["kind"] = "exp"
        e["origin"] = an.experiment_provenance(sub, xs).to_numpy()
        e["rid"] = -1
        for key in okeys:
            kind, var = key.split("|", 1)
            if kind in ("", "μ", "R") and var in exp.columns:
                e[f"_o_{key}"] = exp[var].astype(float).to_numpy()
        for y in _outputs(exp, xs):
            e[f"_m_{y}"] = pd.to_numeric(exp[y], errors="coerce").to_numpy()
        parts.append(e)
    for kind, df in fronts.items():
        if df is not None and set(xs) <= set(df.columns):
            p = df[xs].copy()
            p["kind"] = kind
            p["origin"] = iteration
            p["rid"] = (
                df["RecipeID"].astype(int).to_numpy()
                if "RecipeID" in df
                else np.arange(len(df))
            )
            for o in an.objectives(df):
                p[f"_o_{o.kind or ''}|{o.var}"] = df[o.column].astype(float).to_numpy()
            parts.append(p)
    if not parts:
        return None, xs, okeys
    pts = pd.concat(parts, ignore_index=True)
    norm = normalise(pts[xs].to_numpy(dtype=float), _bounds(run_id, xs))
    for i, x in enumerate(xs):
        pts[f"_n_{x}"] = norm[:, i]
    return pts, xs, okeys


def _outputs(exp, xs):
    """Measured output columns of the experiments."""
    if exp is None:
        return []
    return [
        c
        for c in exp.columns
        if c not in xs and c not in ("RecipeID", "added_in_iteration")
    ]


def _colour_options(pts, xs, okeys):
    """Objectives first, then other measured outputs, then inputs."""
    objectives = [
        {"label": f"Objective · {lbl}", "value": f"_o_{k}"}
        for k, lbl in okeys.items()
        if f"_o_{k}" in pts
    ]
    covered = {
        k.split("|", 1)[1] for k in okeys if k.split("|", 1)[0] in ("", "μ", "R")
    }
    measured = [
        {"label": f"Measured · {c[3:]}", "value": c}
        for c in pts.columns
        if c.startswith("_m_") and c[3:] not in covered
    ]
    inputs = [{"label": f"Input · {x}", "value": x} for x in xs]
    return objectives, measured, inputs


def _colour_title(color, okeys):
    if color.startswith("_o_"):
        return okeys.get(color[3:], color)
    if color.startswith("_m_"):
        return color[3:]
    return color


# --- header / KPIs -----------------------------------------------------------
@callback(
    Output("ds-header", "children"),
    Output("ds-kpis", "children"),
    Output("ds-color", "options"),
    Output("ds-color", "value"),
    Output("ds-cov-color", "options"),
    Output("ds-cov-color", "value"),
    Input("ctx", "data"),
    Input("refresh-signal", "data"),
    State("ds-color", "value"),
    State("ds-cov-color", "value"),
)
def header(
    context, _signal, current_color, current_cov
):  # pylint: disable=too-many-locals
    """Title and coverage indicators."""
    _e, run_id, iteration = unpack(context)
    head = page_header(
        "Design Space",
        "Where experiments have been run and where the current Pareto"
        " candidates sit in the space of process inputs.",
        eyebrow="Decide",
    )
    type_opt = [{"label": "Point type (no colour scale)", "value": TYPE}]
    cov_none = [{"label": "None (single colour)", "value": TYPE}]
    if not run_id or iteration is None:
        return head, no_context(), type_opt, TYPE, cov_none, TYPE
    pts, xs, okeys = _points(run_id, iteration)
    if pts is None:
        empty = card(empty_state("No experiments or fronts in this iteration"))
        return head, empty, type_opt, TYPE, cov_none, TYPE
    objectives, measured, inputs = _colour_options(pts, xs, okeys)
    options = objectives + measured + inputs + type_opt
    # Experiments are coloured by the first objective unless chosen otherwise.
    first = (objectives + measured or [{"value": TYPE}])[0]["value"]
    color = current_color if current_color in {o["value"] for o in options} else first
    # Every objective (also σ, known for the candidates only) or measured output.
    cov_options = [
        o for o in objectives + measured if pts[o["value"]].notna().any()
    ] + cov_none
    cov_values = [o["value"] for o in cov_options]
    cov_color = current_cov if current_cov in cov_values else cov_values[0]
    ncols = [f"_n_{x}" for x in xs]
    exp = pts[pts["kind"] == "exp"]
    pf = pts[pts["kind"] == "pf"]
    mfg = pts[pts["kind"] == "mfg"]
    dist = nearest_distance(pf[ncols].to_numpy(), exp[ncols].to_numpy())
    diag = np.sqrt(len(xs)) or 1.0
    n_new = int((exp["origin"] == iteration).sum()) if len(exp) else 0
    far = float(np.mean(dist > 0.1 * diag)) if len(dist) else float("nan")
    kpis = html.Div(
        className="grid cols-4",
        children=[
            kpi(
                "Experiments",
                str(len(exp)),
                f"{n_new} new this iteration",
                icon_name="flask",
            ),
            kpi(
                "Pareto candidates",
                str(len(pf)),
                f"{len(mfg)} on the manufacturing front" if len(mfg) else "",
                icon_name="pareto",
            ),
            kpi(
                "Distance to nearest experiment",
                an.fmt(float(np.nanmedian(dist)), 3) if len(dist) else "—",
                f"median over the front · max possible {diag:.2g}",
                icon_name="target",
            ),
            kpi(
                "Candidates in unexplored regions",
                f"{far:.0%}" if far == far else "—",
                "farther than 10 % of the space diagonal from any experiment",
                icon_name="sparkles",
            ),
        ],
    )
    return head, kpis, options, color, cov_options, cov_color


@callback(Output("ds-perp-row", "style"), Input("ds-method", "value"))
def perplexity_visible(method):
    """Perplexity only applies to t-SNE."""
    return (
        {"alignItems": "center", "gap": "14px"}
        if method == "tsne"
        else {"display": "none"}
    )


# --- map -------------------------------------------------------------------
def _map_note(method, ratios):
    if method == "pca":
        if len(ratios) >= 2:
            share = (
                f"PC1 explains {ratios[0]:.0%} and PC2 {ratios[1]:.0%} of the variance"
                f" of the scaled inputs ({ratios[0] + ratios[1]:.0%} together)"
            )
        else:
            share = "PCA of the scaled inputs"
        return (
            f"PCA: a linear projection of all process inputs. {share}; the rest is"
            " hidden, so points that overlap here can still differ in other"
            " directions. Click a Pareto candidate to add it to the batch."
        )
    return (
        "t-SNE: every recipe (all process inputs, scaled to the investigation"
        " space) is placed so that similar recipes end up close together. It keeps"
        " neighbourhoods, not distances — gaps between clusters and the axes have no"
        " units. Click a Pareto candidate to add it to the batch."
    )


@callback(
    Output("ds-graph", "figure"),
    Output("ds-note", "children"),
    Input("ctx", "data"),
    Input("ds-method", "value"),
    Input("ds-perplexity", "value"),
    Input("ds-layers", "value"),
    Input("ds-color", "value"),
    Input("selection", "data"),
    Input("theme", "data"),
    Input("refresh-signal", "data"),
)
def design_map(
    context, method, perplexity, layers, color, selection, theme, _signal
):  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
    """t-SNE / PCA map of experiments and fronts."""
    _e, run_id, iteration = unpack(context)
    method = method or "tsne"
    if not run_id or iteration is None:
        return empty_figure("No run selected", theme, 620), None
    pts, xs, okeys = _points(run_id, iteration)
    if pts is None or len(pts) < 3:
        return empty_figure("Not enough recipes to map", theme, 620), None
    ncols = [f"_n_{x}" for x in xs]
    xy = embed(pts[ncols].to_numpy(), method, perplexity or 30)
    pts["_e1"], pts["_e2"] = xy[:, 0], xy[:, 1]
    ratios = explained_variance(pts[ncols].to_numpy()) if method == "pca" else []
    layers = layers or []
    selected = set((selection or {}).get(sel_key(run_id, iteration), []))
    saved = data.load_csv(run_id, iteration, "selected")
    saved_ids = (
        set(saved["RecipeID"].dropna().astype(int))
        if saved is not None and "RecipeID" in saved
        else set()
    )
    hover_inputs = "<br>".join(
        f"{x}: %{{customdata[{i + 2}]:.4g}}" for i, x in enumerate(xs)
    )
    coloured = bool(color) and color != TYPE and color in pts.columns
    cmin, cmax, ctitle = 0.0, 1.0, ""
    if coloured:
        vals = pts[color].astype(float)
        cmin, cmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        ctitle = _colour_title(color, okeys)
    scale_shown = [False]

    def cdata(df, kind):
        first = df["rid"] if kind != "exp" else df["origin"]
        return [
            [kind, int(r), *map(float, v)]
            for r, v in zip(first, df[xs].to_numpy(dtype=float))
        ]

    def add(sub, name, marker, kind, title):
        """Add a layer; with a colour column, fill by value (grey where missing)."""
        hover = f"<b>{title}</b><br>" + hover_inputs
        if not coloured:
            fig.add_scatter(
                x=sub["_e1"],
                y=sub["_e2"],
                mode="markers",
                name=name,
                marker=marker,
                customdata=cdata(sub, kind),
                hovertemplate=hover + "<extra></extra>",
            )
            return
        has = sub[color].notna() if color in sub else pd.Series(False, index=sub.index)
        for part, with_value in ((sub[~has], False), (sub[has], True)):
            if part.empty:
                continue
            mk = dict(marker)
            if with_value:
                mk.update(
                    color=part[color].astype(float).tolist(),
                    colorscale=DESIGN_SCALE,
                    cmin=cmin,
                    cmax=cmax,
                    showscale=not scale_shown[0],
                    colorbar={"title": {"text": ctitle}, "thickness": 12, "len": 0.8},
                )
                scale_shown[0] = True
                extra = f"<br><b>{ctitle}: %{{marker.color:.4g}}</b>"
            else:
                mk.update(color=COLORS["excluded"])
                extra = f"<br>{ctitle}: not measured"
            fig.add_scatter(
                x=part["_e1"],
                y=part["_e2"],
                mode="markers",
                name=name,
                marker=mk,
                customdata=cdata(part, kind),
                hovertemplate=hover + extra + "<extra></extra>",
            )

    fig = go.Figure()
    surface = "#ffffff" if theme != "dark" else "#161d27"
    pf = pts[pts["kind"] == "pf"]
    if "pf" in layers and len(pf):
        add(
            pf,
            "Pareto candidates",
            {
                "size": 8 if not coloured else 9,
                "color": surface,
                "line": {
                    "width": 1.4 if not coloured else 0.6,
                    "color": COLORS["pareto"],
                },
            },
            "pf",
            "Pareto recipe %{customdata[1]}",
        )
    mfg = pts[pts["kind"] == "mfg"]
    if "mfg" in layers and len(mfg):
        add(
            mfg,
            "Manufacturing candidates",
            {"size": 9, "symbol": "triangle-up", "color": MFG, "opacity": 0.9},
            "mfg",
            "Manufacturing recipe %{customdata[1]}",
        )
    exp = pts[pts["kind"] == "exp"]
    if "exp" in layers and len(exp):
        for label, mask, base, size in (
            (
                "Earlier experiments",
                exp["origin"] < iteration,
                COLORS["experiment"],
                10,
            ),
            (
                "New experiments",
                exp["origin"] == iteration,
                COLORS["new_experiment"],
                13,
            ),
        ):
            sub = exp[mask]
            if sub.empty:
                continue
            new_ring = label.startswith("New") and coloured
            add(
                sub,
                f"{label} ({len(sub)})",
                {
                    "size": size,
                    "symbol": "square",
                    "color": base,
                    "line": {
                        "width": 2.5 if new_ring else 1,
                        "color": COLORS["new_experiment"] if new_ring else "white",
                    },
                },
                "exp",
                "Experiment (added in iteration %{customdata[1]})",
            )
    if "sel" in layers and len(pf):
        for name, ids, marker in (
            (
                "Saved batch",
                saved_ids,
                {
                    "size": 17,
                    "symbol": "circle-open",
                    "color": COLORS["selected"],
                    "line": {"width": 1.6},
                },
            ),
            (
                "Selected",
                selected,
                {
                    "size": 12,
                    "symbol": "diamond",
                    "color": COLORS["selected"],
                    "line": {"width": 1, "color": COLORS["selected_line"]},
                },
            ),
        ):
            sub = pf[pf["rid"].isin(ids)]
            if len(sub):
                fig.add_scatter(
                    x=sub["_e1"],
                    y=sub["_e2"],
                    mode="markers",
                    name=f"{name} ({len(sub)})",
                    marker=marker,
                    customdata=cdata(sub, "pf"),
                    hovertemplate=f"<b>{name}</b> · recipe %{{customdata[1]}}<br>"
                    + hover_inputs
                    + "<extra></extra>",
                )
    style(fig, theme, 620)
    fig.update_layout(
        clickmode="event",
        uirevision=f"ds:{run_id}:{iteration}:{method}:{perplexity}",
        margin={"l": 30, "r": 10, "t": 40, "b": 30},
    )
    if method == "pca" and len(ratios) >= 2:
        xt, yt = f"PC 1 ({ratios[0]:.0%} of variance)", f"PC 2 ({ratios[1]:.0%})"
    elif method == "pca":
        xt, yt = "PC 1", "PC 2"
    else:
        xt, yt = "t-SNE 1 (no units)", "t-SNE 2"
    fig.update_xaxes(showticklabels=method == "pca", title_text=xt, zeroline=False)
    fig.update_yaxes(showticklabels=method == "pca", title_text=yt, zeroline=False)
    # Deduplicate legend entries created by the value / no-value split.
    seen = set()
    for trace in fig.data:
        trace.showlegend = trace.name not in seen
        seen.add(trace.name)
    note = [icon("info"), html.Span(_map_note(method, ratios))]
    return fig, note


@callback(
    Output("selection", "data", allow_duplicate=True),
    Output("toast", "data", allow_duplicate=True),
    Input("ds-graph", "clickData"),
    State("selection", "data"),
    State("ctx", "data"),
    prevent_initial_call=True,
)
def pick(click, selection, context):
    """Clicking a Pareto candidate toggles it in the batch."""
    _e, run_id, iteration = unpack(context)
    pts = (click or {}).get("points") or []
    if not run_id or not pts or not ctx.triggered:
        return no_update, no_update
    cd = pts[0].get("customdata")
    if not isinstance(cd, list) or cd[0] != "pf":
        return no_update, no_update
    rid = int(cd[1])
    selection = dict(selection or {})
    key = sel_key(run_id, iteration)
    current = list(selection.get(key, []))
    if rid in current:
        current.remove(rid)
        msg = toast("Removed from batch", f"Recipe #{rid}", "")
    else:
        current.append(rid)
        msg = toast("Added to batch", f"Recipe #{rid} · {len(current)} selected", "ok")
    selection[key] = current
    return selection, msg


# --- per-input coverage ------------------------------------------------------
@callback(
    Output("ds-coverage", "figure"),
    Input("ctx", "data"),
    Input("ds-cov-layers", "value"),
    Input("ds-cov-color", "value"),
    Input("theme", "data"),
    Input("refresh-signal", "data"),
)
def coverage(
    context, layers, color, theme, _signal
):  # pylint: disable=too-many-arguments,too-many-locals
    """Experiments vs. Pareto candidates along each scaled input.

    With a colour chosen, every shown point that has a value for it is placed
    on one shared colour scale (σ objectives exist for candidates only).
    """
    _e, run_id, iteration = unpack(context)
    if not run_id or iteration is None:
        return empty_figure("No run selected", theme, 360)
    pts, xs, okeys = _points(run_id, iteration)
    if pts is None:
        return empty_figure("No data", theme, 360)
    layers = layers if layers is not None else ["exp", "pf", "mfg"]
    shown = pts[pts["kind"].isin(layers)]
    cmin = cmax = 0.0
    title = ""
    coloured = bool(color) and color != TYPE and color in pts
    if coloured:
        vals = shown[color].astype(float)
        coloured = bool(vals.notna().any())
    if coloured:
        cmin, cmax = float(vals.min()), float(vals.max())
        title = _colour_title(color, okeys)
    fig = go.Figure()
    rng = np.random.default_rng(0)
    scale_shown = False
    for kind, name, base, symbol, offset in (
        ("pf", "Pareto candidates", COLORS["pareto"], "circle", -0.16),
        ("mfg", "Manufacturing candidates", MFG, "triangle-up", 0.0),
        ("exp", "Experiments", COLORS["experiment"], "square", 0.16),
    ):
        sub = pts[pts["kind"] == kind]
        if sub.empty or kind not in layers:
            continue
        has = (
            sub[color].notna().to_numpy()
            if coloured
            else np.zeros(len(sub), dtype=bool)
        )
        # Points with a value on the colour scale, then the rest in the layer colour.
        for part, use_scale in ((sub[has], True), (sub[~has], False)):
            if part.empty:
                continue
            xs_pos, ys = [], []
            for i, x in enumerate(xs):
                v = part[f"_n_{x}"].to_numpy()
                xs_pos.extend(i + offset + rng.uniform(-0.05, 0.05, len(v)))
                ys.extend(v)
            marker = {
                "size": 6 if kind != "exp" else 9,
                "symbol": symbol,
                "color": base,
                "opacity": 0.55 if kind != "exp" else 0.95,
            }
            hover = f"{name}<br>scaled value %{{y:.2f}}"
            if use_scale:
                marker.update(
                    color=np.tile(
                        part[color].astype(float).to_numpy(), len(xs)
                    ).tolist(),
                    colorscale=DESIGN_SCALE,
                    cmin=cmin,
                    cmax=cmax,
                    opacity=0.75 if kind != "exp" else 0.95,
                    showscale=not scale_shown,
                    colorbar={"title": {"text": title}, "thickness": 12, "len": 0.8},
                    line={"width": 0.6 if kind == "exp" else 0, "color": "white"},
                )
                scale_shown = True
                hover += f"<br><b>{title}: %{{marker.color:.4g}}</b>"
            fig.add_scatter(
                x=xs_pos,
                y=ys,
                mode="markers",
                name=name,
                legendgroup=kind,
                showlegend=use_scale or not has.any(),
                marker=marker,
                hovertemplate=hover + "<extra></extra>",
            )
    style(fig, theme, 360)
    fig.update_layout(margin={"l": 50, "r": 10, "t": 40, "b": 50})
    fig.update_xaxes(
        tickvals=list(range(len(xs))),
        ticktext=[""] * len(xs),
        range=[-0.5, len(xs) - 0.5],
    )
    fig.update_yaxes(
        range=[-0.05, 1.05], title_text="scaled to range (0 = min, 1 = max)"
    )
    for i, x in enumerate(xs):
        fig.add_annotation(
            label_box(
                x,
                theme,
                size=12,
                x=i,
                y=0,
                xref="x",
                yref="paper",
                yanchor="top",
                yshift=-8,
            )
        )
    return fig
