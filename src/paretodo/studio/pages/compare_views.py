"""Figures for the Compare page: two Pareto fronts in one or many projections."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import analysis as an
from ..theme import COLORS, empty_figure, style, tone_for
from .pareto_views import add_diagonal, boxed_axis_labels, pairs_grid, pairs_height

_SURFACE = {"light": "#ffffff", "dark": "#161d27"}


def measured_col(obj, exp):
    """Measured column matching an objective (μ / R / plain), if any."""
    if exp is None or obj is None:
        return None
    return obj.var if obj.kind in (None, "μ", "R") and obj.var in exp else None


def new_experiments(ea, eb, xs) -> pd.DataFrame | None:
    """Rows of B's experiments whose inputs do not occur in A's."""
    if eb is None or ea is None or not set(xs) <= set(eb.columns):
        return None
    if not set(xs) <= set(ea.columns):
        return eb
    seen = set(map(tuple, np.round(ea[xs].to_numpy(dtype=float), 9)))
    mask = [tuple(r) not in seen for r in np.round(eb[xs].to_numpy(dtype=float), 9)]
    return eb[pd.Series(mask, index=eb.index)]


def _front_traces(
    fig, df, ox, oy, tag, name, overlays, theme, cell, legend
):  # pylint: disable=too-many-arguments
    """One front in one panel: 2-D non-dominated filled, rest open, staircase."""
    color = COLORS["a"] if tag == "A" else COLORS["b"]
    symbol = "circle" if tag == "A" else "diamond"
    surface = _SURFACE.get(theme or "light", "#ffffff")
    pts = an.to_minimization(df, [ox, oy])
    nd = an.non_dominated_mask(pts)
    ids = (
        df["RecipeID"].astype(int).to_frame().values.tolist()
        if "RecipeID" in df
        else [[i] for i in range(len(df))]
    )
    hover = (
        f"<b>{tag}</b> recipe %{{customdata[0]}}<br>{ox.label}: %{{x:.4g}}"
        f"<br>{oy.label}: %{{y:.4g}}<extra></extra>"
    )
    for mask, filled in ((~nd, False), (nd, True)):
        if (
            not mask.any()
            or tag.lower() not in overlays
            or (not filled and "dominated" not in overlays)
        ):
            continue
        fig.add_scatter(
            x=df.loc[mask, ox.column].astype(float),
            y=df.loc[mask, oy.column].astype(float),
            mode="markers",
            name=name if filled else f"{name} (dominated in view)",
            legendgroup=tag,
            showlegend=legend and filled,
            marker={
                "size": 9 if filled else 8,
                "symbol": symbol,
                "color": color if filled else surface,
                "line": {"width": 1.3, "color": color},
                "opacity": 0.95 if filled else 0.8,
            },
            customdata=[c for c, m in zip(ids, mask) if m],
            hovertemplate=hover,
            **cell,
        )
    if "stair" in overlays:
        sx, sy = an.staircase_2d(df, ox, oy)
        if len(sx):
            fig.add_scatter(
                x=sx,
                y=sy,
                mode="lines",
                name=f"{tag} attainment",
                legendgroup=tag,
                showlegend=False,
                hoverinfo="skip",
                line={"color": color, "width": 1.6},
                opacity=0.7,
                **cell,
            )


def _experiment_traces(
    fig, ox, oy, eb, new, overlays, cell, legend
):  # pylint: disable=too-many-arguments
    mx, my = measured_col(ox, eb), measured_col(oy, eb)
    if not mx or not my:
        return
    if "exp" in overlays:
        fig.add_scatter(
            x=eb[mx].astype(float),
            y=eb[my].astype(float),
            mode="markers",
            name="Experiments (B)",
            legendgroup="exp",
            showlegend=legend,
            marker={"size": 8, "symbol": "square", "color": COLORS["experiment"]},
            hovertemplate=(
                f"Experiment<br>{mx}: %{{x:.4g}}<br>{my}: %{{y:.4g}}<extra></extra>"
            ),
            **cell,
        )
    if "new" in overlays and new is not None and len(new):
        fig.add_scatter(
            x=new[mx].astype(float),
            y=new[my].astype(float),
            mode="markers",
            name=f"New experiments ({len(new)})",
            legendgroup="new",
            showlegend=legend,
            marker={
                "size": 12,
                "symbol": "square",
                "color": COLORS["new_experiment"],
                "line": {"width": 1.5, "color": "white"},
            },
            hovertemplate=(
                f"New experiment<br>{mx}: %{{x:.4g}}<br>{my}: %{{y:.4g}}<extra></extra>"
            ),
            **cell,
        )


def overlay_figure(
    view, fa, fb, names, objs, x, y, overlays, eb, new, theme
):  # pylint: disable=too-many-arguments,too-many-locals
    """Both fronts as side-by-side pairs or a single chosen projection.

    Returns (figure, pixel height).
    """
    overlays = overlays or []
    lookup = {o.column: o for o in objs}
    if view == "2d":
        ox, oy = lookup.get(x), lookup.get(y)
        if ox is None or oy is None:
            return empty_figure("Choose X and Y", theme, 540), 540
        fig = go.Figure()
        add_diagonal(fig, [fa, fb], ox, oy)
        for tag, df in (("A", fa), ("B", fb)):
            _front_traces(fig, df, ox, oy, tag, names[tag], overlays, theme, {}, True)
        _experiment_traces(fig, ox, oy, eb, new, overlays, {}, True)
        style(fig, theme, 540)
        fig.update_layout(dragmode="zoom", margin={"t": 44, "b": 64, "r": 10})
        fig.update_xaxes(automargin=False)
        fig.update_yaxes(automargin=False)
        left = boxed_axis_labels(
            fig,
            "xaxis",
            "yaxis",
            ox.long_label,
            oy.long_label,
            pd.concat([fa[oy.column], fb[oy.column]]),
            theme,
            (tone_for(ox), tone_for(oy)),
        )
        fig.update_layout(margin={"l": left})
        return fig, 540

    if len(objs) < 2:
        return empty_figure("Need at least two shared objectives", theme, 400), 400
    _n, rows, cols = pairs_grid(len(objs))
    height = pairs_height(len(objs)) + 30
    fig = make_subplots(
        rows=rows,
        cols=cols,
        horizontal_spacing=0.09,
        vertical_spacing=min(0.3, 110 / height) if rows > 1 else 0.0,
    )
    left = 60.0
    for k, (ox, oy) in enumerate(combinations(objs, 2)):
        cell = {"row": k // cols + 1, "col": k % cols + 1}
        add_diagonal(fig, [fa, fb], ox, oy, cell)
        for tag, df in (("A", fa), ("B", fb)):
            _front_traces(
                fig, df, ox, oy, tag, names[tag], overlays, theme, cell, k == 0
            )
        _experiment_traces(fig, ox, oy, eb, new, overlays, cell, k == 0)
        suffix = "" if k == 0 else str(k + 1)
        need = boxed_axis_labels(
            fig,
            "xaxis" + suffix,
            "yaxis" + suffix,
            ox.label,
            oy.label,
            pd.concat([fa[oy.column], fb[oy.column]]),
            theme,
            (tone_for(ox), tone_for(oy)),
        )
        if cell["col"] == 1:
            left = max(left, need)
    seen = set()
    for trace in fig.data:  # one legend entry per group, wherever it first appears
        group = trace.legendgroup
        if group in ("exp", "new"):
            trace.showlegend = group not in seen
            seen.add(group)
    style(fig, theme, height)
    fig.update_layout(
        dragmode="zoom",
        margin={"l": left, "r": 10, "t": 44, "b": 60},
        uirevision="cmp-pairs",
    )
    fig.update_xaxes(automargin=False)
    fig.update_yaxes(automargin=False)
    return fig, height
