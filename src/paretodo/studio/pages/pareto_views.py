"""Helpers for the Pareto page: alternate views and automatic selection."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import html
from plotly.subplots import make_subplots

from .. import analysis as an
from .. import data
from ..theme import BLUES, COLORS, empty_figure, label_box, style, tone_for

PF_NOTES = {
    "pairs": (
        "Each panel projects the Pareto front onto two objectives. Filled points"
        " are non-dominated in that projection (the best trade-off for those two"
        " objectives); open points are on the full front but dominated in this"
        " view. Red dashed lines and shading mark your requirements; green squares"
        " are new experiments (only where both axes are measured)."
    ),
    "2d": (
        "One projection with freely chosen axes and optional colour. The line is"
        " the 2-D attainment front of the points that meet your requirements."
    ),
    "parallel": (
        "One line per candidate recipe, through the objectives and then the"
        " process inputs. Blue = meets your requirements, grey = excluded, orange"
        " = selected. Red bars show requirement ranges; drag along an axis to"
        " highlight a range."
    ),
}

PAIR_PANEL_PX = 400
REQ_LINE = {"color": "#c0392b", "width": 1.6, "dash": "dash"}
REQ_FILL = "rgba(192, 57, 43, 0.07)"


def add_requirement_bounds(fig, df, ox, oy, reqs, row=None, col=None):
    """Red dashed lines + light shading where requirements exclude a region."""
    kw = {"row": row, "col": col} if row is not None else {}
    for obj, axis in ((ox, "x"), (oy, "y")):
        if obj is None or obj.column not in (reqs or {}):
            continue
        lo, hi = reqs[obj.column]
        vals = df[obj.column].astype(float)
        vmin, vmax = float(vals.min()), float(vals.max())
        pad = (vmax - vmin) * 0.04 or 1e-9
        for bound, far in ((lo, vmin - pad), (hi, vmax + pad)):
            if bound is None:
                continue
            bound = float(bound)
            if axis == "x":
                fig.add_vrect(
                    x0=far,
                    x1=bound,
                    fillcolor=REQ_FILL,
                    line_width=0,
                    layer="below",
                    **kw,
                )
                fig.add_vline(x=bound, line=REQ_LINE, **kw)
            else:
                fig.add_hrect(
                    y0=far,
                    y1=bound,
                    fillcolor=REQ_FILL,
                    line_width=0,
                    layer="below",
                    **kw,
                )
                fig.add_hline(y=bound, line=REQ_LINE, **kw)


_SURFACE = {"light": "#ffffff", "dark": "#161d27"}


def _tick_px(values) -> float:
    """Rough pixel width of Plotly's y tick labels for this data range."""
    vals = [float(v) for v in values if np.isfinite(v)]
    if not vals:
        return 30.0
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or abs(hi) or 1.0
    decimals = max(0, -int(np.floor(np.log10(span / 5))))

    def width(v: float) -> int:
        return len(f"{v:.{decimals}f}")

    return max(width(lo), width(hi)) * 6.6 + 8


def boxed_axis_labels(
    fig, xaxis, yaxis, xlabel, ylabel, yvalues, theme, tones=("neutral", "neutral")
) -> float:  # pylint: disable=too-many-arguments
    """Replace the axis titles of one panel with boxed labels.

    Returns the pixels needed left of the panel for the y label.
    """
    xd = fig.layout[xaxis].domain or (0, 1)
    yd = fig.layout[yaxis].domain or (0, 1)
    fig.add_annotation(
        label_box(
            xlabel,
            theme,
            tone=tones[0],
            x=(xd[0] + xd[1]) / 2,
            y=yd[0],
            xanchor="center",
            yanchor="top",
            yshift=-26,
        )
    )
    shift = _tick_px(yvalues) + 4
    fig.add_annotation(
        label_box(
            ylabel,
            theme,
            tone=tones[1],
            x=xd[0],
            y=(yd[0] + yd[1]) / 2,
            xanchor="right",
            yanchor="middle",
            xshift=-shift,
            textangle=-90,
        )
    )
    return shift + 30


def add_new_experiments(fig, new, mx, my, cell=None, showlegend=False):
    """Experiments measured since the previous iteration, highlighted in green."""
    if new is None or new.empty or not mx or not my:
        return
    fig.add_scatter(
        x=new[mx].astype(float),
        y=new[my].astype(float),
        mode="markers",
        name=f"New experiments ({len(new)})",
        legendgroup="new",
        showlegend=showlegend,
        marker={
            "size": 12,
            "symbol": "square",
            "color": COLORS["new_experiment"],
            "line": {"width": 1.5, "color": "white"},
        },
        hovertemplate=(
            f"New experiment<br>{mx}: %{{x:.4g}}<br>{my}: %{{y:.4g}}<extra></extra>"
        ),
        **(cell or {}),
    )


def pairs_grid(n_objectives: int) -> tuple[int, int, int]:
    """(pairs, rows, cols) of the side-by-side projection grid."""
    n_pairs = n_objectives * (n_objectives - 1) // 2
    cols = max(1, min(3, n_pairs))
    rows = max(1, -(-n_pairs // cols))
    return n_pairs, rows, cols


def pairs_height(n_objectives: int) -> int:
    """Pixel height of the pairs figure."""
    _n, rows, _c = pairs_grid(n_objectives)
    return rows * PAIR_PANEL_PX + 40


def _same_quantity(a: an.Objective, b: an.Objective) -> bool:
    """μ(y) vs R(y): a y = x line helps compare nominal and robust values."""
    return a.var == b.var and {a.kind, b.kind} <= {"μ", "R", None} and a.kind != b.kind


def add_diagonal(fig, frames, ox, oy, cell=None):
    """Dashed y = x reference for nominal-vs-robust panels (robust ≤ nominal)."""
    if ox is None or oy is None or not _same_quantity(ox, oy):
        return
    vals = np.concatenate(
        [f[[ox.column, oy.column]].to_numpy(dtype=float).ravel() for f in frames]
    )
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return
    lo, hi = float(vals.min()), float(vals.max())
    fig.add_scatter(
        x=[lo, hi],
        y=[lo, hi],
        mode="lines",
        name="y = x",
        showlegend=False,
        hoverinfo="skip",
        line={"color": COLORS["diagonal"], "width": 1.6, "dash": "dash"},
        **(cell or {}),
    )
    fig.add_scatter(
        x=[hi],
        y=[hi],
        mode="text",
        text=["y = x  "],
        textposition="bottom left",
        textfont={"size": 11, "color": COLORS["diagonal"]},
        showlegend=False,
        hoverinfo="skip",
        **(cell or {}),
    )


def pairs_view(
    df,
    objs,
    feas,
    is_sel,
    saved_ids,
    overlays,
    exp,
    measured,
    theme,
    reqs=None,
    new=None,
):  # pylint: disable=too-many-arguments,too-many-locals
    """Side-by-side 2-D projections of every objective pair.

    In each panel the recipes that are non-dominated *in that projection* are
    filled; the rest of the (n-D) front is drawn as open rings.
    """
    if len(objs) < 2:
        return empty_figure("Need at least two objectives", theme, 400)
    pairs = list(combinations(objs, 2))
    _n, rows, cols = pairs_grid(len(objs))
    height = pairs_height(len(objs))
    fig = make_subplots(
        rows=rows,
        cols=cols,
        horizontal_spacing=0.09,
        vertical_spacing=min(0.3, 110 / height) if rows > 1 else 0.0,
    )
    surface = _SURFACE.get(theme or "light", "#ffffff")
    navy = COLORS["pareto"]
    overlays = overlays or []
    ids = df["RecipeID"].astype(int)
    saved = ids.isin(saved_ids or [])

    def cdata(mask):
        return ids[mask].to_frame().values.tolist()

    left = 60.0

    for k, (ox, oy) in enumerate(pairs):
        row, col = k // cols + 1, k % cols + 1
        hover = (
            "<b>Recipe %{customdata[0]}</b><br>"
            + f"{ox.label}: %{{x:.4g}}<br>{oy.label}: %{{y:.4g}}"
        )
        nd = np.zeros(len(df), dtype=bool)
        if feas.any():
            pts = an.to_minimization(df[feas], [ox, oy])
            nd[np.flatnonzero(feas.to_numpy())] = an.non_dominated_mask(pts)
        layers = []
        if "excluded" in overlays:
            layers.append(
                (
                    ~feas.to_numpy() & ~is_sel.to_numpy(),
                    "Excluded",
                    {"size": 6, "color": COLORS["excluded"], "opacity": 0.5},
                    "excluded",
                )
            )
        front_layers = [
            (
                feas.to_numpy() & ~nd & ~is_sel.to_numpy(),
                "Pareto front (dominated in this view)",
                {
                    "size": 8,
                    "color": surface,
                    "line": {"width": 1.4, "color": navy},
                },
                "",
            ),
            (
                nd & ~is_sel.to_numpy(),
                "Pareto front (this 2-D view)",
                {
                    "size": 9,
                    "color": navy,
                    "line": {"width": 0.8, "color": COLORS["outline"]},
                },
                "non-dominated in this view",
            ),
        ]
        if "front" in overlays:
            # Open rings (dominated in this 2-D view) can be switched off.
            layers += front_layers if "dominated" in overlays else front_layers[1:]
        for mask, name, marker, tag in layers:
            if not mask.any():
                continue
            fig.add_scatter(
                x=df.loc[mask, ox.column].astype(float),
                y=df.loc[mask, oy.column].astype(float),
                mode="markers",
                name=name,
                marker=marker,
                customdata=cdata(mask),
                hovertemplate=hover + f"<extra>{tag}</extra>",
                row=row,
                col=col,
            )
        if "stair" in overlays and nd.any():
            sx, sy = an.staircase_2d(df[nd], ox, oy)
            fig.add_scatter(
                x=sx,
                y=sy,
                mode="lines",
                hoverinfo="skip",
                line={"color": navy, "width": 1, "shape": "linear"},
                opacity=0.45,
                row=row,
                col=col,
            )
        add_diagonal(fig, [df], ox, oy, {"row": row, "col": col})
        mx, my = measured(ox), measured(oy)
        if "exp" in overlays and exp is not None and mx and my:
            fig.add_scatter(
                x=exp[mx].astype(float),
                y=exp[my].astype(float),
                mode="markers",
                name="Experiments (measured)",
                marker={
                    "size": 8,
                    "symbol": "square",
                    "color": COLORS["experiment"],
                    "line": {"width": 1, "color": surface},
                },
                hovertemplate=(
                    f"Experiment<br>{mx}: %{{x:.4g}}<br>{my}: %{{y:.4g}}<extra></extra>"
                ),
                row=row,
                col=col,
            )
        if "new" in overlays:
            add_new_experiments(fig, new, mx, my, {"row": row, "col": col})
        if "sel" in overlays and saved.any():
            fig.add_scatter(
                x=df.loc[saved, ox.column].astype(float),
                y=df.loc[saved, oy.column].astype(float),
                mode="markers",
                name="Saved batch",
                marker={
                    "size": 16,
                    "symbol": "circle-open",
                    "color": COLORS["selected"],
                    "line": {"width": 1.6},
                },
                customdata=cdata(saved.to_numpy()),
                hovertemplate=hover + "<extra>saved batch</extra>",
                row=row,
                col=col,
            )
        sel = is_sel.to_numpy()
        if "sel" in overlays and sel.any():
            fig.add_scatter(
                x=df.loc[sel, ox.column].astype(float),
                y=df.loc[sel, oy.column].astype(float),
                mode="markers",
                name="Selected",
                marker={
                    "size": 11,
                    "symbol": "diamond",
                    "color": COLORS["selected"],
                    "line": {"width": 1, "color": COLORS["selected_line"]},
                },
                customdata=cdata(sel),
                hovertemplate=hover + "<extra>selected</extra>",
                row=row,
                col=col,
            )
        add_requirement_bounds(fig, df, ox, oy, reqs, row=row, col=col)
        suffix = "" if k == 0 else str(k + 1)
        need = boxed_axis_labels(
            fig,
            "xaxis" + suffix,
            "yaxis" + suffix,
            ox.label,
            oy.label,
            df[oy.column],
            theme,
            (tone_for(ox), tone_for(oy)),
        )
        if col == 1:
            left = max(left, need)
    style(fig, theme, height)
    fig.update_layout(
        showlegend=False,
        clickmode="event",
        margin={"l": left, "r": 10, "t": 20, "b": 60},
        uirevision="pairs:" + ",".join(o.column for o in objs),
    )
    fig.update_xaxes(automargin=False)
    fig.update_yaxes(automargin=False)
    return fig


_PARALLEL_FLAT = {
    # excluded, meets requirements, selected — light and dark theme
    "light": ("#c4cad3", "#1f4e79", "#d9731f"),
    "dark": ("#3e4958", "#6f9bd0", "#e8893a"),
}


def parallel_line_style(n_lines: int) -> tuple[float, float]:
    """(width px, opacity) for ``n_lines`` polylines: few lines → thick and solid."""
    n = max(int(n_lines), 1)
    width = float(np.clip(4.0 - 0.9 * np.log10(n), 1.0, 3.5))
    opacity = float(np.clip(1.05 - 0.15 * np.log10(n), 0.45, 0.95))
    return width, opacity


def _hover_value(value) -> str:
    return an.fmt(value) if pd.api.types.is_number(value) else str(value)


def _axis_scale(series, categories=None):
    """Values mapped to [0, 1] plus the axis ticks as (position, text)."""
    if categories is not None or not pd.api.types.is_numeric_dtype(series):
        labels = [
            str(c) for c in (categories or sorted(series.dropna().astype(str).unique()))
        ]
        extra = sorted(set(series.dropna().astype(str)) - set(labels))
        labels += extra
        pos = {
            c: (i / (len(labels) - 1) if len(labels) > 1 else 0.5)
            for i, c in enumerate(labels)
        }
        scaled = series.astype(str).map(pos).astype(float)
        return scaled.to_numpy(), list(zip(pos.values(), labels))
    vals = series.astype(float).to_numpy()
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    span = hi - lo
    if not np.isfinite(span) or span == 0:
        return np.full(len(vals), 0.5), [(0.5, an.fmt(lo))]
    ticks = [(t, an.fmt(lo + t * span)) for t in (0.0, 0.5, 1.0)]
    return (vals - lo) / span, ticks


def parallel_figure(  # pylint: disable=too-many-arguments,too-many-locals
    df, cols, groups, theme, height, reqs=None, categories=None, hover_id=None
):
    """Parallel coordinates drawn with line traces (so the line width can scale).

    ``groups`` is a list of ``(mask, colour, name)`` drawn in order (later on
    top); ``reqs`` maps a column to its (lo, hi) requirement, drawn as a red bar
    on the axis; ``categories`` maps categorical columns to their label order.
    """
    categories = categories or {}
    pal_muted = "#7d8794"
    tick_bg = "rgba(15,23,42,0.8)" if theme == "dark" else "rgba(255,255,255,0.85)"
    scaled, ticks = {}, {}
    for c in cols:
        scaled[c], ticks[c] = _axis_scale(df[c], categories.get(c))
    n_axes = len(cols)
    n_lines = int(sum(np.asarray(m, dtype=bool).sum() for m, _c, _n in groups))
    width, opacity = parallel_line_style(n_lines)
    xs = list(range(n_axes))
    ids = df[hover_id].to_numpy() if hover_id and hover_id in df else np.arange(len(df))
    fig = go.Figure()
    for mask, colour, name in groups:
        idx = np.flatnonzero(np.asarray(mask, dtype=bool))
        if not len(idx):
            continue
        px, py, text = [], [], []
        for r in idx:
            px += xs + [None]
            py += [scaled[c][r] for c in cols] + [None]
            label = f"Recipe {ids[r]}" if hover_id else name
            text += [
                f"{label}<br>{an.pretty(c)}: {_hover_value(df[c].iloc[r])}"
                for c in cols
            ] + [None]
        fig.add_trace(
            go.Scatter(
                x=px,
                y=py,
                mode="lines",
                name=name,
                line={"color": colour, "width": width},
                opacity=opacity,
                text=text,
                hoverinfo="text",
                connectgaps=False,
            )
        )
    for i, c in enumerate(cols):
        fig.add_shape(
            type="line",
            x0=i,
            x1=i,
            y0=0,
            y1=1,
            xref="x",
            yref="y",
            line={"color": pal_muted, "width": 1},
            layer="below",
        )
        for pos, txt in ticks[c]:
            fig.add_annotation(
                x=i,
                y=pos,
                xref="x",
                yref="y",
                text=txt,
                showarrow=False,
                xanchor="right",
                xshift=-5,
                font={"size": 10, "color": pal_muted},
                bgcolor=tick_bg,
                borderpad=1,
            )
        if c in (reqs or {}) and pd.api.types.is_numeric_dtype(df[c]):
            lo, hi = reqs[c]
            vmin, vmax = float(df[c].min()), float(df[c].max())
            span = (vmax - vmin) or 1.0
            y0 = 0.0 if lo is None else float(np.clip((float(lo) - vmin) / span, 0, 1))
            y1 = 1.0 if hi is None else float(np.clip((float(hi) - vmin) / span, 0, 1))
            fig.add_shape(
                type="line",
                x0=i,
                x1=i,
                y0=y0,
                y1=y1,
                xref="x",
                yref="y",
                line={"color": COLORS.get("constraint", "#c0392b"), "width": 6},
                opacity=0.55,
            )
    style(fig, theme, height)
    fig.update_layout(showlegend=False, dragmode=False, hovermode="closest")
    fig.update_xaxes(visible=False, range=[0, max(n_axes - 1, 1)], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-0.04, 1.04], fixedrange=True)
    return fig


def parallel_view(
    df, objs, xs, feas, is_sel, theme, reqs=None, overlays=None, categories=None
):  # pylint: disable=too-many-arguments,too-many-locals
    """Parallel coordinates over objectives and inputs, in flat colours.

    Blue = meets the requirements, grey = excluded, orange = selected / marked.
    Requirement ranges are shown as red bars on the axes. Line width adapts to
    the number of recipes. ``overlays`` switches the groups on/off (``front``,
    ``excluded``, ``sel``); ``categories`` gives the label order of categorical
    inputs.
    """
    cols = [o.column for o in objs] + [x for x in xs if x in df]
    grey, blue, orange = _PARALLEL_FLAT.get(theme or "light", _PARALLEL_FLAT["light"])
    sel = (
        np.asarray(is_sel, dtype=bool)
        if is_sel is not None
        else np.zeros(len(df), dtype=bool)
    )
    feas_arr = np.asarray(feas, dtype=bool)
    show = set(overlays) if overlays is not None else {"front", "excluded", "sel"}
    groups = [
        (~sel & ~feas_arr & ("excluded" in show), grey, "Excluded"),
        (~sel & feas_arr & ("front" in show), blue, "Meets requirements"),
        (sel & ("sel" in show), orange, "Selected"),
    ]
    if not any(np.any(m) for m, _c, _n in groups):
        return empty_figure("All point groups are switched off", theme, 560)
    fig = parallel_figure(
        df.reset_index(drop=True),
        cols,
        groups,
        theme,
        560,
        reqs=reqs,
        categories=categories,
        hover_id="RecipeID",
    )
    fig.update_layout(margin={"l": 60, "r": 110, "b": 30})
    lookup = {o.column: o for o in objs}
    add_parallel_labels(
        fig,
        [an.pretty(c) for c in cols],
        theme,
        tones={an.pretty(c): tone_for(lookup.get(c)) for c in cols},
    )
    return fig


def add_parallel_labels(fig, labels, theme, width_px: float = 1100, tones=None):
    """Boxed axis names above a parcoords trace (tilted when space is tight)."""
    n = len(labels)
    longest = max((len(t) for t in labels), default=0)
    text_px = longest * 7.5 + 12
    tilt = n > 1 and text_px > width_px / max(n - 1, 1) - 8
    angle = 40 if tilt else 0
    for i, text in enumerate(labels):
        fig.add_annotation(
            label_box(
                text,
                theme,
                size=12,
                tone=(tones or {}).get(text, "neutral"),
                x=i / (n - 1) if n > 1 else 0.5,
                y=1,
                xanchor="left" if tilt else "center",
                yanchor="bottom",
                yshift=22,
                textangle=-angle,
            )
        )
    top = 64 + (text_px * np.sin(np.radians(angle)) if tilt else 0)
    fig.update_layout(margin={"t": top})


def _measured_col(obj, exp):
    if exp is None or obj is None:
        return None
    if obj.kind in (None, "μ", "R") and obj.var in exp.columns:
        return obj.var
    return None


def _legend_swatch(label, color, hollow=False):
    style_ = (
        {"background": "transparent", "border": f"1.5px solid {color}"}
        if hollow
        else {"background": color}
    )
    return html.Span([html.Span(className="swatch", style=style_), label])


def single_view(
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
    uirev,
    reqs=None,
    new=None,
):  # pylint: disable=too-many-arguments,too-many-locals
    """One 2-D projection with optional colour scale; appends legend entries."""
    ox, oy = objs.get(x), objs.get(y)
    overlays = overlays or []
    fig = go.Figure()
    hover = (
        "<b>Recipe %{customdata[0]}</b><br>"
        + f"{an.pretty(x)}: %{{x:.4g}}<br>{an.pretty(y)}: %{{y:.4g}}"
    )

    def cdata(sub):
        return sub[["RecipeID"]].astype(int).values.tolist()

    if "excluded" in overlays and (~feas).any():
        sub = df[~feas & ~is_sel]
        fig.add_scatter(
            x=sub[x].astype(float),
            y=sub[y].astype(float),
            mode="markers",
            name="Excluded",
            marker={"size": 6, "color": COLORS["excluded"], "opacity": 0.5},
            customdata=cdata(sub),
            hovertemplate=hover + "<extra>excluded</extra>",
        )
    keep = feas & ~is_sel
    if "dominated" not in overlays and ox and oy and feas.any():
        # Only the recipes that are non-dominated for this X/Y pair.
        nd = np.zeros(len(df), dtype=bool)
        nd[np.flatnonzero(feas.to_numpy())] = an.non_dominated_mask(
            an.to_minimization(df[feas], [ox, oy])
        )
        keep = keep & nd
    sub = df[keep]
    marker = {"size": 9, "line": {"width": 0.8, "color": COLORS["outline"]}}
    extra = ""
    if color and color != "__none__" and color in df:
        marker.update(
            color=sub[color].astype(float),
            colorscale=BLUES,
            showscale=True,
            cmin=float(df[color].min()),
            cmax=float(df[color].max()),
            colorbar={
                "title": {"text": an.pretty(color), "side": "right"},
                "thickness": 10,
                "len": 0.8,
            },
        )
        extra = f"<br>{an.pretty(color)}: %{{marker.color:.4g}}"
    else:
        marker["color"] = COLORS["pareto"]
    if "front" in overlays:
        fig.add_scatter(
            x=sub[x].astype(float),
            y=sub[y].astype(float),
            mode="markers",
            name="Pareto front",
            marker=marker,
            customdata=cdata(sub),
            hovertemplate=hover + extra + "<extra></extra>",
        )
    if "stair" in overlays and ox and oy and feas.any():
        sx, sy = an.staircase_2d(df[feas], ox, oy)
        if len(sx):
            fig.add_scatter(
                x=sx,
                y=sy,
                mode="lines",
                name="2-D attainment",
                hoverinfo="skip",
                line={"color": COLORS["pareto"], "width": 1.2},
                opacity=0.5,
            )
    mx, my = _measured_col(ox, exp), _measured_col(oy, exp)
    if "exp" in overlays and mx and my:
        fig.add_scatter(
            x=exp[mx].astype(float),
            y=exp[my].astype(float),
            mode="markers",
            name="Experiments (measured)",
            marker={
                "size": 9,
                "symbol": "square",
                "color": COLORS["experiment"],
                "line": {"width": 1, "color": "white"},
            },
            hovertemplate=(
                f"Experiment<br>{mx}: %{{x:.4g}}<br>{my}: %{{y:.4g}}<extra></extra>"
            ),
        )
        legend.append(_legend_swatch("Experiments", COLORS["experiment"]))
    if "new" in overlays and new is not None and not new.empty and mx and my:
        add_new_experiments(fig, new, mx, my)
        legend.append(
            _legend_swatch(f"New experiments ({len(new)})", COLORS["new_experiment"])
        )
    if "sel" in overlays and saved_ids:
        sv = df[df["RecipeID"].isin(saved_ids)]
        if len(sv):
            fig.add_scatter(
                x=sv[x].astype(float),
                y=sv[y].astype(float),
                mode="markers",
                name="Saved batch",
                marker={
                    "size": 17,
                    "symbol": "circle-open",
                    "color": COLORS["selected"],
                    "line": {"width": 1.6},
                },
                customdata=cdata(sv),
                hovertemplate=hover + "<extra>saved batch</extra>",
            )
            legend.append(
                _legend_swatch(
                    f"Saved batch ({len(sv)})", COLORS["selected"], hollow=True
                )
            )
    sel = df[is_sel]
    if "sel" in overlays and len(sel):
        fig.add_scatter(
            x=sel[x].astype(float),
            y=sel[y].astype(float),
            mode="markers+text",
            name="Selected",
            text=sel["RecipeID"].astype(str),
            textposition="top center",
            textfont={"size": 10},
            marker={
                "size": 13,
                "symbol": "diamond",
                "color": COLORS["selected"],
                "line": {"width": 1.2, "color": COLORS["selected_line"]},
            },
            customdata=cdata(sel),
            hovertemplate=hover + "<extra>selected</extra>",
        )
    add_diagonal(fig, [df], ox, oy)
    add_requirement_bounds(fig, df, ox, oy, reqs)
    style(fig, theme, 560)
    fig.update_layout(
        showlegend=False,
        clickmode="event",
        uirevision=uirev,
        margin={"l": 90, "r": 10, "t": 20, "b": 64},
    )
    fig.update_xaxes(automargin=False)
    fig.update_yaxes(automargin=False)
    left = boxed_axis_labels(
        fig,
        "xaxis",
        "yaxis",
        ox.long_label if ox else an.pretty(x),
        oy.long_label if oy else an.pretty(y),
        df[y],
        theme,
        (tone_for(ox), tone_for(oy)),
    )
    fig.update_layout(margin={"l": left})
    return fig


def auto_select(df, run_id, iteration, n, requirements) -> list[int]:
    """Utopia-closest recipe plus spread picks via ``ParetoSelector``."""
    import polars as pl  # pylint: disable=import-outside-toplevel

    from paretodo import (  # pylint: disable=import-outside-toplevel
        InvestigationSpace,
        OptimizationProblem,
        ParetoSelector,
    )

    feasible = df[
        an.apply_requirements(df, (requirements or {}).get(run_id or "", {}) or {})
    ]
    if feasible.empty:
        raise ValueError("No recipes satisfy the current requirements.")
    n = min(n, len(feasible))
    space_path = data.artifact_path(run_id, None, "investigation_space.json")
    problem_path = data.artifact_path(run_id, None, "optimization_problem.json")
    if space_path is None or problem_path is None:
        raise ValueError(
            "Run has no investigation space / optimization problem logged."
        )
    space = InvestigationSpace.from_json(Path(space_path))
    problem = OptimizationProblem.from_json(Path(problem_path))
    exp = data.load_csv(run_id, iteration, "experiments")
    exp_pl = pl.from_pandas(exp[space.labels]) if exp is not None else None
    picked = ParetoSelector().select_recipes(
        pareto_front=pl.from_pandas(feasible.reset_index(drop=True)),
        investigation_space=space,
        optimization_problem=problem,
        n_samples=n,
        experiments_df=exp_pl,
    )
    return [int(v) for v in picked["RecipeID"].to_list()]
