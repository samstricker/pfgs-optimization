"""Plotly styling for PFGS Studio (light + dark)."""

from __future__ import annotations

import plotly.graph_objects as go

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

# Navy / burnt-orange palette. Blue = model & Pareto, orange = operator choices.
NAVY = "#1f4e79"
ORANGE = "#d9731f"

COLORS = {
    "pareto": NAVY,
    "selected": ORANGE,
    "experiment": "#3c4652",
    "new_experiment": "#2f7a55",
    "excluded": "#c4cad3",
    "a": NAVY,
    "b": ORANGE,
    "auto": "#7aa3cc",
    "outline": "#14304d",
    "selected_line": "#8a4510",
    "diagonal": "#5f6b7a",
}

# Lighter equivalents used automatically on the dark theme (see ``style``).
_DARK_SWAP = {
    NAVY: "#6f9bd0",
    "#3c4652": "#b3bcc8",
    "#c4cad3": "#3e4958",
    "#14304d": "#a9c4e4",
    "#2f7a55": "#5fb38a",
    ORANGE: "#e8893a",
    "#8a4510": "#f6c79c",
    "#5f6b7a": "#a3adba",
}

# Sequential scales: blue for means, orange for uncertainty.
BLUES = [[0.0, "#f3f6fa"], [0.35, "#a9c1dc"], [0.7, "#4f7cab"], [1.0, "#16304f"]]
ORANGES = [[0.0, "#fdf6ef"], [0.4, "#f1c193"], [0.75, "#d9731f"], [1.0, "#7a3a0b"]]
SEQUENTIAL = BLUES

_PALETTES = {
    "light": {
        "bg": "rgba(0,0,0,0)",
        "text": "#334155",
        "strong": "#18212d",
        "muted": "#64748b",
        "grid": "#eef2f7",
        "line": "#cbd5e1",
        "hover_bg": "#ffffff",
        "box_bg": "#eef2f7",
        "box_border": "#cdd5e0",
    },
    "dark": {
        "bg": "rgba(0,0,0,0)",
        "text": "#cbd5e1",
        "strong": "#e6e9ee",
        "muted": "#94a3b8",
        "grid": "#1e293b",
        "line": "#334155",
        "hover_bg": "#0f172a",
        "box_bg": "#1d2632",
        "box_border": "#334050",
    },
}


def style(fig: go.Figure, theme: str = "light", height: int | None = None) -> go.Figure:
    """Apply the Studio look to a figure in place and return it."""
    pal = _PALETTES.get(theme or "light", _PALETTES["light"])
    axis = {
        "gridcolor": pal["grid"],
        "zerolinecolor": pal["grid"],
        "linecolor": pal["line"],
        "tickfont": {"color": pal["muted"], "size": 11},
        "title": {"font": {"color": pal["strong"], "size": 13, "weight": 600}},
        "automargin": True,
    }
    fig.update_layout(
        paper_bgcolor=pal["bg"],
        plot_bgcolor=pal["bg"],
        font={"family": FONT, "color": pal["text"], "size": 12},
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
        hoverlabel={
            "bgcolor": pal["hover_bg"],
            "bordercolor": pal["line"],
            "font": {"family": FONT, "color": pal["text"], "size": 12},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "xanchor": "left",
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": pal["muted"]},
        },
        colorway=[NAVY, ORANGE, "#5b7f9e", "#a8642a", "#2f7a55", "#7d8794"],
        dragmode="lasso",
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    if height:
        fig.update_layout(height=height)
    if theme == "dark":
        _swap_colors(fig)
    return fig


def _swap_colors(fig: go.Figure) -> None:
    """Replace light-theme palette colours on traces with dark-theme ones."""
    for trace in fig.data:
        for part in ("marker", "line", "textfont"):
            obj = getattr(trace, part, None)
            if obj is None:
                continue
            col = getattr(obj, "color", None)
            if isinstance(col, str) and col in _DARK_SWAP:
                obj.color = _DARK_SWAP[col]
            elif isinstance(col, (list, tuple)) and any(
                isinstance(c, str) and c in _DARK_SWAP for c in col
            ):
                obj.color = [_DARK_SWAP.get(c, c) for c in col]
            sub = getattr(obj, "line", None)
            sub_col = getattr(sub, "color", None)
            if sub is not None and isinstance(sub_col, str) and sub_col in _DARK_SWAP:
                setattr(sub, "color", _DARK_SWAP[sub_col])


def empty_figure(message: str, theme: str = "light", height: int = 360) -> go.Figure:
    """A blank figure with a centred message."""
    pal = _PALETTES.get(theme or "light", _PALETTES["light"])
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        showarrow=False,
        font={"size": 13, "color": pal["muted"], "family": FONT},
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    style(fig, theme, height)
    return fig


GRAPH_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["autoScale2d", "toggleSpikelines"],
    "toImageButtonOptions": {"format": "png", "scale": 3},
}


# Badge tones of the "Optimization problem" table (assets/studio.css .badge-*):
# (soft background, text colour) per theme.
_TONES = {
    "light": {
        "primary": ("#e9eef5", "#1f3a5f"),
        "warning": ("#fbf3e6", "#b86e12"),
        "danger": ("#f9ecec", "#b33a3a"),
        "success": ("#eaf4ee", "#2f7a55"),
        "neutral": ("#eef0f3", "#36414f"),
    },
    "dark": {
        "primary": ("#1f2d3f", "#8fb3de"),
        "warning": ("#33291b", "#e0a54a"),
        "danger": ("#352325", "#e07a7a"),
        "success": ("#1d3029", "#5fb38a"),
        "neutral": ("#1d2632", "#c5ccd6"),
    },
}

KIND_TONES = {
    None: "primary",
    "μ": "primary",
    "σ": "warning",
    "P": "danger",
    "R": "success",
}


def tone_for(obj) -> str:
    """Badge tone for an objective (or ``neutral`` for inputs / unknown columns)."""
    if obj is None:
        return "neutral"
    return KIND_TONES.get(getattr(obj, "kind", None), "neutral")


def label_box(
    text: str, theme: str = "light", size: float = 13, tone: str = "neutral", **kwargs
) -> dict:
    """Annotation spec for an axis label styled like the objective-type badges."""
    tones = _TONES.get(theme or "light", _TONES["light"])
    bg, fg = tones.get(tone, tones["neutral"])
    spec = {
        "text": text,
        "showarrow": False,
        "font": {"family": FONT, "size": size, "color": fg, "weight": 600},
        "bgcolor": bg,
        "bordercolor": bg,
        "borderwidth": 1,
        "borderpad": 5,
        "xref": "paper",
        "yref": "paper",
    }
    spec.update(kwargs)
    return spec
