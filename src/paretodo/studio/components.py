"""Reusable UI building blocks."""

from __future__ import annotations

from typing import Any, Iterable, Optional

import pandas as pd
from dash import dash_table, dcc, html

from .analysis import fmt, pretty


def icon(name: str, extra: str = "") -> html.Span:
    """Monochrome SVG icon (defined as CSS masks in studio.css)."""
    return html.Span(className=f"icon icon-{name} {extra}".strip())


def page_header(
    title: str, subtitle: Any = None, actions: Optional[list] = None, eyebrow: str = ""
) -> html.Div:
    """Title row at the top of each page."""
    return html.Div(
        className="page-header",
        children=[
            html.Div(
                [
                    (
                        html.Div(eyebrow, className="eyebrow")
                        if eyebrow is not None and eyebrow != ""
                        else None
                    ),
                    html.H1(title),
                    (
                        html.Div(subtitle, className="subtitle")
                        if subtitle is not None
                        else None
                    ),
                ]
            ),
            html.Div(actions or [], className="page-actions"),
        ],
    )


def plot_note(text: Any, id_: Optional[str] = None) -> html.Div:
    """One or two sentences under a plot saying what it shows."""
    kwargs: dict[str, Any] = {"id": id_} if id_ is not None else {}
    return html.Div([icon("info"), html.Span(text)], className="plot-note", **kwargs)


def plot_export(graph_id: str, name: str) -> html.Div:
    """Expand + PNG / SVG export buttons for a graph.

    Export is a client-side Dash callback (app.py); the expand pop-up is plain
    JavaScript (assets/studio_modal.js) driven by the ``data-expand-*`` attributes.
    """
    title = name.replace("_", " ").capitalize()
    expand_attrs: dict[str, Any] = {
        "data-expand-graph": graph_id,
        "data-expand-title": title,
    }
    return html.Div(
        [
            html.Button(
                [icon("expand"), "Expand"],
                className="btn btn-sm btn-ghost",
                title="Open a large, zoomable version",
                **expand_attrs,
            ),
            *[
                html.Button(
                    [icon("download"), fmt.upper()],
                    id={
                        "type": "plot-export",
                        "graph": graph_id,
                        "name": name,
                        "fmt": fmt,
                    },
                    className="btn btn-sm btn-ghost",
                    title=f"Download this plot as {fmt.upper()}",
                )
                for fmt in ("png", "svg")
            ],
        ],
        className="plot-export",
    )


def card(
    children: Any,
    title: Any = None,
    subtitle: Any = None,
    tools: Any = None,
    class_name: str = "",
    body_class: str = "",
    footer: Any = None,
    **kwargs,
) -> html.Div:
    """A surface with optional header and footer (e.g. a plot explanation)."""
    head = None
    if title is not None or tools is not None:
        head = html.Div(
            className="card-head",
            children=[
                html.Div(
                    [
                        (
                            html.Div(title, className="card-title")
                            if title is not None
                            else None
                        ),
                        (
                            html.Div(subtitle, className="card-subtitle")
                            if subtitle is not None
                            else None
                        ),
                    ]
                ),
                html.Div(tools, className="card-tools") if tools is not None else None,
            ],
        )
    return html.Div(
        className=f"card {class_name}".strip(),
        children=[
            head,
            html.Div(children, className=f"card-body {body_class}".strip()),
            footer,
        ],
        **kwargs,
    )


def kpi(
    label: str, value: Any, hint: Any = None, tone: str = "", icon_name: str = ""
) -> html.Div:
    """A stat tile."""
    return html.Div(
        className=f"kpi {tone}".strip(),
        children=[
            html.Div(
                [icon(icon_name) if icon_name else None, html.Span(label)],
                className="kpi-label",
            ),
            html.Div(value, className="kpi-value"),
            html.Div(hint, className="kpi-hint") if hint is not None else None,
        ],
    )


def badge(text: str, tone: str = "neutral") -> html.Span:
    """Small coloured label."""
    return html.Span(text, className=f"badge badge-{tone}")


def empty_state(
    title: str, body: Any = None, icon_name: str = "inbox", action: Any = None
) -> html.Div:
    """Friendly placeholder when there is nothing to show."""
    return html.Div(
        className="empty-state",
        children=[
            html.Div(icon(icon_name), className="empty-icon"),
            html.Div(title, className="empty-title"),
            html.Div(body, className="empty-body") if body is not None else None,
            action,
        ],
    )


def field(label: str, control: Any, hint: Any = None, class_name: str = "") -> html.Div:
    """Labelled form control."""
    return html.Div(
        className=f"field {class_name}".strip(),
        children=[
            html.Label(label, className="field-label"),
            control,
            html.Div(hint, className="field-hint") if hint is not None else None,
        ],
    )


def dropdown(
    id_: Any, options: Iterable = (), value: Any = None, **kwargs
) -> dcc.Dropdown:
    """Consistently styled dropdown."""
    return dcc.Dropdown(
        id=id_,
        options=list(options),
        value=value,
        clearable=kwargs.pop("clearable", False),
        className=f"dd {kwargs.pop('className', '')}".strip(),
        **kwargs,
    )


def segmented(id_: Any, options: list, value: Any) -> dcc.RadioItems:
    """Segmented control built from RadioItems."""
    return dcc.RadioItems(
        id=id_,
        options=options,
        value=value,
        className="segmented",
        inputClassName="seg-input",
        labelClassName="seg-label",
        inline=True,
    )


def table_columns(df: pd.DataFrame, numeric_digits: int = 4) -> list[dict[str, Any]]:
    """DataTable column specs with pretty names and numeric formatting."""
    columns: list[dict[str, Any]] = []
    for col in df.columns:
        spec: dict[str, Any] = {"name": pretty(str(col)), "id": str(col)}
        if pd.api.types.is_float_dtype(df[col]):
            spec["type"] = "numeric"
            spec["format"] = {"specifier": f".{numeric_digits}~g"}
        elif pd.api.types.is_integer_dtype(df[col]):
            spec["type"] = "numeric"
        columns.append(spec)
    return columns


def data_table(
    df: pd.DataFrame,
    id_: Any = None,
    page_size: int = 12,
    numeric_digits: int = 4,
    highlight: Optional[dict[str, str]] = None,
    **kwargs,
) -> Any:
    """Modern DataTable with sensible defaults."""
    df = df.copy()
    columns = table_columns(df, numeric_digits)
    style_cond = list(kwargs.pop("style_data_conditional", []))
    for col, color in (highlight or {}).items():
        style_cond.append({"if": {"column_id": col}, "color": color, "fontWeight": 600})
    props: dict[str, Any] = {
        "data": df.to_dict("records"),
        "columns": columns,
        "page_size": page_size,
        "sort_action": "native",
        "filter_action": kwargs.pop("filter_action", "none"),
        "style_as_list_view": True,
        "style_table": {"overflowX": "auto"},
        "style_cell": {
            "fontFamily": "inherit",
            "fontSize": "12.5px",
            "padding": "8px 12px",
            "textAlign": "right",
            "minWidth": "70px",
            "maxWidth": "260px",
            "whiteSpace": "nowrap",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
        },
        "style_header": {"fontWeight": 600, "textAlign": "right"},
        "style_data_conditional": style_cond,
        "css": [{"selector": ".dash-spreadsheet-menu", "rule": "display:none"}],
    }
    if id_ is not None:
        props["id"] = id_
    props.update(kwargs)
    return dash_table.DataTable(**props)  # type: ignore[attr-defined]


def definition_list(items: list[tuple[str, Any]]) -> html.Dl:
    """Two-column key/value list."""
    children: list[Any] = []
    for key, value in items:
        children.extend([html.Dt(key), html.Dd(value)])
    return html.Dl(children, className="deflist")


def number(value: Any, digits: int = 4) -> str:
    """Format a number for display."""
    return fmt(value, digits)
