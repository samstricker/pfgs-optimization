"""Requirement panels (range slider + min/max boxes) shared by several pages.

A page picks an id ``prefix`` (e.g. ``"req"`` on the Pareto page, ``"mreq"`` on
the Manufacturing page). Components get the ids ``{"type": prefix, "col": c}``
for the slider and ``{"type": f"{prefix}-lo" | f"{prefix}-hi", "col": c}`` for
the number boxes. Requirements are stored per run as ``{col: [lo, hi]}`` with
``None`` for an open side.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from dash import dcc, html

from .. import analysis as an


def _round(v: float) -> float:
    return float(f"{v:.4g}")


def _number(kind: str, col: str, value: float, placeholder: str) -> dcc.Input:
    return dcc.Input(
        id={"type": kind, "col": col},
        type="number",
        value=_round(value),
        debounce=True,
        placeholder=placeholder,
        className="req-num",
    )


def panel(df: pd.DataFrame, xs: list[str], reqs: dict, prefix: str) -> list:
    """Rows with a range slider and min/max boxes for objectives and inputs."""
    groups = [
        ("Objectives", [o.column for o in an.objectives(df)]),
        ("Process inputs", [x for x in xs if x in df.columns]),
    ]
    out: list = []
    for title, cols in groups:
        out.append(html.Div(title, className="field-label", style={"marginTop": "6px"}))
        for col in cols:
            lo, hi = float(df[col].min()), float(df[col].max())
            if hi <= lo:
                hi = lo + 1e-9
            val = (reqs or {}).get(col) or [lo, hi]
            val = [
                max(lo, val[0] if val[0] is not None else lo),
                min(hi, val[1] if val[1] is not None else hi),
            ]
            out.append(
                html.Div(
                    className="req-row",
                    children=[
                        html.Div(
                            html.Span(an.pretty(col), className="req-name", title=col),
                            className="req-head",
                        ),
                        html.Div(
                            className="req-controls",
                            children=[
                                _number(f"{prefix}-lo", col, val[0], "min"),
                                html.Div(
                                    dcc.RangeSlider(
                                        id={"type": prefix, "col": col},
                                        min=lo,
                                        max=hi,
                                        step=(hi - lo) / 200,
                                        value=val,
                                        marks=None,
                                        updatemode="mouseup",
                                        allow_direct_input=False,
                                        tooltip=None,
                                    ),
                                    className="req-slider",
                                ),
                                _number(f"{prefix}-hi", col, val[1], "max"),
                            ],
                        ),
                    ],
                )
            )
    return out


def sync(
    trig, values, typed_lo, typed_hi, ids, mins, maxs, reset: bool, prefix: str
):  # pylint: disable=too-many-arguments,too-many-locals
    """Reconcile slider and number boxes; return (reqs, sliders, los, his).

    A typed value (``trig`` is a ``{prefix}-lo/-hi`` id) wins over the slider of
    the same column; values are clamped to the range and ordered.
    """
    typed_kind = trig.get("type") if isinstance(trig, dict) else None
    reqs: dict = {}
    sliders, los, his = [], [], []
    for i, (id_, lo, hi) in enumerate(zip(ids, mins, maxs)):
        val = list(values[i]) if values[i] is not None else [lo, hi]
        if reset:
            val = [lo, hi]
        elif (
            typed_kind in (f"{prefix}-lo", f"{prefix}-hi")
            and trig.get("col") == id_["col"]
        ):
            a = typed_lo[i] if typed_lo[i] is not None else lo
            b = typed_hi[i] if typed_hi[i] is not None else hi
            a, b = max(lo, min(hi, float(a))), max(lo, min(hi, float(b)))
            val = [min(a, b), max(a, b)]
        sliders.append(val)
        los.append(_round(val[0]))
        his.append(_round(val[1]))
        tol = (hi - lo) * 1e-3
        if val[0] > lo + tol or val[1] < hi - tol:
            reqs[id_["col"]] = [
                val[0] if val[0] > lo + tol else None,
                val[1] if val[1] < hi - tol else None,
            ]
    return reqs, sliders, los, his


def translate(reqs: dict, source: Optional[pd.DataFrame], target: pd.DataFrame) -> dict:
    """Map requirements between fronts whose objective columns differ.

    Objectives are matched on (kind, variable) — e.g. ``obj:max(σ(y))`` on the
    PFGS front and ``obj:min(σ(y))`` on the manufacturing front — inputs by name.
    """
    by_key = {(o.kind, o.var): o.column for o in an.objectives(target)}
    src = an.objective_lookup(source)
    out = {}
    for col, bounds in (reqs or {}).items():
        if col in src:
            obj = src[col]
            mapped = by_key.get((obj.kind, obj.var))
            if mapped:
                out[mapped] = bounds
        elif col in target.columns:
            out[col] = bounds
    return out
