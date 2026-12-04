"""Shared controls for choosing an in-silico lab (simulator) model."""

from __future__ import annotations

from dash import Input, Output, callback, dcc, html

from .. import insilico
from ..components import dropdown, field, segmented


def controls(prefix: str, spec: dict | None = None) -> html.Div:
    """Model family, cell line, reactor, noise and seed inputs.

    Component ids are ``<prefix>-model``, ``-celltype``, ``-reactor``,
    ``-noise``, ``-seed``; call ``register(prefix)`` once to wire them.
    """
    spec = {**insilico.default_model(), **(spec or {})}
    cells = insilico.celltype_options()
    reactors = insilico.reactor_options()
    return html.Div(
        className="stack",
        style={"gap": "10px"},
        children=[
            field(
                "In-silico model",
                dropdown(
                    f"{prefix}-model",
                    options=insilico.model_options(),
                    value=spec.get("model"),
                ),
                hint=html.Span(id=f"{prefix}-model-hint"),
            ),
            html.Div(
                id=f"{prefix}-dbl",
                className="grid cols-2",
                style={"gap": "10px"},
                children=[
                    field(
                        "Cell line",
                        dropdown(
                            f"{prefix}-celltype",
                            options=cells,
                            value=spec.get("celltype")
                            or (cells[0]["value"] if cells else None),
                            clearable=False,
                        ),
                    ),
                    field(
                        "Reactor",
                        dropdown(
                            f"{prefix}-reactor",
                            options=reactors,
                            value=spec.get("reactor")
                            or (reactors[0]["value"] if reactors else None),
                            clearable=False,
                        ),
                    ),
                    field(
                        "Noise",
                        segmented(
                            f"{prefix}-noise",
                            insilico.noise_options(),
                            spec.get("noise") or "none",
                        ),
                    ),
                    field(
                        "Seed",
                        dcc.Input(
                            id=f"{prefix}-seed",
                            type="number",
                            step=1,
                            value=spec.get("seed", 11),
                        ),
                    ),
                ],
            ),
        ],
    )


def spec_from(model, celltype, reactor, noise, seed) -> dict:
    """Model spec from the control values."""
    spec = {"model": model or "dbiolab", "seed": seed}
    if spec["model"] == "dbiolab":
        spec.update(
            recipe=insilico.default_model().get("recipe"),
            celltype=celltype,
            reactor=reactor,
            noise=noise or "none",
        )
    return spec


def register(prefix: str) -> None:
    """Show the Digital Biolab fields only for that model."""

    @callback(
        Output(f"{prefix}-dbl", "style"),
        Output(f"{prefix}-model-hint", "children"),
        Input(f"{prefix}-model", "value"),
    )
    def _toggle(model):
        outs = ", ".join(insilico.outputs({"model": model}))
        if model == "himmelblau":
            return {"display": "none"}, (
                f"Analytical benchmark on two inputs · outputs: {outs}"
            )
        hint = (
            f"dbiolab 0.1.0, research base recipe (14-day fed-batch, 2 feeds)"
            f" · inputs: {insilico.INPUT_HELP}"
            f" · outputs: {outs}"
        )
        return {"gap": "10px"}, hint
