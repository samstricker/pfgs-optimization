"""Dash application shell: sidebar navigation, context bar and shared state."""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from . import config, data
from .components import icon
from .jobs import JOBS
from .config import SETTINGS

ASSETS = Path(__file__).parent / "assets"

app = Dash(
    __name__,
    assets_folder=str(ASSETS),
    suppress_callback_exceptions=True,
    title="PFGS Studio",
    update_title="",
)
server = app.server

# Pages register their callbacks on import.
from .pages import (  # noqa: E402  pylint: disable=wrong-import-position
    compare,
    design,
    experiments,
    manufacturing,
    model,
    overview,
    pareto,
    run,
    settings,
)

PAGES = [
    # path, label, icon, module, section
    ("/", "Overview", "overview", overview, "Campaign"),
    ("/experiments", "Experiments", "flask", experiments, "Campaign"),
    ("/pareto", "Pareto Front", "pareto", pareto, "Decide"),
    ("/design", "Design Space", "scatter", design, "Decide"),
    ("/model", "Surrogate Model", "model", model, "Decide"),
    ("/compare", "Compare Iterations", "compare", compare, "Decide"),
    ("/run", "Next Iteration", "rocket", run, "Act"),
    ("/manufacturing", "Manufacturing", "factory", manufacturing, "Act"),
    ("/settings", "Settings", "settings", settings, "System"),
]


def _nav() -> list:
    items: list = []
    section = None
    for path, label, icn, _module, sec in PAGES:
        if sec != section:
            items.append(html.Div(sec, className="nav-section"))
            section = sec
        badge_id = {"type": "nav-badge", "page": path}
        items.append(
            dcc.Link(
                [
                    icon(icn),
                    html.Span(label, className="nav-label"),
                    html.Span(id=badge_id, className="nav-badge"),
                ],
                href=path,
                className="nav-link",
                id={"type": "nav-link", "page": path},
            )
        )
    return items


def _ctx_item(label: str, child, cls: str) -> html.Div:
    return html.Div(
        [html.Div(label, className="ctx-label"), child], className=f"ctx-item {cls}"
    )


def layout() -> html.Div:
    """Root layout."""
    return html.Div(
        id="app-root",
        className="app",
        children=[
            dcc.Location(id="url"),
            dcc.Store(id="ctx", storage_type="local"),
            dcc.Store(id="theme", storage_type="local", data="light"),
            dcc.Store(id="sidebar-collapsed", storage_type="local", data=False),
            dcc.Store(id="selection", storage_type="local", data={}),
            dcc.Store(id="mfg-selection", storage_type="local", data={}),
            dcc.Store(id="mfg-requirements", storage_type="local", data={}),
            dcc.Store(id="requirements", storage_type="local", data={}),
            dcc.Store(id="batch", storage_type="local", data={}),
            dcc.Store(id="toast", data=None),
            dcc.Store(id="plot-export-sink"),
            dcc.Store(id="refresh-signal", data={"n": 0}),
            dcc.Store(id="active-job", storage_type="session"),
            dcc.Interval(id="job-poll", interval=1500),
            # ---------------- sidebar
            html.Aside(
                className="sidebar",
                children=[
                    dcc.Link(
                        className="brand",
                        href="/",
                        children=[
                            html.Div(icon("logo"), className="brand-mark"),
                            html.Div(
                                [
                                    html.Div("PFGS Studio", className="brand-name"),
                                    html.Div(
                                        "Human-in-the-loop BO", className="brand-sub"
                                    ),
                                ],
                                className="brand-text",
                            ),
                        ],
                    ),
                    *_nav(),
                    html.Div(className="sidebar-spacer"),
                    html.Div(
                        className="sidebar-footer",
                        children=[
                            html.Div(
                                [
                                    html.Span(id="conn-dot", className="dot"),
                                    html.Span(id="conn-text", className="conn-text"),
                                ],
                                className="conn grow",
                                title="MLflow connection",
                            ),
                            html.Button(
                                icon("moon"),
                                id="theme-toggle",
                                className="icon-btn",
                                title="Toggle dark mode",
                            ),
                            html.Button(
                                icon("menu"),
                                id="collapse-toggle",
                                className="icon-btn",
                                title="Collapse sidebar",
                            ),
                        ],
                    ),
                ],
            ),
            # ---------------- main
            html.Main(
                className="main",
                children=[
                    html.Header(
                        className="topbar",
                        children=[
                            html.Div(
                                className="ctx-group",
                                children=[
                                    _ctx_item(
                                        "Store",
                                        dcc.Dropdown(
                                            id="ctx-store",
                                            clearable=False,
                                            searchable=False,
                                            placeholder="mlflow.db",
                                            className="dd",
                                        ),
                                        "ctx-store",
                                    ),
                                    html.Span("›", className="ctx-sep"),
                                    _ctx_item(
                                        "Experiment",
                                        dcc.Dropdown(
                                            id="ctx-experiment",
                                            clearable=False,
                                            placeholder="Select experiment…",
                                            className="dd",
                                        ),
                                        "ctx-exp",
                                    ),
                                    html.Span("›", className="ctx-sep"),
                                    _ctx_item(
                                        "Run",
                                        dcc.Dropdown(
                                            id="ctx-run",
                                            clearable=False,
                                            placeholder="Select run…",
                                            className="dd",
                                        ),
                                        "ctx-run",
                                    ),
                                    html.Span("›", className="ctx-sep"),
                                    _ctx_item(
                                        "Iteration",
                                        dcc.Dropdown(
                                            id="ctx-iteration",
                                            clearable=False,
                                            placeholder="—",
                                            className="dd",
                                        ),
                                        "ctx-it",
                                    ),
                                ],
                            ),
                            html.Div(
                                className="topbar-right",
                                children=[
                                    html.Div(id="job-chip"),
                                    html.Button(
                                        [icon("refresh"), "Refresh"],
                                        id="refresh-btn",
                                        className="btn btn-ghost",
                                        title="Reload experiments, runs and artifacts",
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className="content",
                        children=dcc.Loading(
                            html.Div(id="page"),
                            type="dot",
                            delay_show=400,
                            overlay_style={"visibility": "visible", "opacity": 0.6},
                            parent_style={"minHeight": "100%"},
                        ),
                    ),
                ],
            ),
            html.Div(id="toast-host", className="toast-host"),
            # Pop-up for enlarged plots (filled by assets/studio_modal.js).
            html.Div(
                id="plot-modal",
                className="plot-modal",
                children=html.Div(
                    className="plot-modal-card",
                    children=[
                        html.Div(
                            [
                                html.Span(id="plot-modal-title"),
                                html.Span(
                                    "Scroll or drag to zoom · double-click to reset"
                                    " · Esc to close",
                                    className="plot-modal-hint",
                                ),
                                html.Button(
                                    icon("x"),
                                    id="plot-modal-close",
                                    className="icon-btn",
                                    title="Close",
                                ),
                            ],
                            className="plot-modal-head",
                        ),
                        html.Div(id="plot-modal-body"),
                    ],
                ),
            ),
        ],
    )


app.layout = layout

# Plot export: render the graph as on screen (card background, current size).
app.clientside_callback(
    """
    function(_clicks) {
        const cc = window.dash_clientside.callback_context;
        if (!cc.triggered.length || !cc.triggered[0].value) {
            return window.dash_clientside.no_update;
        }
        const id = JSON.parse(cc.triggered[0].prop_id.split(".")[0]);
        const holder = document.getElementById(id.graph);
        const gd = holder && holder.querySelector(".js-plotly-plot");
        if (!gd || !window.Plotly) { return window.dash_clientside.no_update; }
        const root = document.getElementById("app-root");
        const bg = getComputedStyle(root).getPropertyValue("--surface").trim() || "#ffffff";
        const width = gd.offsetWidth, height = gd.offsetHeight;
        const layout = Object.assign({}, gd.layout, {
            paper_bgcolor: bg, plot_bgcolor: bg, width: width, height: height
        });
        const stamp = new Date().toISOString().slice(0, 10);
        window.Plotly.toImage(
            {data: gd.data, layout: layout},
            {format: id.fmt, width: width, height: height, scale: id.fmt === "png" ? 3 : 1}
        ).then(function(url) {
            const a = document.createElement("a");
            a.href = url;
            a.download = "pfgs_" + id.name + "_" + stamp + "." + id.fmt;
            document.body.appendChild(a);
            a.click();
            a.remove();
        });
        return Date.now();
    }
    """,
    Output("plot-export-sink", "data"),
    Input({"type": "plot-export", "graph": ALL, "name": ALL, "fmt": ALL}, "n_clicks"),
    prevent_initial_call=True,
)


# ---------------------------------------------------------------------------
# Routing, theme, chrome
# ---------------------------------------------------------------------------
@app.callback(Output("page", "children"), Input("url", "pathname"))
def render_page(pathname):
    """Render the active page."""
    for path, _label, _icon, module, _sec in PAGES:
        if pathname == path:
            return module.layout()
    return overview.layout()


@app.callback(
    Output({"type": "nav-link", "page": ALL}, "className"),
    Input("url", "pathname"),
    State({"type": "nav-link", "page": ALL}, "id"),
)
def highlight_nav(pathname, ids):
    """Mark the active nav item."""
    return [
        "nav-link active" if i["page"] == (pathname or "/") else "nav-link" for i in ids
    ]


@app.callback(
    Output("theme", "data"),
    Input("theme-toggle", "n_clicks"),
    State("theme", "data"),
    prevent_initial_call=True,
)
def toggle_theme(_n, theme):
    """Light/dark switch."""
    return "light" if theme == "dark" else "dark"


@app.callback(
    Output("sidebar-collapsed", "data"),
    Input("collapse-toggle", "n_clicks"),
    State("sidebar-collapsed", "data"),
    prevent_initial_call=True,
)
def toggle_sidebar(_n, collapsed):
    """Collapse/expand sidebar."""
    return not collapsed


@app.callback(
    Output("app-root", "className"),
    Output("theme-toggle", "children"),
    Input("theme", "data"),
    Input("sidebar-collapsed", "data"),
)
def apply_chrome(theme, collapsed):
    """Apply theme and sidebar classes."""
    cls = "app"
    if theme == "dark":
        cls += " dark"
    if collapsed:
        cls += " collapsed"
    return cls, icon("sun" if theme == "dark" else "moon")


# ---------------------------------------------------------------------------
# Context selection (experiment › run › iteration)
# ---------------------------------------------------------------------------
def _fmt_time(ms: int) -> str:
    if not ms:
        return ""
    return dt.datetime.fromtimestamp(ms / 1000).strftime("%d %b %Y %H:%M")


def _store_option(uri: str) -> dict:
    path = uri[len("sqlite:///") :] if uri.startswith("sqlite:///") else ""
    if not path:
        return {"label": uri, "value": uri, "search": uri}
    p = Path(path)
    try:
        rel = str(p.parent.relative_to(Path.cwd()))
    except ValueError:
        rel = f"…/{p.parent.name}"
    name = "project root" if rel == "." else rel
    n = data.count_experiments_sqlite(p)
    return {
        "label": html.Div(
            [
                html.Span(name, style={"fontWeight": 600}),
                html.Span(
                    f"{n} experiments" if n is not None else "mlflow.db",
                    className="dd-sub",
                ),
            ],
            className="dd-opt",
            title=str(p),
        ),
        "value": uri,
        "search": name,
    }


@app.callback(
    Output("ctx-store", "options"),
    Output("ctx-store", "value"),
    Input("refresh-btn", "n_clicks"),
    Input("refresh-signal", "data"),
)
def load_stores(_n, _signal):
    """Offer every mlflow.db below the working directory plus the active store."""
    uris = ["sqlite:///" + str(p) for p in config.discover_stores()]
    if SETTINGS.tracking_uri not in uris:
        uris.insert(0, SETTINGS.tracking_uri)
    return [_store_option(u) for u in uris], SETTINGS.tracking_uri


@app.callback(
    Output("refresh-signal", "data", allow_duplicate=True),
    Input("ctx-store", "value"),
    State("refresh-signal", "data"),
    prevent_initial_call=True,
)
def switch_store(uri, signal):
    """Point the Studio at another MLflow store and reload everything."""
    if not uri or uri == SETTINGS.tracking_uri:
        return no_update
    SETTINGS.set_tracking_uri(uri, remember=True)
    data.clear_caches()
    return {"n": (signal or {}).get("n", 0) + 1, "reset": True}


@app.callback(
    Output("ctx-experiment", "options"),
    Output("ctx-experiment", "value"),
    Output("conn-dot", "className"),
    Output("conn-text", "children"),
    Input("refresh-btn", "n_clicks"),
    Input("refresh-signal", "data"),
    State("ctx", "data"),
    State("ctx-experiment", "value"),
)
def load_experiments(_n, signal, stored, current):
    """Populate experiments."""
    ok, _msg = data.tracking_ok()
    uri = SETTINGS.tracking_uri
    short = (
        uri.replace("sqlite:///", "").split("/")[-1]
        if uri.startswith("sqlite")
        else uri
    )
    if not ok:
        return [], None, "dot err", f"Offline · {short}"
    exps = data.list_experiments()
    options = [{"label": e["name"], "value": e["id"]} for e in exps]
    ids = [e["id"] for e in exps]
    if ctx.triggered_id == "refresh-signal" and (signal or {}).get("reset"):
        wanted = (signal or {}).get("experiment")
    else:
        wanted = (
            (signal or {}).get("experiment")
            or current
            or (stored or {}).get("experiment")
        )
    if wanted not in ids:
        non_default = [e["id"] for e in exps if e["name"] != "Default"]
        wanted = non_default[0] if non_default else (ids[0] if ids else None)
    return options, wanted, "dot ok", f"MLflow · {short}"


@app.callback(
    Output("ctx-run", "options"),
    Output("ctx-run", "value"),
    Input("ctx-experiment", "value"),
    Input("refresh-signal", "data"),
    State("ctx", "data"),
    State("ctx-run", "value"),
)
def load_runs(experiment_id, signal, stored, current):
    """Populate runs of the experiment."""
    runs = data.list_runs(experiment_id)
    options = []
    for r in runs:
        status = {"FINISHED": "", "RUNNING": " · running", "FAILED": " · failed"}.get(
            r.status, f" · {r.status.lower()}"
        )
        options.append(
            {
                "label": html.Div(
                    [
                        html.Span(r.name, style={"fontWeight": 600}),
                        html.Span(
                            f"{_fmt_time(r.start_time)}{status}", className="dd-sub"
                        ),
                    ],
                    className="dd-opt",
                ),
                "value": r.run_id,
                "search": r.name,
            }
        )
    ids = [r.run_id for r in runs]
    wanted = (signal or {}).get("run")
    if wanted not in ids:
        wanted = current if current in ids else (stored or {}).get("run")
    if wanted not in ids:
        with_iters = [r.run_id for r in runs if data.list_iterations(r.run_id)]
        wanted = with_iters[0] if with_iters else (ids[0] if ids else None)
    return options, wanted


@app.callback(
    Output("ctx-iteration", "options"),
    Output("ctx-iteration", "value"),
    Input("ctx-run", "value"),
    Input("refresh-signal", "data"),
    State("ctx", "data"),
    State("ctx-iteration", "value"),
)
def load_iterations(run_id, signal, stored, current):
    """Populate iterations of the run."""
    its = data.list_iterations(run_id) if run_id else []
    options = [{"label": f"Iteration {i}", "value": i} for i in its]
    if its:
        options[-1]["label"] = f"Iteration {its[-1]}  (latest)"
    wanted = (signal or {}).get("iteration")
    trig = ctx.triggered_id
    if wanted not in its:
        if trig == "ctx-run" and (stored or {}).get("run") != run_id:
            wanted = its[-1] if its else None
        else:
            wanted = current if current in its else (stored or {}).get("iteration")
    if wanted not in its:
        wanted = its[-1] if its else None
    return options, wanted


@app.callback(
    Output("ctx", "data"),
    Input("ctx-experiment", "value"),
    Input("ctx-run", "value"),
    Input("ctx-iteration", "value"),
    State("ctx", "data"),
)
def store_ctx(experiment_id, run_id, iteration, current):
    """Persist current context; pages listen to this store."""
    new = {"experiment": experiment_id, "run": run_id, "iteration": iteration}
    if (
        run_id
        and iteration is not None
        and iteration not in data.list_iterations(run_id)
    ):
        new["iteration"] = None
    if new == current:
        return no_update
    return new


# ---------------------------------------------------------------------------
# Global job indicator + toasts
# ---------------------------------------------------------------------------
@app.callback(
    Output("job-chip", "children"),
    Output({"type": "nav-badge", "page": ALL}, "children"),
    Output({"type": "nav-badge", "page": ALL}, "className"),
    Output("job-poll", "interval"),
    Input("job-poll", "n_intervals"),
    Input("selection", "data"),
    Input("ctx", "data"),
    State({"type": "nav-badge", "page": ALL}, "id"),
)
def job_indicator(_n, selection, context, ids):
    """Show running job + selection counts in the chrome."""
    job = JOBS.active()
    chip = None
    if job is not None:
        chip = dcc.Link(
            html.Span(
                [html.Span(className="dot run"), f"{job.stage} · {job.progress:.0f}%"],
                className="badge badge-warning",
                style={"height": "28px", "padding": "0 10px", "gap": "8px"},
            ),
            href="/run",
            style={"textDecoration": "none"},
        )
    key = f"{(context or {}).get('run')}:{(context or {}).get('iteration')}"
    n_sel = len((selection or {}).get(key, []))
    texts, classes = [], []
    for i in ids:
        if i["page"] == "/pareto":
            texts.append(str(n_sel) if n_sel else "")
            classes.append("nav-badge")
        elif i["page"] == "/run":
            texts.append("live" if job else "")
            classes.append("nav-badge live" if job else "nav-badge")
        else:
            texts.append("")
            classes.append("nav-badge")
    interval = 1000 if job else 4000
    return chip, texts, classes, interval


@app.callback(
    Output("toast-host", "children"),
    Input("toast", "data"),
    State("toast-host", "children"),
    prevent_initial_call=True,
)
def show_toast(toast, current):
    """Render the newest toast (they fade out via CSS)."""
    if not toast:
        return no_update
    item = html.Div(
        [
            html.Div(toast.get("title", ""), className="toast-title"),
            html.Div(toast.get("body", ""), className="toast-body"),
        ],
        className=f"toast {toast.get('tone', '')}",
        key=str(toast.get("id", time.time())),
    )
    del current
    return [item]
