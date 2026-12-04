"""Pure analysis helpers (no Dash, no MLflow)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

OBJ_RE = re.compile(r"^obj:(min|max)\((?:(μ|σ|P|R|EI)\()?(.+?)\)?\)$")

KIND_NAMES = {
    "μ": "Mean",
    "σ": "Uncertainty",
    "P": "P(feasible)",
    "R": "Robust",
    "EI": "Exp. improvement",
    None: "Value",
}


@dataclass(frozen=True)
class Objective:
    """A parsed ``obj:...`` column of a Pareto front."""

    column: str
    direction: str  # "min" | "max"
    kind: Optional[str]  # μ, σ, P, R, EI or None
    var: str

    @property
    def minimize(self) -> bool:
        """True if smaller is better."""
        return self.direction == "min"

    @property
    def label(self) -> str:
        """Short human label."""
        sym = f"{self.kind}({self.var})" if self.kind else self.var
        arrow = "↓" if self.minimize else "↑"
        return f"{sym} {arrow}"

    @property
    def long_label(self) -> str:
        """Descriptive label."""
        return f"{KIND_NAMES.get(self.kind, self.kind)} · {self.var} ({self.direction})"


def parse_objective(column: str) -> Optional[Objective]:
    """Parse an objective column name, e.g. ``obj:max(μ(yield))``."""
    match = OBJ_RE.match(column)
    if not match:
        return None
    direction, kind, var = match.groups()
    return Objective(column=column, direction=direction, kind=kind, var=var)


def objectives(df: Optional[pd.DataFrame]) -> list[Objective]:
    """All objectives in a Pareto front frame."""
    if df is None:
        return []
    out = []
    for col in df.columns:
        obj = parse_objective(col)
        if obj is not None:
            out.append(obj)
    return out


def objective_lookup(df: Optional[pd.DataFrame]) -> dict[str, Objective]:
    """Map column -> Objective."""
    return {o.column: o for o in objectives(df)}


def pretty(col: str) -> str:
    """Pretty label for any column."""
    obj = parse_objective(col)
    return obj.label if obj else col


def apply_requirements(
    df: pd.DataFrame, requirements: Optional[dict[str, list]]
) -> pd.Series:
    """Boolean mask of rows satisfying every [lo, hi] requirement."""
    mask = pd.Series(True, index=df.index)
    for col, bounds in (requirements or {}).items():
        if col not in df.columns or not bounds:
            continue
        lo, hi = bounds
        if lo is not None:
            mask &= df[col] >= lo - 1e-12
        if hi is not None:
            mask &= df[col] <= hi + 1e-12
    return mask


def to_minimization(df: pd.DataFrame, objs: list[Objective]) -> np.ndarray:
    """Objective matrix with every column oriented for minimization."""
    mat = df[[o.column for o in objs]].to_numpy(dtype=float)
    for i, obj in enumerate(objs):
        if not obj.minimize:
            mat[:, i] = -mat[:, i]
    return mat


def non_dominated_mask(points: np.ndarray) -> np.ndarray:
    """Mask of non-dominated rows (minimization)."""
    n = len(points)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        dominated = np.all(points <= points[i], axis=1) & np.any(
            points < points[i], axis=1
        )
        if dominated.any():
            mask[i] = False
    return mask


def staircase_2d(
    df: pd.DataFrame, x: Objective, y: Objective
) -> tuple[np.ndarray, np.ndarray]:
    """Attainment staircase of the 2-D non-dominated subset in natural units."""
    pts = to_minimization(df, [x, y])
    pts = pts[~np.isnan(pts).any(axis=1)]
    if len(pts) == 0:
        return np.array([]), np.array([])
    nd = pts[non_dominated_mask(pts)]
    nd = nd[np.argsort(nd[:, 0])]
    xs, ys = [], []
    for i, (px, py) in enumerate(nd):
        if i > 0:
            xs.append(px)
            ys.append(nd[i - 1][1])
        xs.append(px)
        ys.append(py)
    xs_arr, ys_arr = np.array(xs), np.array(ys)
    if not x.minimize:
        xs_arr = -xs_arr
    if not y.minimize:
        ys_arr = -ys_arr
    return xs_arr, ys_arr


def common_bounds(frames: list[pd.DataFrame], objs: list[Objective]) -> np.ndarray:
    """(2, n_obj) min/max over all frames in minimization space."""
    mats = [to_minimization(f, objs) for f in frames if f is not None and len(f)]
    stacked = np.vstack(mats)
    return np.vstack([np.nanmin(stacked, axis=0), np.nanmax(stacked, axis=0)])


def hypervolume(
    df: pd.DataFrame, objs: list[Objective], bounds: np.ndarray, ref: float = 1.1
) -> float:
    """Normalized hypervolume of a front w.r.t. shared bounds (bigger is better)."""
    from pymoo.indicators.hv import HV  # pylint: disable=import-outside-toplevel

    if df is None or len(df) == 0 or not objs:
        return float("nan")
    pts = to_minimization(df, objs)
    pts = pts[~np.isnan(pts).any(axis=1)]
    span = bounds[1] - bounds[0]
    span[span == 0] = 1.0
    norm = (pts - bounds[0]) / span
    norm = norm[non_dominated_mask(norm)]
    ind = HV(ref_point=np.full(len(objs), ref))
    return float(ind(norm))


def front_summary(df: pd.DataFrame, objs: list[Objective]) -> pd.DataFrame:
    """Per-objective best/median/worst table."""
    rows = []
    for obj in objs:
        s = df[obj.column].dropna()
        if s.empty:
            continue
        best = s.min() if obj.minimize else s.max()
        worst = s.max() if obj.minimize else s.min()
        rows.append(
            {
                "objective": obj.label,
                "best": best,
                "median": s.median(),
                "worst": worst,
            }
        )
    return pd.DataFrame(rows)


def experiment_provenance(
    frames: dict[int, pd.DataFrame], x_cols: list[str]
) -> pd.Series:
    """For the latest iteration's experiments, the iteration where each row first appeared."""
    if not frames:
        return pd.Series(dtype=int)
    its = sorted(frames)
    latest = frames[its[-1]]
    origin = pd.Series(its[-1], index=latest.index, dtype=int)
    seen: set[tuple] = set()
    first_seen: dict[tuple, int] = {}
    for it in its:
        df = frames[it]
        if df is None or not set(x_cols) <= set(df.columns):
            continue
        for key in map(tuple, np.round(df[x_cols].to_numpy(dtype=float), 9)):
            if key not in seen:
                seen.add(key)
                first_seen[key] = it
    if set(x_cols) <= set(latest.columns):
        keys = list(map(tuple, np.round(latest[x_cols].to_numpy(dtype=float), 9)))
        origin = pd.Series(
            [first_seen.get(k, its[-1]) for k in keys], index=latest.index
        )
    # Iteration_k experiments are the data *available* at k; rows first seen at k>first
    # were measured after iteration k-1.
    return origin


def best_observed(exp: pd.DataFrame, problem: Optional[dict]) -> list[dict]:
    """Best measured value for every 'objective' axis of the problem."""
    out: list[dict] = []
    if exp is None or not problem:
        return out
    for axis in problem.get("problem", []):
        if axis.get("optimization_type") != "objective":
            continue
        var = axis["var_name"]
        if var not in exp.columns:
            continue
        s = exp[var].dropna()
        if s.empty:
            continue
        best = s.min() if axis.get("minimize") else s.max()
        out.append(
            {"var": var, "minimize": bool(axis.get("minimize")), "best": float(best)}
        )
    return out


def constraint_satisfaction(exp: pd.DataFrame, problem: Optional[dict]) -> list[dict]:
    """Fraction of experiments that satisfy each constraint axis."""
    out: list[dict] = []
    if exp is None or not problem:
        return out
    for axis in problem.get("problem", []):
        if axis.get("optimization_type") != "constraint":
            continue
        var = axis["var_name"]
        if var not in exp.columns:
            continue
        s = exp[var]
        ok = pd.Series(True, index=s.index)
        if axis.get("lower_bound") is not None:
            ok &= s >= axis["lower_bound"]
        if axis.get("upper_bound") is not None:
            ok &= s <= axis["upper_bound"]
        out.append(
            {
                "var": var,
                "lower": axis.get("lower_bound"),
                "upper": axis.get("upper_bound"),
                "n_ok": int(ok.sum()),
                "n": int(len(s)),
            }
        )
    return out


def fmt(value, digits: int = 4) -> str:
    """Compact number formatting."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(v):
        return "—"
    if v != 0 and (abs(v) >= 1e5 or abs(v) < 1e-3):
        return f"{v:.{max(digits - 1, 1)}e}"
    return f"{v:.{digits}g}"
