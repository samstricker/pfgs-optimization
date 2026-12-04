"""In-silico labs: run recipes on a simulator instead of in the lab.

Two families of models are offered:

* **Digital Biolab** (``dbiolab`` 0.1.0): a mechanistic CHO fed-batch
  simulator. A model is a base recipe (by default the one of the paper's
  research benchmarks) run with a chosen cell line, reactor and noise level.
  Cell lines, reactors, recipes and noise levels are dbiolab JSON files found
  in the bundled ``dbiolab_library`` folder, in
  ``research/.local/dbiolab_defaults`` and in any folder listed in the
  ``DBIOLAB_LIBRARY`` environment variable (``os.pathsep``-separated).
* **Himmelblau–Butterot**: the analytical 2-D benchmark of the paper
  (two inputs only, no extra dependency).

Recipes come in as a DataFrame with one column per input variable; outputs are
returned as extra columns. Also provides Latin-hypercube designs over an
investigation space for initial campaigns.
"""

from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DBIOLAB_OUTPUTS = {
    "product_concentration": "c_product",
    "aggregate_concentration": "c_aggregates",
    "purity": "purity",
    "viable_cell_density": "x_viable",
    "lactate_concentration": "c_lac",
    "ammonia_concentration": "c_ammonia",
    "glucose_concentration": "c_glc",
    "glutamine_concentration": "c_gln",
}
HB_OUTPUTS = ["product_concentration", "side_product_concentration"]

INPUT_HELP = (
    "temperature, ph_value, initial_glc, initial_gln, "
    "feed_<n>_glc / feed_<n>_gln (one feed) or feed_glc / feed_gln (all feeds)"
)

BUNDLED_LIBRARY = Path(__file__).parent / "dbiolab_library"
RESEARCH_LIBRARY = (
    Path(__file__).parents[3] / "research" / ".local" / "dbiolab_defaults"
)
DEFAULT_RECIPE = "recipe_paper"
LIBRARY_KINDS = ("recipes", "celltypes", "reactors", "noise")


class SimulationError(ValueError):
    """The recipes cannot be run on the chosen model."""


# --- Model catalogue -------------------------------------------------------
def dbiolab_available() -> bool:
    """Whether the dbiolab package can be imported."""
    try:
        import dbiolab  # pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
        return False
    return True


def library_dirs() -> list[Path]:
    """Folders searched for dbiolab JSON files, in priority order."""
    extra = [
        Path(p).expanduser()
        for p in os.environ.get("DBIOLAB_LIBRARY", "").split(os.pathsep)
        if p
    ]
    return [BUNDLED_LIBRARY, RESEARCH_LIBRARY, *extra]


def _kind(data: dict) -> Optional[str]:
    """Which dbiolab object a JSON file holds, judged by its keys."""
    if "feeding_strategy" in data and "celltype" in data:
        return "recipes"
    if "mu_max" in data:
        return "celltypes"
    if "scale_factor" in data and "volume" in data:
        return "reactors"
    if any(k.startswith("process_noise_") for k in data):
        return "noise"
    return None


@lru_cache(maxsize=1)
def _library() -> dict[str, dict[str, Path]]:
    """dbiolab JSON files that load with the installed dbiolab, by kind.

    The first file with a given name wins, and files with identical content
    to an earlier one are skipped.
    """
    out: dict[str, dict[str, Path]] = {k: {} for k in LIBRARY_KINDS}
    if not dbiolab_available():
        return out
    seen: set[str] = set()
    for folder in library_dirs():
        for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
            try:
                text = path.read_text(encoding="utf-8")
                kind = _kind(json.loads(text))
            except (OSError, ValueError):
                continue
            key = json.dumps(json.loads(text), sort_keys=True)
            if kind is None or key in seen or path.stem in out[kind]:
                continue
            if _loads(kind, path):
                seen.add(key)
                out[kind][path.stem] = path
    return out


def _loads(kind: str, path: Path):
    """The dbiolab object in ``path``, or None if this dbiolab cannot read it."""
    # pylint: disable=import-outside-toplevel
    from dbiolab.mammalian_cellculture_simulation import (
        CellType,
        MammalianRecipe,
        NoiseParameters,
        ReactorType,
    )

    cls = {
        "recipes": MammalianRecipe,
        "celltypes": CellType,
        "reactors": ReactorType,
        "noise": NoiseParameters,
    }[kind]
    try:
        return cls.from_json(str(path))
    except Exception:  # pylint: disable=broad-except
        return None


def _get(kind: str, name: Optional[str]):
    lib = _library()[kind]
    if name not in lib:
        known = ", ".join(lib) or "none found"
        raise SimulationError(f"Unknown {kind[:-1]} {name!r} (available: {known}).")
    return _loads(kind, lib[name])


def celltype_options() -> list[dict]:
    """Dropdown options for the cell line."""
    return [{"label": k, "value": k} for k in _library()["celltypes"]]


def reactor_options() -> list[dict]:
    """Dropdown options for the reactor, with its working volume."""
    opts = []
    for name, path in _library()["reactors"].items():
        try:
            vol = json.loads(path.read_text(encoding="utf-8"))["volume"]
            label = f"{name} · volume {vol:g}"
        except (OSError, ValueError, KeyError, TypeError):
            label = name
        opts.append({"label": label, "value": name})
    return opts


def noise_options() -> list[dict]:
    """Noise levels: none, or any noise-parameter file in the library."""
    opts = [{"label": "None", "value": "none"}]
    for name in _library()["noise"]:
        label = "Realistic" if name == "noise_typical" else name.replace("_", " ")
        opts.append({"label": label, "value": name})
    return opts


def model_options() -> list[dict]:
    """Families of in-silico models."""
    usable = dbiolab_available() and bool(_library()["recipes"])
    return [
        {
            "label": "Digital Biolab 0.1.0 (CHO fed-batch)",
            "value": "dbiolab",
            "disabled": not usable,
        },
        {"label": "Himmelblau–Butterot (2-D benchmark)", "value": "himmelblau"},
    ]


def default_model() -> dict:
    """Default model spec: the research benchmark set-up."""
    lib = _library()
    if not (dbiolab_available() and lib["recipes"] and lib["reactors"]):
        return {"model": "himmelblau", "seed": 11}
    recipe = (
        DEFAULT_RECIPE
        if DEFAULT_RECIPE in lib["recipes"]
        else next(iter(lib["recipes"]))
    )
    cell = _loads("recipes", lib["recipes"][recipe]).celltype.name
    return {
        "model": "dbiolab",
        "recipe": recipe,
        "celltype": (
            cell if cell in lib["celltypes"] else next(iter(lib["celltypes"]), None)
        ),
        "reactor": (
            "MTP_1" if "MTP_1" in lib["reactors"] else next(iter(lib["reactors"]))
        ),
        "noise": "none",
        "seed": 11,
    }


def describe(spec: dict) -> str:
    """Short human-readable model name."""
    if spec.get("model") == "himmelblau":
        return "Himmelblau–Butterot"
    noise = (
        "noise-free"
        if spec.get("noise", "none") == "none"
        else f"noise: {spec['noise']}"
    )
    return f"dbiolab · {spec.get('celltype')} in {spec.get('reactor')} ({noise})"


def outputs(spec: dict) -> list[str]:
    """Outputs the model can produce."""
    if spec.get("model") == "himmelblau":
        return list(HB_OUTPUTS)
    return list(DBIOLAB_OUTPUTS)


# --- Simulation ------------------------------------------------------------
def simulate(
    spec: dict,
    recipes: pd.DataFrame,
    space: dict,
    wanted: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Run ``recipes`` (one column per input) and return the outputs.

    Parameters
    ----------
    spec : dict
        Model spec (``model``, ``recipe``, ``celltype``, ``reactor``,
        ``noise``, ``seed``).
    recipes : DataFrame
        Input columns as in the investigation space.
    space : dict
        Investigation space (``{"variables": [{name, min, max}, ...]}``).
    wanted : list of str, optional
        Outputs to return (default: all the model offers).

    Returns
    -------
    DataFrame
        One row per recipe, one column per output, same index as ``recipes``.
    """
    xs = [v["name"] for v in space.get("variables", [])]
    cats = [v["name"] for v in space.get("variables", []) if v.get("categories")]
    if cats:
        raise SimulationError(
            f"The in-silico models only take numeric inputs; {cats} are categorical."
        )
    missing = [x for x in xs if x not in recipes.columns]
    if missing:
        raise SimulationError(f"Recipes are missing input columns: {missing}")
    x = recipes[xs].astype(float)
    if x.isna().any().any():
        raise SimulationError("Every recipe needs a value for every input.")
    available = outputs(spec)
    wanted = [w for w in (wanted or available) if w in available] or available
    if spec.get("model") == "himmelblau":
        out = _himmelblau(x, space)
    elif spec.get("model") == "dbiolab":
        out = _dbiolab(spec, x, wanted)
    else:
        raise SimulationError(f"Unknown in-silico model {spec.get('model')!r}")
    return out[wanted].set_index(recipes.index)


def _himmelblau(x: pd.DataFrame, space: dict) -> pd.DataFrame:
    """Himmelblau (product) and Butterot (side product) on [0, 1]-scaled inputs."""
    if x.shape[1] != 2:
        raise SimulationError(
            "The Himmelblau–Butterot benchmark needs exactly two inputs"
            f" (this space has {x.shape[1]})."
        )
    lo = np.array([v["min"] for v in space["variables"]], dtype=float)
    hi = np.array([v["max"] for v in space["variables"]], dtype=float)
    z = (x.to_numpy() - lo) / np.where(hi > lo, hi - lo, 1.0)
    x1, x2 = z[:, 0] * 11.0 - 5.5, z[:, 1] * 11.0 - 5.5
    hb = np.exp(
        8 - 0.01 * ((x1**2 + x2 - 11) ** 2 + (x1 + x2**2 - 7) ** 2 + x1 - 2 * x2)
    )
    # Same mapping as research/helpers/problems/hb_butterot_simulator.py
    bt = np.sin(x1 + x2) + 0.4 * (x1 - x2) ** 2 - 1.5 * x1 + 2.5 * x2 + 9.0
    bt = ((bt / 79.4) + 1.0) * 1720
    return pd.DataFrame({HB_OUTPUTS[0]: hb, HB_OUTPUTS[1]: bt})


def base_recipe(spec: dict):
    """Reactor and recipe every in-silico experiment of ``spec`` starts from."""
    # pylint: disable=import-outside-toplevel
    from dbiolab.mammalian_cellculture_simulation import NoiseParameters

    recipe = _get("recipes", spec.get("recipe") or DEFAULT_RECIPE)
    reactor = _get("reactors", spec.get("reactor"))
    if spec.get("celltype"):
        recipe.celltype = _get("celltypes", spec["celltype"])
    noise = spec.get("noise") or "none"
    recipe.noise_parameters = (
        NoiseParameters() if noise == "none" else _get("noise", noise)
    )
    return reactor, recipe


_FEED_RE = re.compile(r"^feed_(?:(\d+)_)?(?:c_)?(glc|gln)$")
_INIT_RE = re.compile(r"^init(?:ial)?_(?:c_)?(glc|gln)$")


def _apply(recipe, name: str, value: float) -> None:
    """Set one investigation-space variable on a recipe.

    Same names as ``research/helpers/problems/digital_biolab_simulator.py``,
    plus ``feed_glc`` / ``feed_gln`` for every feed at once.
    """
    key = name.lower()
    init, feed = _INIT_RE.match(key), _FEED_RE.match(key)
    if key == "temperature":
        recipe.temperature = value
    elif key == "ph_value":
        recipe.ph_value = value
    elif init:
        setattr(recipe.initial_conditions, f"c_{init[1]}", value)
    elif feed:
        num, species = feed.groups()
        feeds = recipe.feeding_strategy
        targets = feeds if num is None else feeds[int(num) - 1 : int(num)]
        if not targets:
            raise SimulationError(
                f"{name}: the base recipe has only {len(feeds)} feeds."
            )
        for event in targets:
            setattr(event.feed_concentrations, f"c_{species}", value)
    else:
        raise SimulationError(
            f"Input '{name}' is not a Digital Biolab recipe parameter."
            f" Supported: {INPUT_HELP}."
        )


def _dbiolab(spec: dict, x: pd.DataFrame, wanted: list[str]) -> pd.DataFrame:
    # pylint: disable=import-outside-toplevel
    if not dbiolab_available():
        raise SimulationError(
            "dbiolab is not installed — `uv sync --group research` installs it."
        )
    from dbiolab.mammalian_cellculture_simulation import MammalianCellcultureReactor
    from dbiolab.mammalian_cellculture_simulation.data_models import (
        MammalianDataset,
    )

    reactor, base = base_recipe(spec)
    recipes = []
    for i, (_, row) in enumerate(x.iterrows()):
        recipe = copy.deepcopy(base)
        recipe.name = f"recipe_{i + 1}"
        for name, value in row.items():
            _apply(recipe, str(name), float(value))
        recipes.append(recipe)
    seed = spec.get("seed")
    result = MammalianCellcultureReactor(reactor_type=reactor).run_dataset(
        MammalianDataset(recipes),
        seed=None if seed is None or seed == "" else int(seed),
    )
    return pd.DataFrame(
        {
            name: [float(getattr(r, DBIOLAB_OUTPUTS[name])[-1]) for r in result.data]
            for name in wanted
        }
    )


# --- Designs ----------------------------------------------------------------
def lhs_design(space: dict, n_samples: int, seed: int = 11) -> pd.DataFrame:
    """Latin-hypercube design (maximin-optimised) over the investigation space.

    Values are snapped to each variable's ``discretization`` when given;
    discrete and categorical variables get their listed values / labels,
    evenly represented.
    """
    from scipy.stats import qmc  # pylint: disable=import-outside-toplevel

    variables = space.get("variables", [])
    if not variables:
        raise SimulationError("The investigation space has no variables.")
    if n_samples < 1:
        raise SimulationError("The design needs at least one sample.")
    sampler = qmc.LatinHypercube(
        d=len(variables), seed=int(seed), optimization="random-cd"
    )
    unit = sampler.random(int(n_samples))
    lo = np.array([v["min"] for v in variables], dtype=float)
    hi = np.array([v["max"] for v in variables], dtype=float)
    pts = qmc.scale(unit, lo, hi) if np.all(hi > lo) else lo + unit * (hi - lo)
    df = pd.DataFrame(pts, columns=[v["name"] for v in variables])
    for i, v in enumerate(variables):
        levels = v.get("categories") or v.get("values")
        if levels:
            # Equal-width bins of the LHS column: every level gets an even share.
            idx = np.minimum((unit[:, i] * len(levels)).astype(int), len(levels) - 1)
            df[v["name"]] = [levels[j] for j in idx]
            continue
        step = v.get("discretization")
        if step:
            snapped = np.round((df[v["name"]] - v["min"]) / step) * step + v["min"]
            df[v["name"]] = snapped.clip(v["min"], v["max"]).round(10)
    return df
