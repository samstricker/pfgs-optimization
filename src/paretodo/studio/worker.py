"""Background worker that computes one PFGS iteration.

Launched by the Studio as a subprocess::

    python -m paretodo.studio.worker --spec path/to/spec.json

The spec contains everything needed: tracking URI, target run (or a new
experiment name), the iteration number, the experiment data, investigation
space, optimization problem and NSGA-II settings. Progress is reported as
``[STAGE] <name>`` / ``[PROGRESS] <0-100>`` lines on stdout.

It mirrors ``research/scripts/run_one_iteration_with_data.py`` but can append
an iteration to an existing run so the whole campaign lives in one place.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging as log
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd


def stage(name: str, progress: int) -> None:
    """Emit a machine-readable stage marker."""
    print(f"[STAGE] {name}", flush=True)
    print(f"[PROGRESS] {progress}", flush=True)


def manufacturing_problem(problem):
    """Exploitation variant: every uncertainty (σ) axis is minimised."""
    mfg = copy.deepcopy(problem)
    for axis in mfg.problem:
        if axis.optimization_type == "standard_deviation":
            axis.set_minimize(True)
    return mfg


def _log_params(mlf, params: dict) -> None:
    """Log parameters; a recompute with other settings must not abort the job."""
    try:
        mlf.log_params(params)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"  (parameters not re-logged: {str(exc).splitlines()[0][:120]})")


# Campaign folder that receives a copy of every logged table (or None).
_MIRROR: dict[str, Path | None] = {"dir": None}


def _log_df(mlf, df, name: str, folder: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        if hasattr(df, "write_csv"):
            df.write_csv(path)
        else:
            df.to_csv(path, index=False)
        mlf.log_artifact(str(path), artifact_path=folder)
        mirror = _MIRROR["dir"]
        if mirror is not None:
            (mirror / folder).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, mirror / folder / name)


def _encode_inputs(exp_df, space) -> np.ndarray:
    """Input matrix of the experiments; category labels become integer codes."""
    try:
        return np.column_stack(
            [var.encode(exp_df[var.name].to_numpy()) for var in space.variables]
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _decode_inputs(df, space):
    """Replace the integer codes of categorical inputs by their labels."""
    cats = [v for v in space.variables if v.is_categorical and v.name in df.columns]
    if not cats:
        return df
    if hasattr(df, "with_columns"):  # polars
        import polars as pl  # pylint: disable=import-outside-toplevel

        return df.with_columns(
            [pl.Series(v.name, v.decode(df[v.name].to_numpy()).tolist()) for v in cats]
        )
    out = df.copy()
    for v in cats:
        out[v.name] = v.decode(out[v.name].to_numpy())
    return out


def run(
    spec: dict,
) -> None:  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    """Execute an iteration according to ``spec``."""
    stage("Loading libraries", 2)
    # Heavy imports are deferred so the stage marker shows immediately.
    import mlflow as mlf  # pylint: disable=import-outside-toplevel

    from paretodo import (  # pylint: disable=import-outside-toplevel
        InvestigationSpace,
        OptimizationProblem,
    )

    try:
        from helpers.botorch_gp import (  # pylint: disable=import-outside-toplevel
            BoTorchGP,
        )
        from helpers.data.dataset import (  # pylint: disable=import-outside-toplevel
            Dataset,
        )
        from helpers.sampling.sampling_pfgs import (  # pylint: disable=import-outside-toplevel
            sample_pfgs,
        )
    except ImportError as exc:
        raise SystemExit(
            "The research dependencies are missing. Install them with "
            "`uv sync --group research`.\n" + str(exc)
        ) from exc

    iteration = int(spec["iteration"])
    folder = f"Iteration_{iteration:03d}"
    campaign_dir = spec.get("campaign_dir")
    _MIRROR["dir"] = Path(campaign_dir).expanduser() if campaign_dir else None
    fronts = spec.get("fronts") or ["pfgs"]
    with_mesh = bool(spec.get("meshgrid", False))

    stage("Preparing campaign", 6)
    investigation_space = InvestigationSpace.from_json(
        Path(spec["investigation_space"])
    )
    optimization_problem = OptimizationProblem.from_json(
        Path(spec["optimization_problem"])
    )
    exp_df = pd.read_csv(spec["experiments_csv"])
    x_labels = investigation_space.labels
    if spec.get("simulate"):
        exp_df = _simulate_design(spec, exp_df, optimization_problem)
    bookkeeping = {"RecipeID", "added_in_iteration"}
    y_labels = [c for c in exp_df.columns if c not in x_labels and c not in bookkeeping]
    missing = [x for x in x_labels if x not in exp_df.columns]
    if missing:
        raise SystemExit(f"Experiments are missing input columns: {missing}")
    for axis in optimization_problem.problem:
        if axis.var_name not in y_labels:
            raise SystemExit(
                (
                    f"Output '{axis.var_name}' of the optimization"
                    " problem is missing in the experiments."
                )
            )
    exp_df = exp_df[x_labels + y_labels].dropna()
    if len(exp_df) < 2:
        raise SystemExit(
            "At least two complete experiments are needed to train the model."
        )
    print(
        f"{len(exp_df)} experiments · inputs {x_labels} · outputs {y_labels}",
        flush=True,
    )

    mlf.set_tracking_uri(spec["tracking_uri"])
    if spec.get("run_id"):
        active = mlf.start_run(run_id=spec["run_id"])
        print(f"Appending {folder} to run {spec['run_id']}", flush=True)
    else:
        artifacts = spec.get("artifact_location")
        if artifacts and mlf.get_experiment_by_name(spec["experiment_name"]) is None:
            # artifacts next to the campaign's mlflow.db (not ./mlruns of the cwd)
            mlf.create_experiment(
                spec["experiment_name"], artifact_location=Path(artifacts).as_uri()
            )
        mlf.set_experiment(spec["experiment_name"])
        run_name = spec.get("run_name") or (
            f"Run_at_{dt.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        )
        active = mlf.start_run(run_name=run_name)
        print(f"Created run {run_name} ({active.info.run_id})", flush=True)
        mlf.set_tag("Algorithm", "pfgs")
        mlf.set_tag("Problem", "dataset")
        mlf.set_tag("created_by", "pfgs-studio")
    if campaign_dir:
        mlf.set_tag("campaign_dir", str(_MIRROR["dir"]))
    print(f"[RUN_ID] {active.info.run_id}", flush=True)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            inv_path = Path(tmp) / "investigation_space.json"
            investigation_space.to_json(file_path=inv_path)
            mlf.log_artifact(str(inv_path), artifact_path="general")
            prob_path = Path(tmp) / "optimization_problem.json"
            optimization_problem.to_json(file_path=prob_path)
            mlf.log_artifact(str(prob_path), artifact_path="general")
            if spec.get("simulate"):
                model_path = Path(tmp) / "insilico_model.json"
                model_path.write_text(json.dumps(spec["simulate"], indent=2))
                mlf.log_artifact(str(model_path), artifact_path="general")
            if "manufacturing" in fronts:
                mfg_path = Path(tmp) / "manufacturing_optimization_problem.json"
                manufacturing_problem(optimization_problem).to_json(file_path=mfg_path)
                mlf.log_artifact(str(mfg_path), artifact_path="general")

        _log_df(mlf, exp_df, "experiments.csv", folder)
        mlf.log_metric("n_experiments", len(exp_df), step=iteration)
        for axis in optimization_problem.problem:
            if axis.optimization_type == "objective":
                series = exp_df[axis.var_name]
                best = series.min() if axis.minimize else series.max()
                mlf.log_metric(f"best_{axis.var_name}", float(best), step=iteration)

        nsga = spec["nsga2_config"]
        prefix = f"it{iteration}_" + ("mfg_" if fronts == ["manufacturing"] else "")
        _log_params(
            mlf,
            {
                f"{prefix}{k}": v
                for k, v in {
                    **nsga,
                    "meshgrid_points_per_dim": spec["meshgrid_points_per_dim"],
                }.items()
            },
        )

        stage("Training Gaussian-process surrogate", 15)
        t0 = time.time()
        dataset = Dataset(
            dataset_type="experiments",
            x_labels=list(x_labels),
            x_data=_encode_inputs(exp_df, investigation_space),
            y_labels=list(y_labels),
            y_data=exp_df[y_labels].to_numpy(dtype=float),
        )
        for var in investigation_space.variables:
            dataset.add_normalization_params(var.name, var.min, var.max)
        model = BoTorchGP(cat_dims=investigation_space.categorical_dims)
        model.train(dataset=dataset)
        print(f"  trained {len(y_labels)} GP(s) in {time.time() - t0:.1f}s", flush=True)

        if with_mesh:
            stage("Predicting surrogate landscape", 30)
            _log_meshgrid(mlf, spec, investigation_space, dataset, model, folder)

        spans = {
            ("pfgs",): {"pfgs": (40, 95)},
            ("manufacturing",): {"manufacturing": (40, 95)},
        }.get(tuple(fronts), {"pfgs": (40, 67), "manufacturing": (67, 95)})
        if "pfgs" in fronts:
            lo, hi = spans["pfgs"]
            stage("Running NSGA-II to build the Pareto front", lo)
            print(f"[SPAN] {lo} {hi}", flush=True)
            t0 = time.time()
            pareto_df, convergence_df = sample_pfgs(
                nsga2_config=nsga,
                investigation_space=investigation_space,
                model_dataset=dataset,
                model=model,
                optimization_problem=optimization_problem,
                problem_type="dataset",
            )
            print(
                f"  Pareto front with {len(pareto_df)} recipes"
                f" in {time.time() - t0:.1f}s",
                flush=True,
            )
            _log_df(
                mlf,
                _decode_inputs(pareto_df, investigation_space),
                "pareto_front_predictions.csv",
                folder,
            )
            _log_df(mlf, convergence_df, "pareto_front_convergence.csv", folder)
            mlf.log_metric("n_pareto_points", len(pareto_df), step=iteration)
        if "manufacturing" in fronts:
            lo, hi = spans["manufacturing"]
            stage("Running NSGA-II for the manufacturing front (min σ)", lo)
            print(f"[SPAN] {lo} {hi}", flush=True)
            t0 = time.time()
            mfg_df, mfg_conv = sample_pfgs(
                nsga2_config=nsga,
                investigation_space=investigation_space,
                model_dataset=dataset,
                model=model,
                optimization_problem=manufacturing_problem(optimization_problem),
                problem_type="dataset",
            )
            print(
                f"  manufacturing front with {len(mfg_df)} recipes"
                f" in {time.time() - t0:.1f}s",
                flush=True,
            )
            _log_df(
                mlf,
                _decode_inputs(mfg_df, investigation_space),
                "manufacturing_front_predictions.csv",
                folder,
            )
            _log_df(mlf, mfg_conv, "manufacturing_front_convergence.csv", folder)
            mlf.log_metric("n_manufacturing_points", len(mfg_df), step=iteration)

        stage("Logging results", 96)
        mlf.set_tag("iteration", str(iteration))
        mlf.set_tag(
            "last_studio_update", dt.datetime.now().isoformat(timespec="seconds")
        )
    finally:
        mlf.end_run()
    stage("Done", 100)


def _simulate_design(spec, exp_df, optimization_problem):
    """Fill the outputs of the design by running it on the in-silico lab."""
    from paretodo.studio import insilico  # pylint: disable=import-outside-toplevel

    model = spec["simulate"]
    space = json.loads(Path(spec["investigation_space"]).read_text(encoding="utf-8"))
    xs = [v["name"] for v in space["variables"]]
    wanted = list(dict.fromkeys(a.var_name for a in optimization_problem.problem))
    stage(f"Running {len(exp_df)} in-silico experiments", 8)
    print(f"  model: {insilico.describe(model)}", flush=True)
    t0 = time.time()
    try:
        out = insilico.simulate(model, exp_df, space, wanted)
    except insilico.SimulationError as exc:
        raise SystemExit(str(exc)) from exc
    missing = [w for w in wanted if w not in out.columns]
    if missing:
        raise SystemExit(
            f"The in-silico model does not provide {missing};"
            f" it offers {insilico.outputs(model)}."
        )
    print(f"  simulated in {time.time() - t0:.1f}s", flush=True)
    keep = [c for c in exp_df.columns if c in xs or c == "RecipeID"]
    result = pd.concat([exp_df[keep], out], axis=1)
    result.to_csv(spec["experiments_csv"], index=False)
    return result


def _log_meshgrid(
    mlf, spec, investigation_space, dataset, model, folder
):  # pylint: disable=too-many-arguments
    """Predict the GP on a regular grid (mean + σ) and log it."""
    import polars as pl  # pylint: disable=import-outside-toplevel
    from helpers.data.meshgrid import (  # pylint: disable=import-outside-toplevel
        get_meshgrid,
    )

    x_labels, y_labels = dataset.x_labels, dataset.y_labels
    mesh = get_meshgrid(
        investigation_space=investigation_space,
        x_labels=list(x_labels),
        y_labels=list(y_labels),
        n_points_per_dim=int(spec["meshgrid_points_per_dim"]),
    )
    mesh.set_normalization_params(dataset.get_normalization_params())
    mesh_pred = model.predict(mesh)
    _log_df(
        mlf,
        _decode_inputs(mesh_pred.to_dataframe(), investigation_space),
        "meshgrid_predictions.csv",
        folder,
    )
    if mesh_pred.y_errors is not None:
        std_df = pl.DataFrame(
            {
                **{
                    lbl: mesh_pred.x_data[:, i]
                    for i, lbl in enumerate(mesh_pred.x_labels)
                },
                **{
                    lbl: np.asarray(mesh_pred.y_errors)[:, i]
                    for i, lbl in enumerate(mesh_pred.y_labels or [])
                },
            }
        )
        _log_df(
            mlf,
            _decode_inputs(std_df, investigation_space),
            "meshgrid_std.csv",
            folder,
        )
    print(f"  meshgrid with {len(mesh_pred.x_data)} points logged", flush=True)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run one PFGS iteration.")
    parser.add_argument("--spec", required=True, help="Path to job spec JSON.")
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    log.basicConfig(level=log.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("alembic", "mlflow", "kaleido", "choreographer", "urllib3"):
        log.getLogger(noisy).setLevel(log.WARNING)
    try:
        run(spec)
    except SystemExit as exc:
        print(f"[ERROR] {exc}", flush=True)
        sys.exit(2)
    except Exception as exc:  # pylint: disable=broad-except
        import traceback  # pylint: disable=import-outside-toplevel

        traceback.print_exc()
        print(f"[ERROR] {type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
