"""Merge MLflow runs copied back from the HPC into one local MLflow database."""

from argparse import ArgumentParser
from pathlib import Path

from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

BATCH = 500


def local_artifact_dir(run_dir: Path, artifact_uri: str) -> Path:
    """Map an HPC artifact path to the copied mlruns folder on this machine."""
    parts = Path(artifact_uri.replace("file://", "")).parts
    return run_dir.joinpath(*parts[parts.index("mlruns") :])


def get_experiment_id(target: MlflowClient, name: str, artifact_root: Path) -> str:
    """Return the id of the experiment in the target database, creating it if needed."""
    experiment = target.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    return target.create_experiment(
        name, artifact_location=(artifact_root / name).resolve().as_uri()
    )


def copy_run(source: MlflowClient, target: MlflowClient, run, run_dir, exp_id, label):
    """Copy one run with its params, tags, metric histories and artifacts."""
    tags = {
        k: v
        for k, v in run.data.tags.items()
        if not k.startswith("mlflow.") or k == "mlflow.runName"
    }
    tags["hpc_source"] = label
    new = target.create_run(exp_id, start_time=run.info.start_time, tags=tags)
    new_id = new.info.run_id

    params = [Param(k, v) for k, v in run.data.params.items()]
    for i in range(0, len(params), 100):
        target.log_batch(new_id, params=params[i : i + 100])

    metrics = []
    for key in run.data.metrics:
        for m in source.get_metric_history(run.info.run_id, key):
            metrics.append(Metric(key, m.value, m.timestamp, m.step))
    for i in range(0, len(metrics), BATCH):
        target.log_batch(new_id, metrics=metrics[i : i + BATCH])

    artifacts = local_artifact_dir(run_dir, run.info.artifact_uri)
    if artifacts.exists():
        target.log_artifacts(new_id, str(artifacts))
    else:
        print(f"  no artifacts found at {artifacts}")

    target.set_terminated(new_id, status=run.info.status, end_time=run.info.end_time)


def main():
    """Find every mlflow.db below the input folder and merge its runs."""
    parser = ArgumentParser()
    parser.add_argument("runs", help="Folder copied from the HPC (e.g. pfgs_runs).")
    parser.add_argument("--db", default="research/.local/hpc_mlflow.db")
    parser.add_argument("--artifacts", default="research/.local/hpc_mlruns")
    args = parser.parse_args()

    target = MlflowClient(tracking_uri=f"sqlite:///{args.db}")
    merged = {
        r.data.tags.get("hpc_source")
        for exp in target.search_experiments()
        for r in target.search_runs([exp.experiment_id])
    }

    root = Path(args.runs).resolve()
    for db in sorted(root.rglob("mlflow.db")):
        run_dir = db.parent
        source = MlflowClient(tracking_uri=f"sqlite:///{db}")
        for exp in source.search_experiments():
            for run in source.search_runs([exp.experiment_id]):
                label = f"{run_dir.relative_to(root)}/{run.info.run_id}"
                if label in merged:
                    print(f"skip  {label} (already merged)")
                    continue
                exp_id = get_experiment_id(target, exp.name, Path(args.artifacts))
                copy_run(source, target, run, run_dir, exp_id, label)
                print(f"added {label} -> {exp.name}")


if __name__ == "__main__":
    main()
