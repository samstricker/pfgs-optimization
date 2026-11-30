"""Merge MLflow runs copied back from the HPC into one local MLflow database."""

from argparse import ArgumentParser
from pathlib import Path

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient


def get_selector(tags: dict, params: dict) -> str:
    """Return which selector picked the recipes in a run."""
    provider = tags.get("Provider")
    if provider == "random":
        return "random"
    if provider is not None:
        return "llm"
    return params.get("sampling_mode", "unknown")


def chunks(items: list, size: int):
    """Yield the list in pieces of at most "size" items (MLflow batch limits)."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


def copy_run(source: MlflowClient, target: MlflowClient, run, run_dir: Path, exp_id):
    """Copy one run with its params, metric history, tags and artifacts."""
    tags = dict(run.data.tags)
    params = dict(run.data.params)
    tags["Selector"] = get_selector(tags, params)
    tags["source_run_id"] = run.info.run_id
    if "used_fallback" in run.data.metrics:
        history = source.get_metric_history(run.info.run_id, "used_fallback")
        tags["n_fallbacks"] = str(int(sum(m.value for m in history)))

    tags["original_run_name"] = tags.pop("mlflow.runName", run.info.run_name)
    new_run = target.create_run(
        exp_id,
        start_time=run.info.start_time,
        tags=tags,
        run_name=f"{tags['Selector']}_seed{params.get('seed', '?')}",
    )
    new_id = new_run.info.run_id

    for batch in chunks([Param(k, v) for k, v in params.items()], 100):
        target.log_batch(new_id, params=batch)
    metrics = [
        Metric(m.key, m.value, m.timestamp, m.step)
        for key in run.data.metrics
        for m in source.get_metric_history(run.info.run_id, key)
    ]
    for batch in chunks(metrics, 1000):
        target.log_batch(new_id, metrics=batch)

    artifacts = run_dir / "mlruns" / run.info.experiment_id / run.info.run_id
    if (artifacts / "artifacts").is_dir():
        target.log_artifacts(new_id, str(artifacts / "artifacts"))

    target.set_terminated(new_id, status=run.info.status, end_time=run.info.end_time)
    return tags["Selector"]


def main():
    """Find every mlflow.db below the given folder and copy its runs."""
    parser = ArgumentParser()
    parser.add_argument("folder", help="Folder with the runs copied from the HPC.")
    parser.add_argument("--experiment", default="bio_selectors")
    parser.add_argument("--target", default="mlflow.db", help="Local MLflow database.")
    args = parser.parse_args()

    target = MlflowClient(tracking_uri=f"sqlite:///{args.target}")
    experiment = target.get_experiment_by_name(args.experiment)
    exp_id = (
        experiment.experiment_id
        if experiment is not None
        else target.create_experiment(args.experiment)
    )
    already_copied = {
        run.data.tags.get("source_run_id")
        for run in target.search_runs([exp_id], max_results=50000)
    }

    for db in sorted(Path(args.folder).rglob("mlflow.db")):
        source = MlflowClient(tracking_uri=f"sqlite:///{db}")
        for source_exp in source.search_experiments():
            for run in source.search_runs([source_exp.experiment_id]):
                if run.info.run_id in already_copied:
                    print(f"skip (already copied): {db.parent.name}")
                    continue
                selector = copy_run(source, target, run, db.parent, exp_id)
                print(f"copied: {db.parent.name} -> Selector={selector}")


if __name__ == "__main__":
    main()
