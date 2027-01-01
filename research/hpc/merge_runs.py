"""Merge MLflow runs copied back from the HPC into one local MLflow database."""

import ast
import re
from argparse import ArgumentParser
from pathlib import Path

from mlflow.entities import Metric, Param, ViewType
from mlflow.tracking import MlflowClient

REDUCTIONS = {
    "random": "rand",
    "objective_spread": "obj",
    "kmeans_medoid": "kmed",
    "design_spread": "spread",
}


def get_selector(tags: dict, params: dict) -> str:
    """Return which selector picked the recipes in a run and how its inputs were
    discretised, from the name of the investigation space: "_grid" for the
    undiscretised steps, "_round" and its step ladder for the discretised ones."""
    label = get_base_selector(tags, params)
    space = Path(params.get("investigation_space", ""))
    if space.parent.name == "investigation_space":
        label += space.stem.removeprefix("is_6d") or "_grid"
    return label


def get_base_selector(tags: dict, params: dict) -> str:
    """Return which selector picked the recipes in a run."""
    provider = tags.get("Provider")
    if provider == "random":
        return "random"
    if provider is not None:
        label = "llm"
        version = re.search(r"_(v\d+)", Path(params.get("prompt", "")).stem)
        if version is not None and version.group(1) != "v1":
            label = f"llm_{version.group(1)}"
        llm = get_llm_config(params)
        label += {"filter_pick": "_filter1", "filter_then_pick": "_filter2"}.get(
            llm.get("mode", "pick"), ""
        )
        label += {"reasoning": "_talk", "feedback": "_feedback"}.get(
            llm.get("communication", "none"), ""
        )
        if get_thinking(params):
            label += "_think"
        if params.get("mean_step"):
            label += "_display"
        label += get_reduction(llm)
        size = tags.get("Model", "").rsplit("-", 1)[-1]
        if size and size != "27B":
            label += f"_{size}"
        return label
    if tags.get("Algorithm") == "bo":
        acquisition = ast.literal_eval(params.get("bo_config", "{}"))
        return f"bo_{acquisition.get('acquisition_function', 'unknown')}"
    return params.get("sampling_mode", "unknown")


def get_reduction(llm: dict) -> str:
    """Return how the front shown to the LLM was reduced, as a short method name
    and the number of recipes kept, or "" for a run that showed the whole front."""
    reduction = llm.get("reduction")
    if not reduction:
        return ""
    method = reduction["method"]
    return f"_{REDUCTIONS.get(method, method)}{reduction['n']}"


def get_llm_config(params: dict) -> dict:
    """Return the logged LLM config of a run, or an empty dict."""
    try:
        return ast.literal_eval(params.get("llm", "{}"))
    except (ValueError, SyntaxError):
        return {}


def get_thinking(params: dict) -> bool:
    """Return True if the LLM run had thinking turned on."""
    llm = get_llm_config(params)
    kwargs = (
        llm.get("options", {}).get("extra_body", {}).get("chat_template_kwargs", {})
    )
    return bool(kwargs.get("enable_thinking", False))


def get_prompt(tags: dict, params: dict):
    """Return the prompt file name of an LLM run, or None for other selectors."""
    if tags.get("Provider") in (None, "random") or "prompt" not in params:
        return None
    return Path(params["prompt"]).stem


def last_llm_iteration(source: MlflowClient, run):
    """Return how many iterations an LLM run finished, or None for other runs.

    An LLM run logs "used_fallback" at the end of every iteration. A run whose
    script crashed (e.g. the LLM server died) stops early, but MLflow still marks
    it FINISHED, so the run status cannot be used to spot it.
    """
    if run.data.tags.get("Provider") in (None, "random"):
        return None
    history = source.get_metric_history(run.info.run_id, "used_fallback")
    return max((m.step for m in history), default=0)


def chunks(items: list, size: int):
    """Yield the list in pieces of at most "size" items (MLflow batch limits)."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


def copy_run(source: MlflowClient, target: MlflowClient, run, run_dir: Path, exp_id):
    """Copy one run with its params, metric history, tags and artifacts."""
    tags = dict(run.data.tags)
    params = dict(run.data.params)
    tags["Selector"] = get_selector(tags, params)
    prompt = get_prompt(tags, params)
    if prompt is not None:
        tags["Prompt"] = prompt
        tags["Thinking"] = str(get_thinking(params))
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
        for run in target.search_runs(
            [exp_id], run_view_type=ViewType.ALL, max_results=50000
        )
    }

    for db in sorted(Path(args.folder).rglob("mlflow.db")):
        source = MlflowClient(tracking_uri=f"sqlite:///{db}")
        for source_exp in source.search_experiments():
            for run in source.search_runs([source_exp.experiment_id]):
                if run.info.run_id in already_copied:
                    print(f"skip (already copied): {db.parent.name}")
                    continue
                done = last_llm_iteration(source, run)
                planned = int(run.data.params.get("n_iterations", 0))
                if done is not None and done < planned:
                    print(
                        f"skip (unfinished, {done} of {planned} iterations): "
                        f"{db.parent.parent.name}/{db.parent.name}"
                    )
                    continue
                selector = copy_run(source, target, run, db.parent, exp_id)
                print(f"copied: {db.parent.name} -> Selector={selector}")

    for run in target.search_runs([exp_id], max_results=50000):
        prompt = get_prompt(run.data.tags, run.data.params)
        if prompt is not None and "Prompt" not in run.data.tags:
            target.set_tag(run.info.run_id, "Prompt", prompt)
            print(f"added Prompt={prompt} to {run.info.run_name}")
        if prompt is not None and "Thinking" not in run.data.tags:
            thinking = str(get_thinking(run.data.params))
            target.set_tag(run.info.run_id, "Thinking", thinking)
            print(f"added Thinking={thinking} to {run.info.run_name}")


if __name__ == "__main__":
    main()
