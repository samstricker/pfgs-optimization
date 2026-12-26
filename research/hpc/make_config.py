"""Write a copy of a TOML config for one HPC run.

Overrides the seed and other settings, and makes all file paths absolute, so the
run can be started from its own folder (each run then gets its own mlflow.db).

Example:
    python research/hpc/make_config.py research/config/llm_study/pick/v1.toml \
        runs/seed_5/config.toml --seed 5 --n-iterations 2
"""

from argparse import ArgumentParser
from pathlib import Path

import toml

REPO = Path(__file__).resolve().parents[2]


def absolute(path: str) -> str:
    """Return the path relative to the repo root as an absolute path."""
    return str(path if Path(path).is_absolute() else REPO / path)


def main():
    """Read the base config, apply the overrides and write the new config."""
    parser = ArgumentParser()
    parser.add_argument("base", help="Config to copy.")
    parser.add_argument("out", help="Where to write the new config.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-iterations", type=int)
    parser.add_argument("--provider", help="LLM provider, e.g. server or random.")
    parser.add_argument("--model", help="LLM model name.")
    parser.add_argument(
        "--reduction-n",
        type=int,
        help="How many recipes of the Pareto front the LLM is shown.",
    )
    args = parser.parse_args()

    config = toml.load(absolute(args.base))
    params = config["parameters"]
    params["seed"] = args.seed
    if args.n_iterations is not None:
        params["n_iterations"] = args.n_iterations
    if args.provider is not None:
        params["llm"]["provider"] = args.provider
    if args.model is not None:
        params["llm"]["model"] = args.model
    if args.reduction_n is not None:
        if "reduction" not in params["llm"]:
            raise ValueError("--reduction-n needs a config with an llm.reduction.")
        params["llm"]["reduction"]["n"] = args.reduction_n

    for key in ("reactor", "mammalian_recipe"):
        if key in params.get("dbiolab", {}):
            params["dbiolab"][key] = absolute(params["dbiolab"][key])
    files = config["files"]
    for key, value in files.items():
        if isinstance(value, list):
            files[key] = [absolute(v) for v in value]
        else:
            files[key] = absolute(value)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out_file:
        toml.dump(config, out_file)


if __name__ == "__main__":
    main()
