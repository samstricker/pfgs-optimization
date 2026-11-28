"""Wrapper function for LLM selector"""

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

import polars as pl

from paretodo import InvestigationSpace, LLMSelector, OptimizationProblem, ask_server
from helpers.rng import make_random_ask

OBJECTIVE_DESCRIPTIONS = {
    "objective": "the predicted {var}.",
    "standard_deviation": "the uncertainty of the predicted {var}. Testing an "
    "uncertain recipe teaches the model the most.",
    "constraint": "the predicted probability that the {var} constraint is met.",
    "robustness": "the predicted robustness of {var} against small changes in "
    "the inputs.",
    "expected_improvement": "the expected improvement in {var}.",
}


def fill_prompt(
    template: str,
    investigation_space: InvestigationSpace,
    optimization_problem: OptimizationProblem,
) -> str:
    """
    Fills the placeholders {input_fields}, {objective_fields} and {example} in a
    prompt template with the inputs and objectives of the current problem.

    Parameters:
        template (str): Prompt template read from the prompt file.
        investigation_space (InvestigationSpace): Inputs and their ranges.
        optimization_problem (OptimizationProblem): Objectives of the problem.

    Returns:
        str: The prompt instructions with all placeholders filled.
    """
    input_fields = "\n".join(
        f"- {var.name}: an input of the recipe, between {var.min} and {var.max}."
        for var in investigation_space.variables
    )

    objective_lines = []
    for label, axis in zip(
        optimization_problem.objective_labels, optimization_problem.problem
    ):
        description = OBJECTIVE_DESCRIPTIONS.get(
            axis.optimization_type, "the predicted {var}."
        ).format(var=axis.var_name)
        direction = "Lower is better." if axis.minimize else "Higher is better."
        objective_lines.append(f"- {label}: {description} {direction}")

    lower, upper = investigation_space.bounds
    example_points = {
        label: round((low + up) / 2, 2)
        for label, low, up in zip(investigation_space.labels, lower, upper)
    }
    example = json.dumps(
        {
            "reasoning": "Recipe 12 has a high predicted titer and lies in a region "
            "of the investigation space where no experiments have been performed yet.",
            "recipe_id": 12,
            "candidate_points": example_points,
        },
        ensure_ascii=False,
    )

    # str.replace instead of str.format, because the template may contain JSON braces
    return (
        template.replace("{input_fields}", input_fields)
        .replace("{objective_fields}", "\n".join(objective_lines))
        .replace("{example}", example)
    )


def experiments_for_prompt(
    experiments: pl.DataFrame,
    investigation_space: InvestigationSpace,
    optimization_problem: OptimizationProblem,
) -> pl.DataFrame:
    """
    Keeps only the inputs and the measured outputs used by the optimisation problem.

    Parameters:
        experiments (pl.DataFrame): All performed experiments.
        investigation_space (InvestigationSpace): Inputs of the problem.
        optimization_problem (OptimizationProblem): Objectives of the problem.

    Returns:
        pl.DataFrame: The experiments with only the relevant columns.
    """
    outputs = list(
        dict.fromkeys(axis.var_name for axis in optimization_problem.problem)
    )
    return experiments.select([*investigation_space.labels, *outputs])


def get_ask(
    llm_config: Dict[str, Any],
    pareto_df: pl.DataFrame,
    column_labels: List[str],
    seed: int,
) -> Callable[[str], str]:
    """
    Wrapper function for LLM client.

    Parameters:
        llm_config (Dict[str, Any]): LLM config dictionary.
        pareto_df (pl.DataFrame): Pareto DataFrame.
        column_labels (List[str]): Column labels.
        seed (int): Random seed.

    Returns:
        Callable[[str], str]: Function that returns the model's text answer.
    """
    provider = llm_config["provider"]

    if provider == "server":
        ask = ask_server(
            model=llm_config["model"],
            base_url=llm_config["base_url"],
            options=llm_config.get("options"),
        )
        return ask

    if provider == "random":
        ask_random = make_random_ask(
            pareto_front=pareto_df,
            column_labels=column_labels,
            seed=seed,
            p_invalid=llm_config.get("p_invalid", 0.0),
        )
        return ask_random
    raise ValueError(f"Unsupported LLM provider: {provider}")


def select_llm_recipes(
    pareto_df: pl.DataFrame,
    prompt_instructions: str,
    column_labels: List[str],
    llm_config: Dict[str, Any],
    seed: int,
    experiments: Optional[pl.DataFrame] = None,
) -> Tuple[Optional[pl.DataFrame], Optional[Dict[str, Any]]]:
    """
    Wrapper function for LLM selector. Checks if Pareto front is empty. Unpacks LLM
    config.

    Parameters:
        pareto_df (pl.DataFrame): Pareto DataFrame
        prompt_instructions (str): Instructions for the LLM.
        column_labels (List[str]): Column labels from Investigation Space.
        llm_config (Dict[str, Any]): LLM config dictionary.
        seed (int): Random seed.
        experiments (Optional[pl.DataFrame]): Performed experiments given to the
            LLM as context.

    Returns:
        selected_point (Optional[pl.DataFrame]): DataFrame containing the selected
            recipe, or None if there is no consensus
        stats (Dict[str, Any]): Dictionary containing the call statistics.
    """
    if pareto_df.height == 0:
        return pl.DataFrame(), None

    ask = get_ask(
        llm_config=llm_config,
        pareto_df=pareto_df,
        column_labels=column_labels,
        seed=seed,
    )

    selector = LLMSelector()

    selected_point, stats = selector.select_recipes(
        pareto_front=pareto_df,
        prompt_instructions=prompt_instructions,
        column_labels=column_labels,
        ask=ask,
        n_votes=llm_config.get("n_votes", 10),
        max_calls=llm_config.get("max_calls", 30),
        threshold=llm_config.get("threshold", 0.5),
        experiments=experiments,
    )

    return selected_point, stats
