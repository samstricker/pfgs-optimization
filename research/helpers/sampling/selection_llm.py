"""Wrapper function for LLM selector"""

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

import polars as pl

from paretodo import InvestigationSpace, LLMSelector, OptimizationProblem, ask_server
from paretodo.selection.llm_selector import (
    LLMFilterPickResponse,
    LLMFilterResponse,
    LLMResponse,
)
from helpers.rng import make_random_ask

MODES = ("pick", "filter_pick", "filter_then_pick")
RESPONSE_MODELS = {
    "pick": LLMResponse,
    "filter": LLMFilterResponse,
    "filter_pick": LLMFilterPickResponse,
}


def fill_prompt(
    template: str,
    investigation_space: InvestigationSpace,
    iteration: Optional[int] = None,
    n_iterations: Optional[int] = None,
    answer_format: str = "pick",
    objective_cols: Optional[List[str]] = None,
) -> str:
    """
    Fills the placeholders in a prompt template.

    Parameters:
        template (str): Prompt template read from the prompt file.
        investigation_space (InvestigationSpace): Inputs and their ranges.
        iteration (Optional[int]): Current experiment number.
        n_iterations (Optional[int]): Total number of experiments in the campaign.
        answer_format (str): "pick", "filter" or "filter_pick"; sets which keys
            the example and the output format contain.
        objective_cols (Optional[List[str]]): Objective columns the thresholds
            can use. Needed for the "filter" and "filter_pick" formats.

    Returns:
        str: The prompt instructions with all placeholders filled.
    """
    input_fields = "\n".join(
        f"- {var.name}: an input of the recipe, between {var.min} and {var.max}."
        for var in investigation_space.variables
    )

    lower, upper = investigation_space.bounds
    example_points = {
        label: round((low + up) / 2, 2)
        for label, low, up in zip(investigation_space.labels, lower, upper)
    }
    example: Dict[str, Any] = {
        "reasoning": "Recipe 12 has a high predicted titer and lies in a region "
        "of the investigation space where no experiments have been performed yet."
    }
    output_format: Dict[str, Any] = {
        "reasoning": "<one or two sentences explaining your choice>"
    }
    if answer_format in ("filter", "filter_pick"):
        if not objective_cols:
            raise ValueError("objective_cols are needed to describe thresholds.")
        example["discard_values"] = {
            col: {"min": None, "max": None} for col in objective_cols
        }
        output_format["discard_values"] = {
            col: {"min": "<number or null>", "max": "<number or null>"}
            for col in objective_cols
        }
    if answer_format in ("pick", "filter_pick"):
        example["recipe_id"] = 12
        example["candidate_points"] = example_points
        output_format["recipe_id"] = "<RecipeID of the chosen candidate>"
        output_format["candidate_points"] = {
            label: "<value copied from the chosen candidate>"
            for label in investigation_space.labels
        }

    prompt = (
        template.replace("{input_fields}", input_fields)
        .replace("{example}", json.dumps(example, ensure_ascii=False))
        .replace("{output_format}", json.dumps(output_format, ensure_ascii=False))
    )
    if iteration is not None:
        prompt = prompt.replace("{iteration}", str(iteration))
    if n_iterations is not None:
        prompt = prompt.replace("{n_iterations}", str(n_iterations))
    return prompt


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
    answer_format: str = "pick",
) -> Callable[[str], str]:
    """
    Wrapper function for LLM client.

    Parameters:
        llm_config (Dict[str, Any]): LLM config dictionary.
        pareto_df (pl.DataFrame): Pareto DataFrame.
        column_labels (List[str]): Column labels.
        seed (int): Random seed.
        answer_format (str): "pick", "filter" or "filter_pick".

    Returns:
        Callable[[str], str]: Function that returns the model's text answer.
    """
    provider = llm_config["provider"]

    if provider == "server":
        ask = ask_server(
            model=llm_config["model"],
            base_url=llm_config["base_url"],
            options=llm_config.get("options"),
            response_model=RESPONSE_MODELS[answer_format],
        )
        return ask

    if provider == "random":
        ask_random = make_random_ask(
            pareto_front=pareto_df,
            column_labels=column_labels,
            seed=seed,
            p_invalid=llm_config.get("p_invalid", 0.0),
            answer_format=answer_format,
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
    filter_instructions: Optional[str] = None,
) -> Tuple[Optional[pl.DataFrame], Optional[Dict[str, Any]], pl.DataFrame]:
    """
    Wrapper function for LLM selector. Checks if Pareto front is empty. Unpacks LLM
    config and runs the mode set in llm_config["mode"] (default "pick").

    Parameters:
        pareto_df (pl.DataFrame): Pareto DataFrame
        prompt_instructions (str): Instructions for the LLM that picks the recipe.
        column_labels (List[str]): Column labels from Investigation Space.
        llm_config (Dict[str, Any]): LLM config dictionary.
        seed (int): Random seed.
        experiments (Optional[pl.DataFrame]): Performed experiments given to the
            LLM as context.
        filter_instructions (Optional[str]): Instructions for the filter agent,
            needed for the "filter_then_pick" mode.

    Returns:
        selected_point (Optional[pl.DataFrame]): DataFrame containing the selected
            recipe, or None if there is no consensus
        stats (Dict[str, Any]): Dictionary containing the call statistics.
        candidates (pl.DataFrame): Recipes a fallback should choose from: the
            filtered front for "filter_then_pick", else the full front.
    """
    if pareto_df.height == 0:
        return pl.DataFrame(), None, pareto_df

    mode = llm_config.get("mode", "pick")
    if mode not in MODES:
        raise ValueError(f"Unsupported LLM mode: {mode}")

    selector = LLMSelector()
    candidates = pareto_df
    filter_stats = None

    if mode == "filter_then_pick":
        if filter_instructions is None:
            raise ValueError("The filter_then_pick mode needs filter instructions.")
        filter_ask = get_ask(
            llm_config=llm_config,
            pareto_df=pareto_df,
            column_labels=column_labels,
            seed=seed,
            answer_format="filter",
        )
        candidates, filter_stats = selector.filter_front(
            pareto_front=pareto_df,
            prompt_instructions=filter_instructions,
            column_labels=column_labels,
            ask=filter_ask,
            max_calls=llm_config.get("max_calls", 30),
            experiments=experiments,
        )

    answer_format = "filter_pick" if mode == "filter_pick" else "pick"
    ask = get_ask(
        llm_config=llm_config,
        pareto_df=candidates,
        column_labels=column_labels,
        seed=seed,
        answer_format=answer_format,
    )
    selected_point, stats = selector.select_recipes(
        pareto_front=candidates,
        prompt_instructions=prompt_instructions,
        column_labels=column_labels,
        ask=ask,
        n_votes=llm_config.get("n_votes", 10),
        max_calls=llm_config.get("max_calls", 30),
        threshold=llm_config.get("threshold", 0.5),
        experiments=experiments,
        response_model=RESPONSE_MODELS[answer_format],
    )

    if filter_stats is not None:
        stats["filter"] = filter_stats
        stats["n_calls"] += filter_stats["n_calls"]
        stats["n_invalid"] += filter_stats["n_invalid"]
        for key in ("discard_values", "n_front", "n_kept", "filter_valid"):
            stats[key] = filter_stats[key]

    return selected_point, stats, candidates
