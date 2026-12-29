"""Wrapper function for LLM selector"""

import json
from typing import Any, Callable, Dict, List, Optional, Tuple

import polars as pl

from paretodo import (
    FrontReducer,
    InvestigationSpace,
    LLMSelector,
    OptimizationProblem,
    ask_server,
)
from paretodo.selection.llm_selector import (
    LLMFilterPickResponse,
    LLMFilterResponse,
    LLMResponse,
    LLMReviewResponse,
)
from helpers.rng import make_random_ask

MODES = ("pick", "filter_pick", "filter_then_pick")
COMMUNICATION = ("none", "reasoning", "feedback")
RESPONSE_MODELS = {
    "pick": LLMResponse,
    "filter": LLMFilterResponse,
    "filter_pick": LLMFilterPickResponse,
    "review": LLMReviewResponse,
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
        answer_format (str): "pick", "filter", "filter_pick" or "review"; sets
            which keys the example and the output format contain.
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
    if answer_format in ("pick", "filter_pick", "review"):
        example["recipe_id"] = 12
        example["candidate_points"] = example_points
        output_format["recipe_id"] = "<RecipeID of the chosen candidate>"
        output_format["candidate_points"] = {
            label: "<value copied from the chosen candidate>"
            for label in investigation_space.labels
        }
    if answer_format == "review":
        example["accept_filter"] = True
        example["feedback"] = ""
        output_format["accept_filter"] = "<true or false>"
        output_format["feedback"] = (
            "<what the filter expert should change, or an empty string>"
        )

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
        answer_format (str): "pick", "filter", "filter_pick" or "review".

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


def fill_note(
    template: str, filter_stats: Dict[str, Any], picker_feedback: str = ""
) -> str:
    """
    Fills a note passed between the two agents with the filter's results.

    Parameters:
        template (str): Note template read from a prompt file.
        filter_stats (Dict[str, Any]): Statistics returned by ``filter_front``.
        picker_feedback (str): The picker's feedback on the filter, if any.

    Returns:
        str: The note with all placeholders filled.
    """
    valid = [r for r in filter_stats["response"] if r["valid"]]
    reasoning = valid[-1]["reasoning"] if valid else ""
    return (
        template.replace(
            "{discard_values}",
            json.dumps(filter_stats["discard_values"], ensure_ascii=False),
        )
        .replace("{filter_reasoning}", reasoning)
        .replace("{n_kept}", str(filter_stats["n_kept"]))
        .replace("{n_front}", str(filter_stats["n_front"]))
        .replace("{picker_feedback}", picker_feedback)
    )


def select_llm_recipes(
    pareto_df: pl.DataFrame,
    prompt_instructions: str,
    column_labels: List[str],
    llm_config: Dict[str, Any],
    seed: int,
    experiments: Optional[pl.DataFrame] = None,
    filter_instructions: Optional[str] = None,
    notes: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[pl.DataFrame], Optional[Dict[str, Any]], pl.DataFrame]:
    """
    Wrapper function for LLM selector. Checks if Pareto front is empty. Reduces the
    front if llm_config["reduction"] asks for it. Unpacks LLM config and runs the
    mode set in llm_config["mode"] (default "pick").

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
        notes (Optional[Dict[str, str]]): Templates of the notes passed between
            the two agents: "note" for "reasoning", and "note", "review" and
            "revise" for "feedback" communication.

    Returns:
        selected_point (Optional[pl.DataFrame]): DataFrame containing the selected
            recipe, or None if there is no consensus
        stats (Dict[str, Any]): Dictionary containing the call statistics.
        candidates (pl.DataFrame): Recipes a fallback should choose from: the
            filtered front for "filter_then_pick", else the front the LLM was
            shown, reduced if llm_config["reduction"] asked for it.
    """
    if pareto_df.height == 0:
        return pl.DataFrame(), None, pareto_df

    mode = llm_config.get("mode", "pick")
    if mode not in MODES:
        raise ValueError(f"Unsupported LLM mode: {mode}")

    pareto_df = reduce_pareto_front(
        pareto_df=pareto_df,
        column_labels=column_labels,
        llm_config=llm_config,
        seed=seed,
    )

    if mode == "filter_then_pick":
        return select_two_agents(
            pareto_df=pareto_df,
            prompt_instructions=prompt_instructions,
            filter_instructions=filter_instructions,
            column_labels=column_labels,
            llm_config=llm_config,
            seed=seed,
            experiments=experiments,
            notes=notes or {},
        )

    answer_format = "filter_pick" if mode == "filter_pick" else "pick"
    selected_point, stats = run_picker(
        candidates=pareto_df,
        prompt_instructions=prompt_instructions,
        column_labels=column_labels,
        llm_config=llm_config,
        seed=seed,
        experiments=experiments,
        answer_format=answer_format,
    )
    return selected_point, stats, pareto_df


def reduce_pareto_front(
    pareto_df: pl.DataFrame,
    column_labels: List[str],
    llm_config: Dict[str, Any],
    seed: int,
) -> pl.DataFrame:
    """Reduce the Pareto front to the recipes the LLM is shown, if the config asks
    for it under llm_config["reduction"], and return the full front if it does
    not. The reduction runs before the mode is chosen, so the picker and the
    filter agent are both shown the same reduced front.

    Parameters:
        pareto_df (pl.DataFrame): Pareto DataFrame.
        column_labels (List[str]): Column labels from Investigation Space.
        llm_config (Dict[str, Any]): LLM config dictionary. Its "reduction" entry
            holds the "method", one of ``FrontReducer`` METHODS, and "n", how many
            recipes to keep.
        seed (int): Random seed, already offset by the iteration, so a method that
            draws at random draws differently each iteration.

    Returns:
        pareto_df (pl.DataFrame): The recipes to show the LLM.

    Raises:
        ValueError: If "reduction" is given without a "method" or an "n".
    """
    reduction = llm_config.get("reduction")
    if not reduction:
        return pareto_df

    method = reduction.get("method")
    n = reduction.get("n")
    if method is None or n is None:
        raise ValueError('An LLM "reduction" config needs a "method" and an "n".')

    return FrontReducer().reduce_front(
        pareto_front=pareto_df,
        column_labels=column_labels,
        method=method,
        n=n,
        seed=seed,
    )


def run_picker(
    candidates: pl.DataFrame,
    prompt_instructions: str,
    column_labels: List[str],
    llm_config: Dict[str, Any],
    seed: int,
    experiments: Optional[pl.DataFrame],
    answer_format: str,
) -> Tuple[Optional[pl.DataFrame], Dict[str, Any]]:
    """Ask an LLM to pick a recipe from the candidates in the given answer format."""
    ask = get_ask(
        llm_config=llm_config,
        pareto_df=candidates,
        column_labels=column_labels,
        seed=seed,
        answer_format=answer_format,
    )
    return LLMSelector(
        mean_step=llm_config.get("mean_step"), std_step=llm_config.get("std_step")
    ).select_recipes(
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


def run_filter(
    pareto_df: pl.DataFrame,
    filter_instructions: str,
    column_labels: List[str],
    llm_config: Dict[str, Any],
    seed: int,
    experiments: Optional[pl.DataFrame],
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """Ask the filter agent for thresholds and return the kept recipes."""
    ask = get_ask(
        llm_config=llm_config,
        pareto_df=pareto_df,
        column_labels=column_labels,
        seed=seed,
        answer_format="filter",
    )
    return LLMSelector(
        mean_step=llm_config.get("mean_step"), std_step=llm_config.get("std_step")
    ).filter_front(
        pareto_front=pareto_df,
        prompt_instructions=filter_instructions,
        column_labels=column_labels,
        ask=ask,
        max_calls=llm_config.get("max_calls", 30),
        experiments=experiments,
    )


def select_two_agents(
    pareto_df: pl.DataFrame,
    prompt_instructions: str,
    filter_instructions: Optional[str],
    column_labels: List[str],
    llm_config: Dict[str, Any],
    seed: int,
    experiments: Optional[pl.DataFrame],
    notes: Dict[str, str],
) -> Tuple[Optional[pl.DataFrame], Dict[str, Any], pl.DataFrame]:
    """
    Runs the filter agent, then the picker agent on the kept recipes. How much
    they share is set by llm_config["communication"] (see ``COMMUNICATION``).

    Returns the same as ``select_llm_recipes``. The stats hold the picker's final
    stats, every filter round under "filter", the rejected review (if any) under
    "review", and the final filter's results at the top level.
    """
    if filter_instructions is None:
        raise ValueError("The filter_then_pick mode needs filter instructions.")
    communication = llm_config.get("communication", "none")
    if communication not in COMMUNICATION:
        raise ValueError(f"Unsupported communication: {communication}")
    needed = {
        "none": [],
        "reasoning": ["note"],
        "feedback": ["note", "review", "revise"],
    }
    missing = [key for key in needed[communication] if key not in notes]
    if missing:
        raise ValueError(f"Communication {communication} needs notes: {missing}")

    def filter_round(instructions: str) -> Tuple[pl.DataFrame, Dict[str, Any]]:
        return run_filter(
            pareto_df, instructions, column_labels, llm_config, seed, experiments
        )

    def pick_round(
        candidates: pl.DataFrame, note: Optional[str], answer_format: str
    ) -> Tuple[Optional[pl.DataFrame], Dict[str, Any]]:
        instructions = prompt_instructions
        if note is not None:
            instructions += "\n\n" + note
        return run_picker(
            candidates,
            instructions,
            column_labels,
            llm_config,
            seed,
            experiments,
            answer_format,
        )

    candidates, filter_stats = filter_round(filter_instructions)
    rounds = [filter_stats]
    review_stats = None
    accepted: Optional[bool] = None

    if communication == "none" or not filter_stats["filter_valid"]:
        selected_point, stats = pick_round(candidates, None, "pick")
    elif communication == "reasoning":
        selected_point, stats = pick_round(
            candidates, fill_note(notes["note"], filter_stats), "pick"
        )
    else:
        selected_point, stats = pick_round(
            candidates, fill_note(notes["review"], filter_stats), "review"
        )
        if selected_point is not None:
            accepted = stats["accept_filter"]
        if accepted is False:
            review_stats = stats
            revise_note = fill_note(notes["revise"], filter_stats, stats["feedback"])
            new_candidates, revised_stats = filter_round(
                filter_instructions + "\n\n" + revise_note
            )
            rounds.append(revised_stats)
            if revised_stats["filter_valid"]:
                candidates, filter_stats = new_candidates, revised_stats
            selected_point, stats = pick_round(
                candidates, fill_note(notes["note"], filter_stats), "pick"
            )

    stats["filter"] = rounds
    for round_stats in rounds:
        stats["n_calls"] += round_stats["n_calls"]
        stats["n_invalid"] += round_stats["n_invalid"]
    if review_stats is not None:
        stats["review"] = review_stats
        stats["n_calls"] += review_stats["n_calls"]
        stats["n_invalid"] += review_stats["n_invalid"]
    if communication == "feedback":
        stats["accepted_filter"] = accepted
        stats["revise_valid"] = rounds[1]["filter_valid"] if len(rounds) > 1 else None
    for key in ("discard_values", "n_front", "n_kept", "filter_valid"):
        stats[key] = filter_stats[key]
    return selected_point, stats, candidates
