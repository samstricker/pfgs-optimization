import json
import random
from typing import Callable, List, Optional

import polars as pl


def make_random_ask(
    pareto_front: pl.DataFrame,
    column_labels: List[str],
    seed: Optional[int] = None,
    p_invalid: float = 0.0,
    answer_format: str = "pick",
) -> Callable[[str], str]:
    """Create a stand-in for an LLM that answers with a random recipe.

    The answer is returned as JSON text, the same format the real LLM is asked
    to use, so the parsing and validation steps are exercised.

    Parameters:
        pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes.
        column_labels (List[str]): Column labels from Investigation Space.
        seed (Optional[int]): Seed for the random number generator.
        p_invalid (float): Chance of answering with an ID that is not on the
            Pareto front, to mimic a hallucinating LLM.
        answer_format (str): "pick" (recipe only), "filter" (thresholds only),
            "filter_pick" (thresholds and a recipe inside them) or "review"
            (recipe plus a random accept or reject of the filter). The random
            threshold keeps the recipes with a predicted mean at least that of a
            random recipe.

    Returns:
        Callable[[str], str]: Function that ignores the prompt and returns
            a random answer.
    """
    rng = random.Random(seed)

    recipes = pareto_front.unique(
        subset=column_labels, keep="first", maintain_order=True
    ).to_dicts()

    mean_col = next(
        (col for col in pareto_front.columns if col.startswith("obj:max(μ")), None
    )

    def ask(prompt: str) -> str:  # pylint: disable=unused-argument
        answer = {"reasoning": "Random choice."}
        candidates = recipes
        if answer_format in ("filter", "filter_pick"):
            min_mean = rng.choice(recipes)[mean_col]
            answer["discard_values"] = {mean_col: {"min": min_mean, "max": None}}
            candidates = [r for r in recipes if r[mean_col] >= min_mean]
        if answer_format == "filter":
            return json.dumps(answer)

        recipe = rng.choice(candidates)
        recipe_id = recipe["RecipeID"]
        if rng.random() < p_invalid:
            recipe_id = pareto_front["RecipeID"].max() + 1
        answer["recipe_id"] = recipe_id
        answer["candidate_points"] = {col: recipe[col] for col in column_labels}
        if answer_format == "review":
            answer["accept_filter"] = rng.random() < 0.5
            answer["feedback"] = "" if answer["accept_filter"] else "Random feedback."
        return json.dumps(answer)

    return ask
