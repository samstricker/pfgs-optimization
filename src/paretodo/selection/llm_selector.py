"""Module for selection of a Recipe from the Pareto front by an LLM."""

import json
import logging as log
from collections import Counter
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import polars as pl
from pydantic import BaseModel, ValidationError


class LLMResponse(BaseModel):
    """Structured answer expected from the LLM."""

    reasoning: str
    recipe_id: int
    candidate_points: Dict[str, float]


class Bounds(BaseModel):
    """Lower and upper limit for one objective column. None means no limit."""

    min: Optional[float] = None
    max: Optional[float] = None


class LLMFilterResponse(BaseModel):
    """Answer of a filter agent: thresholds that discard part of the Pareto front."""

    reasoning: str
    discard_values: Dict[str, Bounds]


class LLMFilterPickResponse(LLMFilterResponse):
    """Answer of a single agent that sets thresholds and then picks a recipe.
    Adds the pick to the filter answer, after its thresholds."""

    recipe_id: int
    candidate_points: Dict[str, float]


class LLMReviewResponse(LLMResponse):
    """Answer of a picker agent that also reviews the filter agent's thresholds.
    Adds whether it accepts the filtered front and, if not, what to change."""

    accept_filter: bool
    feedback: str


class LLMSelector:
    """Selector for Recipes based on the choice of an LLM.

    Parameters:
        mean_step (Optional[int]): Step the μ columns are rounded to for the
            prompt, set per problem in the run config. None leaves them at the
            prompt's decimals.
        std_step (Optional[int]): Step the σ columns are rounded to for the
            prompt, set per problem in the run config. None leaves them at the
            prompt's decimals.
    """

    def __init__(
        self,
        mean_step: Optional[int] = None,
        std_step: Optional[int] = None,
    ):
        self.mean_step = mean_step
        self.std_step = std_step

    def select_recipes(
        self,
        pareto_front: pl.DataFrame,
        prompt_instructions: str,
        column_labels: List[str],
        ask: Callable[[str], str],
        *,
        n_votes: int = 10,
        max_calls: int = 30,
        threshold: float = 0.5,
        experiments: Optional[pl.DataFrame] = None,
        response_model: Type[BaseModel] = LLMResponse,
    ) -> Tuple[Optional[pl.DataFrame], Dict[str, Any]]:
        """Lets an LLM select a recipe from the Pareto front. The LLM is asked
        until it has given "n_votes" valid answers, or "max_calls" is reached.
        If the most common answer gets at least "threshold" of the votes, that
        recipe is returned. Otherwise, None is returned.

        With ``response_model=LLMFilterPickResponse`` the LLM also sets discard
        thresholds, and its pick must lie inside its own thresholds. With
        ``response_model=LLMReviewResponse`` the LLM also says whether it accepts
        the filtered front, recorded as "accept_filter" and "feedback".

        Parameters:
            pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes
                with a "RecipeID" column.
            prompt_instructions (str): Instructions for the LLM.
            column_labels (List[str]): Column labels from Investigation Space.
            ask (Callable[[str], str]): Function that sends a prompt to the model and
                returns its text answer.
            n_votes (int): Number of valid answers to collect.
            max_calls (int): Maximum number of times the LLM is asked, so a model
                that keeps giving invalid answers does not loop forever.
            threshold (float): Fraction of the valid votes the winning recipe needs.
            experiments (Optional[pl.DataFrame]): Experiments performed so far, passed
                to the LLM as context. Not added to the prompt if None.
            response_model (Type[BaseModel]): Format of the answer,
                ``LLMResponse``, ``LLMFilterPickResponse`` or ``LLMReviewResponse``.

        Returns:
            recipe_id_row (Optional[pl.DataFrame]): DataFrame containing the selected
                recipe, or None if there is no consensus
            stats (Dict[str, Any]): Dictionary containing the call statistics.
        """
        sets_thresholds = "discard_values" in response_model.model_fields
        reviews = "accept_filter" in response_model.model_fields
        stats: Dict[str, Any] = {
            "n_calls": 0,
            "n_invalid": 0,
            "votes": [],
            "response": [],
            "outcome": None,
        }

        pareto_front = pareto_front.unique(
            subset=column_labels, keep="first", maintain_order=True
        )
        valid_ids = pareto_front["RecipeID"].to_list()
        responses_by_id: Dict[int, Any] = {}
        if sets_thresholds:
            stats.update(
                discard_values=None,
                n_front=pareto_front.height,
                n_kept=None,
                filter_valid=False,
            )
        if reviews:
            stats.update(accept_filter=None, feedback=None)
        prompt = self.build_prompt(
            prompt_instructions, pareto_front, column_labels, experiments=experiments
        )

        while len(stats["votes"]) < n_votes and stats["n_calls"] < max_calls:
            answer = ask(prompt)
            stats["n_calls"] += 1
            response, valid = self.parse_answer(
                answer=answer,
                valid_ids=valid_ids,
                pareto_front=pareto_front,
                column_labels=column_labels,
                response_model=response_model,
            )
            entry = {
                "recipe_id": None if response is None else response.recipe_id,
                "reasoning": None if response is None else response.reasoning,
                "valid": valid,
                "raw_answer": answer,
            }
            if sets_thresholds:
                entry["discard_values"] = (
                    None
                    if response is None
                    else response.model_dump()["discard_values"]
                )
            if reviews:
                entry["accept_filter"] = (
                    None if response is None else response.accept_filter
                )
                entry["feedback"] = None if response is None else response.feedback
            stats["response"].append(entry)

            if response is None or not valid:
                stats["n_invalid"] += 1
            else:
                stats["votes"].append(response.recipe_id)
                responses_by_id.setdefault(response.recipe_id, response)

        log.info(
            "LLM calls: %d, valid votes: %d, invalid answers: %d",
            stats["n_calls"],
            len(stats["votes"]),
            stats["n_invalid"],
        )
        log.info("LLM votes: %s", stats["votes"])

        if len(stats["votes"]) < n_votes:
            log.info("Reached %d calls without %d valid votes.", max_calls, n_votes)
            stats["outcome"] = "not_enough_votes"
            return None, stats

        winner = self.pick_majority(stats["votes"], threshold)
        if winner is None:
            log.info("No LLM consensus.")
            stats["outcome"] = "no_majority"
            return None, stats

        log.info("LLM selected recipe %d.", winner)
        stats["outcome"] = "selected"
        winner_response = responses_by_id[winner]
        if reviews:
            stats["accept_filter"] = winner_response.accept_filter
            stats["feedback"] = winner_response.feedback
        if sets_thresholds:
            stats["discard_values"] = winner_response.model_dump()["discard_values"]
            stats["n_kept"] = self.apply_thresholds(
                pareto_front, winner_response.discard_values
            ).height
            stats["filter_valid"] = True
        recipe_id_row = pareto_front.filter(pl.col("RecipeID") == winner)
        return recipe_id_row, stats

    def pareto_to_json(self, pareto_front: pl.DataFrame) -> str:
        """Convert the Pareto front to JSON text.

        Parameters:
            pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes.

        Returns:
            pareto_front_json (str): JSON list of recipes, each including its "RecipeID".
        """
        pareto_front_json = json.dumps(
            pareto_front.to_dicts(), indent=2, ensure_ascii=False
        )
        return pareto_front_json

    def build_prompt(
        self,
        prompt_instructions: str,
        pareto_front: pl.DataFrame,
        column_labels: List[str],
        experiments: Optional[pl.DataFrame] = None,
        decimals: int = 2,
    ) -> str:
        """Builds the prompt to be passed into the LLM. Combines prompt instructions
        with the Pareto front converted into JSON text. Only the RecipeID, the input
        columns and the rounded objective columns are passed to the LLM.

        Parameters:
            prompt_instructions (str): Instructions for the LLM taken from the prompt
                config file.
            pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes.
            column_labels (List[str]): Column labels from Investigation Space.
            experiments (Optional[pl.DataFrame]): Experiments performed so far. If
                given, they are added before the Pareto front with their inputs
                rounded to ``decimals`` and their measured outputs to
                ``mean_step`` when it is set, matching the front.
            decimals (int): Number of decimals the recipe inputs are rounded to.
                Objectives and measured outputs use the steps above instead.

        Returns:
            prompt (str): Built prompt to be passed into the LLM.
        """
        objective_cols = self.objective_columns(pareto_front)
        prompt_front = pareto_front.select(
            ["RecipeID", *column_labels, *objective_cols]
        ).with_columns(
            [self.round_objective(pl.col(col), col, decimals) for col in objective_cols]
        )
        if experiments is None:
            return prompt_instructions + "\n\n" + self.pareto_to_json(prompt_front)

        if self.mean_step:
            outputs = [col for col in experiments.columns if col not in column_labels]
            prompt_experiments = experiments.with_columns(
                pl.col(pl.Float32, pl.Float64).exclude(outputs).round(decimals),
                *[self.round_to_step(pl.col(col), self.mean_step) for col in outputs],
            )
        else:
            prompt_experiments = experiments.with_columns(
                pl.col(pl.Float32, pl.Float64).round(decimals)
            )
        return (
            prompt_instructions
            + "\n\nPerformed experiments:\n"
            + self.pareto_to_json(prompt_experiments)
            + "\n\nPareto front:\n"
            + self.pareto_to_json(prompt_front)
        )

    def parse_answer(
        self,
        answer: str,
        valid_ids: List[int],
        pareto_front: pl.DataFrame,
        column_labels: List[str],
        response_model: Type[BaseModel] = LLMResponse,
    ) -> Tuple[Optional[Any], bool]:
        """Parse an answer and check it matches a recipe on the Pareto front.
        If the answer also sets thresholds, they must be valid and the picked
        recipe must lie inside them.

        Parameters:
            answer (str): Raw text answer, expected to match ``response_model``.
            valid_ids (List[int]): Recipe IDs on the Pareto front.
            pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes.
            column_labels (List[str]): Column labels from Investigation Space.
            response_model (Type[BaseModel]): Format of the answer,
                ``LLMResponse`` or ``LLMFilterPickResponse``.

        Returns:
            response (Optional[Any]): The parsed answer, or None if the
                answer is malformed.
            valid (bool): Whether the answer is valid.
        """
        valid = True

        try:
            response: Any = response_model.model_validate_json(answer)
        except ValidationError:
            valid = False
            log.warning("Could not parse LLM answer: %s", answer)
            return None, valid

        if response.recipe_id not in valid_ids:
            valid = False
            log.warning(
                "LLM picked recipe %d, which is not on the Pareto front.",
                response.recipe_id,
            )
            return response, valid

        if set(response.candidate_points) != set(column_labels):
            valid = False
            log.warning(
                "Candidate point labels %s do not match investigation space labels.",
                list(response.candidate_points),
            )
            return response, valid

        row = pareto_front.filter(pl.col("RecipeID") == response.recipe_id).row(
            0, named=True
        )
        for col in column_labels:
            if not math.isclose(response.candidate_points[col], row[col], abs_tol=1e-6):
                valid = False
                log.warning(
                    "LLM value for %s does not match recipe %d.",
                    col,
                    response.recipe_id,
                )
                return response, valid

        if "discard_values" in response_model.model_fields:
            if not self.check_thresholds(
                response.discard_values, self.objective_columns(pareto_front)
            ):
                return response, False
            kept = self.apply_thresholds(pareto_front, response.discard_values)
            if response.recipe_id not in kept["RecipeID"].to_list():
                log.warning(
                    "LLM picked recipe %d, which its own thresholds discard.",
                    response.recipe_id,
                )
                return response, False

        return response, valid

    def filter_front(
        self,
        pareto_front: pl.DataFrame,
        prompt_instructions: str,
        column_labels: List[str],
        ask: Callable[[str], str],
        *,
        max_calls: int = 1,
        experiments: Optional[pl.DataFrame] = None,
    ) -> Tuple[pl.DataFrame, Dict[str, Any]]:
        """Lets a filter agent set discard thresholds on the Pareto front. The LLM
        is asked until it gives valid thresholds that keep at least one recipe, or
        "max_calls" is reached. If no valid thresholds are given, the full front
        is returned.

        Parameters:
            pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes.
            prompt_instructions (str): Instructions for the filter agent.
            column_labels (List[str]): Column labels from Investigation Space.
            ask (Callable[[str], str]): Function that sends a prompt to the model and
                returns its text answer, expected to match ``LLMFilterResponse``.
            max_calls (int): Maximum number of times the LLM is asked.
            experiments (Optional[pl.DataFrame]): Experiments performed so far.

        Returns:
            kept (pl.DataFrame): The recipes inside the thresholds, or the full
                (de-duplicated) front if the thresholds were invalid.
            stats (Dict[str, Any]): Dictionary containing the filter statistics.
        """
        pareto_front = pareto_front.unique(
            subset=column_labels, keep="first", maintain_order=True
        )
        stats: Dict[str, Any] = {
            "n_calls": 0,
            "n_invalid": 0,
            "response": [],
            "discard_values": None,
            "n_front": pareto_front.height,
            "n_kept": pareto_front.height,
            "filter_valid": False,
        }
        objective_cols = self.objective_columns(pareto_front)
        prompt = self.build_prompt(
            prompt_instructions, pareto_front, column_labels, experiments=experiments
        )

        while stats["n_calls"] < max_calls:
            answer = ask(prompt)
            stats["n_calls"] += 1
            try:
                response = LLMFilterResponse.model_validate_json(answer)
            except ValidationError:
                log.warning("Could not parse filter answer: %s", answer)
                response = None

            kept = None
            if response is not None and self.check_thresholds(
                response.discard_values, objective_cols
            ):
                kept = self.apply_thresholds(pareto_front, response.discard_values)
                if kept.height == 0:
                    log.warning("Filter thresholds discard every recipe.")
                    kept = None

            stats["response"].append(
                {
                    "reasoning": None if response is None else response.reasoning,
                    "discard_values": (
                        None
                        if response is None
                        else response.model_dump()["discard_values"]
                    ),
                    "valid": kept is not None,
                    "raw_answer": answer,
                }
            )
            if kept is None or response is None:
                stats["n_invalid"] += 1
                continue

            stats["discard_values"] = response.model_dump()["discard_values"]
            stats["n_kept"] = kept.height
            stats["filter_valid"] = True
            log.info("Filter kept %d of %d recipes.", kept.height, pareto_front.height)
            return kept, stats

        log.info("No valid filter thresholds. Using the full Pareto front.")
        return pareto_front, stats

    def round_to_step(self, expr: pl.Expr, step: int) -> pl.Expr:
        """Round a column to the nearest multiple of ``step``, as whole numbers.

        Parameters:
            expr (pl.Expr): Expression of the column to round.
            step (int): Step to round to, ``mean_step`` or ``std_step``.

        Returns:
            rounded (pl.Expr): The rounded column, written without decimals.
        """
        return ((expr / step).round(0) * step).cast(pl.Int64)

    def round_objective(self, expr: pl.Expr, column: str, decimals: int) -> pl.Expr:
        """Round an objective column for the prompt: μ to ``mean_step``, σ to
        ``std_step``, and any other objective to ``decimals``. A step set to
        None leaves that column at ``decimals`` too.

        Parameters:
            expr (pl.Expr): Expression of the objective column.
            column (str): Name of the objective column.
            decimals (int): Number of decimals used when the column is neither.

        Returns:
            rounded (pl.Expr): The rounded column, as whole numbers for μ and σ
                while their steps are set.
        """
        if "μ(" in column and self.mean_step:
            return self.round_to_step(expr, self.mean_step)
        if "σ(" in column and self.std_step:
            return self.round_to_step(expr, self.std_step)
        return expr.round(decimals)

    def objective_columns(self, pareto_front: pl.DataFrame) -> List[str]:
        """Return the objective columns of the Pareto front (those starting with "obj")."""
        return [col for col in pareto_front.columns if col.startswith("obj")]

    def check_thresholds(
        self, discard_values: Dict[str, Bounds], objective_cols: List[str]
    ) -> bool:
        """Check that thresholds only use objective columns and that min <= max.

        Parameters:
            discard_values (Dict[str, Bounds]): Thresholds per objective column.
            objective_cols (List[str]): Objective columns of the Pareto front.

        Returns:
            valid (bool): Whether the thresholds can be applied.
        """
        for column, bounds in discard_values.items():
            if column not in objective_cols:
                log.warning("Threshold column %s is not an objective column.", column)
                return False
            if (
                bounds.min is not None
                and bounds.max is not None
                and bounds.min > bounds.max
            ):
                log.warning("Threshold for %s has min > max.", column)
                return False
        return True

    def apply_thresholds(
        self, pareto_front: pl.DataFrame, discard_values: Dict[str, Bounds]
    ) -> pl.DataFrame:
        """Keep only the recipes inside the thresholds, like ``discard_regions``
        (a recipe is kept if value >= min and value <= max). The values are
        compared as rounded in the prompt, since the thresholds are set on those.

        Parameters:
            pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes.
            discard_values (Dict[str, Bounds]): Thresholds per objective column.

        Returns:
            kept (pl.DataFrame): The recipes inside all thresholds.
        """
        kept = pareto_front
        for column, bounds in discard_values.items():
            shown = self.round_objective(pl.col(column), column, decimals=2)
            if bounds.min is not None:
                kept = kept.filter(shown >= bounds.min)
            if bounds.max is not None:
                kept = kept.filter(shown <= bounds.max)
        return kept

    def pick_majority(self, votes: List[int], threshold: float) -> Optional[int]:
        """Return the most common recipe ID if it got enough of the votes.

        Parameters:
            votes (List[int]): Valid recipe IDs picked by the LLM.
            threshold (float): Fraction of the votes the winner needs.

        Returns:
            winner (Optional[int]): The winning recipe ID, or None if there is no
                consensus.
        """
        counts = Counter(votes)
        if not counts:
            return None
        winner, n_votes = counts.most_common(1)[0]
        if n_votes / len(votes) < threshold:
            return None
        return winner
