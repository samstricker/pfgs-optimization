"""Tests for LLMSelector."""

import json
from typing import Callable, Dict, List, Optional

import polars as pl
import pytest

from paretodo.selection.llm_selector import (
    LLMFilterPickResponse,
    LLMResponse,
    LLMSelector,
)

COLUMN_LABELS = ["temperature", "ph_value"]
VALID_IDS = [0, 1, 2]
RECIPE_POINTS = {
    0: {"temperature": 30.0, "ph_value": 6.0},
    1: {"temperature": 35.0, "ph_value": 6.5},
    2: {"temperature": 40.0, "ph_value": 7.0},
}


def make_ask(answers: List[str]) -> Callable[[str], str]:
    """Create a fake LLM that returns the given answers in order and records prompts."""
    remaining = iter(answers)
    prompts: List[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return next(remaining)

    ask.prompts = prompts
    return ask


def answer(recipe_id: int, points: Optional[Dict[str, float]] = None) -> str:
    """Format an answer the way the LLM is asked to, using the recipe's real values."""
    return json.dumps(
        {
            "reasoning": "Good trade-off.",
            "recipe_id": recipe_id,
            "candidate_points": (
                RECIPE_POINTS.get(recipe_id, RECIPE_POINTS[0])
                if points is None
                else points
            ),
        }
    )


@pytest.fixture(name="selector")
def fixture_selector():
    """Create an LLMSelector."""
    return LLMSelector()


@pytest.fixture(name="rounding_selector")
def fixture_rounding_selector():
    """Create an LLMSelector that rounds μ to the nearest 10 and σ to the nearest 1."""
    return LLMSelector(mean_step=10, std_step=1)


@pytest.fixture(name="pareto_front")
def fixture_pareto_front():
    """Create a small Pareto front with three recipes."""
    return pl.DataFrame(
        {
            "RecipeID": VALID_IDS,
            "temperature": [30.0, 35.0, 40.0],
            "ph_value": [6.0, 6.5, 7.0],
            "obj:max(μ(yield))": [1.0, 2.0, 3.0],
        }
    )


def test_pareto_to_json_contains_all_recipes(selector, pareto_front):
    """Every recipe and its RecipeID should be in the JSON."""
    recipes = json.loads(selector.pareto_to_json(pareto_front))

    assert [recipe["RecipeID"] for recipe in recipes] == VALID_IDS
    assert recipes[1]["temperature"] == 35.0


def test_pareto_to_json_keeps_special_characters(selector, pareto_front):
    """Column names should stay readable for the LLM, not be escaped."""
    assert "μ" in selector.pareto_to_json(pareto_front)


def test_build_prompt_puts_front_after_instructions(selector, pareto_front):
    """The prompt should be the instructions followed by the Pareto front."""
    prompt = selector.build_prompt("Pick a recipe.", pareto_front, COLUMN_LABELS)

    assert prompt.startswith("Pick a recipe.\n\n")
    recipes = json.loads(prompt.removeprefix("Pick a recipe.\n\n"))
    assert [recipe["RecipeID"] for recipe in recipes] == VALID_IDS


def test_build_prompt_keeps_only_needed_columns(selector, pareto_front):
    """Only RecipeID, inputs and objectives are sent. An objective that is neither
    a mean nor a standard deviation is rounded to 2 decimals."""
    front = pareto_front.with_columns(
        pl.lit(9.0).alias("side_product"),
        pl.Series("obj:max(yield)", [1.23456, 2.0, 3.0]),
    )

    prompt = selector.build_prompt("Pick.", front, COLUMN_LABELS)
    recipes = json.loads(prompt.removeprefix("Pick.\n\n"))

    assert list(recipes[0]) == [
        "RecipeID",
        "temperature",
        "ph_value",
        "obj:max(μ(yield))",
        "obj:max(yield)",
    ]
    assert recipes[0]["obj:max(yield)"] == 1.23


def test_parse_answer_valid(selector, pareto_front):
    """A correct answer is returned as a response and marked valid."""
    response, valid = selector.parse_answer(
        answer(1), VALID_IDS, pareto_front, COLUMN_LABELS
    )

    assert valid
    assert isinstance(response, LLMResponse)
    assert response.recipe_id == 1
    assert response.reasoning == "Good trade-off."


def test_parse_answer_ignores_key_order(selector, pareto_front):
    """The order of the candidate points does not matter."""
    points = {"ph_value": 6.5, "temperature": 35.0}

    _, valid = selector.parse_answer(
        answer(1, points), VALID_IDS, pareto_front, COLUMN_LABELS
    )

    assert valid


def test_parse_answer_id_not_on_front(selector, pareto_front):
    """An ID not on the Pareto front is returned but marked invalid."""
    response, valid = selector.parse_answer(
        answer(99), VALID_IDS, pareto_front, COLUMN_LABELS
    )

    assert not valid
    assert response.recipe_id == 99


@pytest.mark.parametrize(
    "points",
    [
        {"temperature": 35.0},
        {"temp": 35.0, "ph_value": 6.5},
        {"temperature": 35.0, "ph_value": 6.5, "purity": 1.0},
    ],
)
def test_parse_answer_wrong_labels(selector, pareto_front, points):
    """Missing, misspelled or extra labels make the answer invalid."""
    response, valid = selector.parse_answer(
        answer(1, points), VALID_IDS, pareto_front, COLUMN_LABELS
    )

    assert not valid
    assert response.recipe_id == 1


@pytest.mark.parametrize(
    "points",
    [
        {"temperature": 99.0, "ph_value": 6.5},
        {"temperature": 35.0, "ph_value": 9.9},
    ],
)
def test_parse_answer_wrong_values(selector, pareto_front, points):
    """A wrong value in any column makes the answer invalid."""
    response, valid = selector.parse_answer(
        answer(1, points), VALID_IDS, pareto_front, COLUMN_LABELS
    )

    assert not valid
    assert response.recipe_id == 1


@pytest.mark.parametrize(
    "bad_answer",
    [
        "garbage",
        "",
        "[1, 2]",
        '{"wrong_key": 1}',
        '{"recipe_id": 1}',
        '{"reasoning": "x", "recipe_id": "abc", "candidate_points": {}}',
        '{"reasoning": "x", "recipe_id": 1, "candidate_points": [35.0, 6.5]}',
        '{"reasoning": "cut off", "recipe_id": 1, "candi',
    ],
)
def test_parse_answer_malformed(selector, pareto_front, bad_answer):
    """An answer in the wrong format gives no response and is marked invalid."""
    assert selector.parse_answer(
        bad_answer, VALID_IDS, pareto_front, COLUMN_LABELS
    ) == (None, False)


def test_pick_majority_returns_winner(selector):
    """The most common ID wins if it reaches the threshold."""
    assert selector.pick_majority([1, 1, 1, 2], threshold=0.5) == 1


def test_pick_majority_exactly_at_threshold(selector):
    """Reaching the threshold exactly is enough."""
    assert selector.pick_majority([1, 1, 2, 3], threshold=0.5) == 1


def test_pick_majority_below_threshold(selector):
    """No winner if the most common ID is below the threshold."""
    assert selector.pick_majority([1, 2, 3, 4], threshold=0.5) is None


def test_pick_majority_no_votes(selector):
    """No winner without votes."""
    assert selector.pick_majority([], threshold=0.5) is None


def test_select_recipes_returns_winning_row(selector, pareto_front):
    """A unanimous LLM returns the full row of the chosen recipe."""
    ask = make_ask([answer(2)] * 5)

    selected, stats = selector.select_recipes(
        pareto_front, "Pick a recipe.", COLUMN_LABELS, ask, n_votes=5
    )

    assert selected is not None
    assert selected.to_dicts() == [
        {
            "RecipeID": 2,
            "temperature": 40.0,
            "ph_value": 7.0,
            "obj:max(μ(yield))": 3.0,
        }
    ]
    assert stats["n_calls"] == 5
    assert stats["n_invalid"] == 0
    assert stats["votes"] == [2] * 5


def test_select_recipes_sends_prompt_with_front(selector, pareto_front):
    """The LLM receives the instructions together with the Pareto front."""
    ask = make_ask([answer(0)] * 3)

    selector.select_recipes(
        pareto_front, "Pick a recipe.", COLUMN_LABELS, ask, n_votes=3
    )

    assert ask.prompts[0] == selector.build_prompt(
        "Pick a recipe.", pareto_front, COLUMN_LABELS
    )


def test_select_recipes_retries_invalid_answers(selector, pareto_front):
    """Invalid answers, including malformed ones, are retried until enough votes."""
    ask = make_ask([answer(1), answer(99), answer(1), "garbage", answer(1)])

    selected, stats = selector.select_recipes(
        pareto_front, "Pick a recipe.", COLUMN_LABELS, ask, n_votes=3
    )

    assert selected is not None
    assert selected["RecipeID"].to_list() == [1]
    assert stats["n_calls"] == 5
    assert stats["n_invalid"] == 2
    assert stats["votes"] == [1, 1, 1]


def test_select_recipes_records_every_response(selector, pareto_front):
    """Each call is recorded with its ID, reasoning, validity and raw answer."""
    ask = make_ask([answer(99), "garbage", answer(1)])

    _, stats = selector.select_recipes(
        pareto_front, "Pick a recipe.", COLUMN_LABELS, ask, n_votes=1
    )

    assert stats["response"] == [
        {
            "recipe_id": 99,
            "reasoning": "Good trade-off.",
            "valid": False,
            "raw_answer": answer(99),
        },
        {
            "recipe_id": None,
            "reasoning": None,
            "valid": False,
            "raw_answer": "garbage",
        },
        {
            "recipe_id": 1,
            "reasoning": "Good trade-off.",
            "valid": True,
            "raw_answer": answer(1),
        },
    ]


def test_select_recipes_stats_are_json_serializable(selector, pareto_front):
    """The stats are saved to MLflow as JSON."""
    ask = make_ask([answer(99), "garbage", answer(1)])

    _, stats = selector.select_recipes(
        pareto_front, "Pick a recipe.", COLUMN_LABELS, ask, n_votes=1
    )

    assert json.loads(json.dumps(stats)) == stats


def test_select_recipes_stops_at_max_calls(selector, pareto_front):
    """The LLM is not asked more than max_calls times."""
    ask = make_ask(["garbage"] * 100)

    selected, stats = selector.select_recipes(
        pareto_front, "Pick a recipe.", COLUMN_LABELS, ask, n_votes=3, max_calls=7
    )

    assert selected is None
    assert stats["n_calls"] == 7
    assert stats["n_invalid"] == 7
    assert stats["votes"] == []


def test_select_recipes_no_consensus(selector, pareto_front):
    """Enough valid votes but no majority returns None."""
    ask = make_ask([answer(0), answer(1), answer(2), answer(0)])

    selected, stats = selector.select_recipes(
        pareto_front,
        "Pick a recipe.",
        COLUMN_LABELS,
        ask,
        n_votes=4,
        threshold=0.75,
    )

    assert selected is None
    assert stats["votes"] == [0, 1, 2, 0]


def test_select_recipes_removes_duplicate_points(selector, pareto_front):
    """Duplicate points are sent once, keeping the first RecipeID."""
    duplicate = pareto_front.filter(pl.col("RecipeID") == 1).with_columns(
        pl.lit(3, dtype=pl.Int64).alias("RecipeID")
    )
    front = pl.concat([pareto_front, duplicate])
    ask = make_ask([answer(1)] * 2)

    selected, _ = selector.select_recipes(
        front, "Pick a recipe.", COLUMN_LABELS, ask, n_votes=2
    )
    recipes = json.loads(ask.prompts[0].removeprefix("Pick a recipe.\n\n"))

    assert [recipe["RecipeID"] for recipe in recipes] == VALID_IDS
    assert selected["RecipeID"].to_list() == [1]


def test_select_recipes_duplicate_id_is_invalid(selector, pareto_front):
    """The RecipeID of a removed duplicate is not a valid answer."""
    duplicate = pareto_front.filter(pl.col("RecipeID") == 1).with_columns(
        pl.lit(3, dtype=pl.Int64).alias("RecipeID")
    )
    front = pl.concat([pareto_front, duplicate])
    ask = make_ask([answer(3, RECIPE_POINTS[1])])

    _, stats = selector.select_recipes(
        front, "Pick a recipe.", COLUMN_LABELS, ask, n_votes=1, max_calls=1
    )

    assert stats["n_invalid"] == 1


@pytest.mark.parametrize(
    "answers, n_votes, threshold, outcome",
    [
        ([answer(1)] * 2, 2, 0.5, "selected"),
        (["garbage"] * 2, 2, 0.5, "not_enough_votes"),
        ([answer(0), answer(1)], 2, 0.75, "no_majority"),
    ],
)
def test_select_recipes_records_outcome(
    selector, pareto_front, answers, n_votes, threshold, outcome
):
    """The stats say whether a recipe was selected, and if not, why."""
    _, stats = selector.select_recipes(
        pareto_front,
        "Pick a recipe.",
        COLUMN_LABELS,
        make_ask(answers),
        n_votes=n_votes,
        max_calls=2,
        threshold=threshold,
    )

    assert stats["outcome"] == outcome


def test_build_prompt_without_experiments_has_no_sections(selector, pareto_front):
    """Without experiments, the prompt is the instructions plus the front only."""
    prompt = selector.build_prompt("Pick one.", pareto_front, COLUMN_LABELS)
    assert "Performed experiments:" not in prompt
    assert "Pareto front:" not in prompt


def test_build_prompt_adds_rounded_experiments_before_front(
    rounding_selector, pareto_front
):
    """Experiments are added before the Pareto front, with their inputs rounded to
    2 decimals and their measured outputs to the nearest 10, as on the front."""
    experiments = pl.DataFrame(
        {"temperature": [30.123456], "ph_value": [7.0], "yield": [2462.37]}
    )
    prompt = rounding_selector.build_prompt(
        "Pick one.", pareto_front, COLUMN_LABELS, experiments=experiments
    )
    assert prompt.index("Performed experiments:") < prompt.index("Pareto front:")
    assert "30.12" in prompt and "30.123456" not in prompt
    assert '"yield": 2460' in prompt and "2462" not in prompt


def test_select_recipes_sends_experiments_to_llm(selector, pareto_front):
    """The prompt the LLM receives contains the performed experiments."""
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return answer(0)

    experiments = pl.DataFrame({"temperature": [31.0], "ph_value": [6.5]})
    selector.select_recipes(
        pareto_front,
        "Pick one.",
        COLUMN_LABELS,
        ask,
        n_votes=1,
        max_calls=1,
        threshold=0,
        experiments=experiments,
    )
    assert "Performed experiments:" in prompts[0]


def test_build_prompt_rounds_mean_to_10_and_std_to_1(rounding_selector):
    """μ is shown to the nearest 10 and σ to the nearest 1, both without decimals.
    The recipe inputs keep the values they have on the front."""
    front = pl.DataFrame(
        {
            "RecipeID": [0],
            "temperature": [34.0],
            "ph_value": [7.45],
            "obj:max(μ(product_concentration))": [2462.37],
            "obj:max(σ(product_concentration))": [57.42],
        }
    )
    prompt = rounding_selector.build_prompt("Pick.", front, COLUMN_LABELS)

    assert '"obj:max(μ(product_concentration))": 2460' in prompt
    assert '"obj:max(σ(product_concentration))": 57' in prompt
    assert "2462" not in prompt and "57.42" not in prompt
    assert '"temperature": 34.0' in prompt and '"ph_value": 7.45' in prompt


def test_build_prompt_without_steps_keeps_decimals(selector):
    """Without steps μ, σ and the measured outputs keep the prompt's 2 decimals."""
    front = pl.DataFrame(
        {
            "RecipeID": [0],
            "temperature": [34.0],
            "ph_value": [7.45],
            "obj:max(μ(product_concentration))": [2462.371],
            "obj:max(σ(product_concentration))": [57.428],
        }
    )
    experiments = pl.DataFrame(
        {"temperature": [30.123456], "ph_value": [7.0], "yield": [2462.371]}
    )
    prompt = selector.build_prompt(
        "Pick.", front, COLUMN_LABELS, experiments=experiments
    )

    assert '"obj:max(μ(product_concentration))": 2462.37' in prompt
    assert '"obj:max(σ(product_concentration))": 57.43' in prompt
    assert '"yield": 2462.37' in prompt and '"temperature": 30.12' in prompt


def test_build_prompt_leaves_the_front_unchanged(rounding_selector):
    """Only the prompt text is rounded. The Pareto front itself keeps its values,
    so the picked recipe is still matched against the real objectives."""
    front = pl.DataFrame(
        {
            "RecipeID": [0],
            "temperature": [34.0],
            "ph_value": [7.45],
            "obj:max(μ(product_concentration))": [2462.37],
            "obj:max(σ(product_concentration))": [57.42],
        }
    )
    rounding_selector.build_prompt("Pick.", front, COLUMN_LABELS)

    assert front["obj:max(μ(product_concentration))"].to_list() == [2462.37]
    assert front["obj:max(σ(product_concentration))"].to_list() == [57.42]


def test_thresholds_use_the_values_shown_in_the_prompt(rounding_selector):
    """A recipe shown as μ = 2460 is inside "μ >= 2460", even though its real μ is
    2456.2, so picking it is valid. The kept recipe keeps its real values."""
    mean = "obj:max(μ(product_concentration))"
    front = pl.DataFrame(
        {
            "RecipeID": [0, 1],
            "temperature": [34.0, 36.0],
            "ph_value": [7.45, 7.0],
            mean: [2456.2, 2100.0],
            "obj:max(σ(product_concentration))": [57.4, 80.0],
        }
    )
    llm_answer = json.dumps(
        {
            "reasoning": "Highest mean.",
            "discard_values": {mean: {"min": 2460}},
            "recipe_id": 0,
            "candidate_points": {"temperature": 34.0, "ph_value": 7.45},
        }
    )

    _, valid = rounding_selector.parse_answer(
        llm_answer, [0, 1], front, COLUMN_LABELS, LLMFilterPickResponse
    )
    kept = rounding_selector.apply_thresholds(
        front, LLMFilterPickResponse.model_validate_json(llm_answer).discard_values
    )

    assert valid
    assert kept["RecipeID"].to_list() == [0]
    assert kept[mean].to_list() == [2456.2]
