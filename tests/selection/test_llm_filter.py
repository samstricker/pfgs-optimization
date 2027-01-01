"""Tests for the LLM discard-threshold filtering."""

import json
from typing import Any, Callable, Dict, List, Optional

import polars as pl
import pytest

from paretodo.selection.llm_selector import (
    Bounds,
    LLMFilterPickResponse,
    LLMReviewResponse,
    LLMSelector,
)

COLUMN_LABELS = ["temperature", "ph_value"]
MEAN = "obj:max(μ(yield))"
STD = "obj:max(σ(yield))"
VALID_IDS = [0, 1, 2]
RECIPE_POINTS = {
    0: {"temperature": 30.0, "ph_value": 6.0},
    1: {"temperature": 35.0, "ph_value": 6.5},
    2: {"temperature": 40.0, "ph_value": 7.0},
}


def make_ask(answers: List[str]) -> Callable[[str], str]:
    """Create a fake LLM that returns the given answers in order."""
    remaining = iter(answers)

    def ask(prompt: str) -> str:  # pylint: disable=unused-argument
        return next(remaining)

    return ask


def thresholds_answer(
    discard_values: Dict[str, Any], recipe_id: Optional[int] = None
) -> str:
    """Format a filter answer, or a filter-and-pick answer if recipe_id is given."""
    answer: Dict[str, Any] = {
        "reasoning": "Keep the best.",
        "discard_values": discard_values,
    }
    if recipe_id is not None:
        answer["recipe_id"] = recipe_id
        answer["candidate_points"] = RECIPE_POINTS[recipe_id]
    return json.dumps(answer)


@pytest.fixture(name="selector")
def fixture_selector():
    """Create an LLMSelector."""
    return LLMSelector()


@pytest.fixture(name="pareto_front")
def fixture_pareto_front():
    """Create a small Pareto front with a mean and a standard deviation column."""
    return pl.DataFrame(
        {
            "RecipeID": VALID_IDS,
            "temperature": [30.0, 35.0, 40.0],
            "ph_value": [6.0, 6.5, 7.0],
            MEAN: [1000.0, 2000.0, 3000.0],
            STD: [30.0, 20.0, 10.0],
        }
    )


def test_apply_thresholds_keeps_inside_values(selector, pareto_front):
    """Recipes with value >= min and <= max are kept, limits included."""
    kept = selector.apply_thresholds(
        pareto_front, {MEAN: Bounds(min=2000.0), STD: Bounds(max=20.0)}
    )

    assert kept["RecipeID"].to_list() == [1, 2]


def test_apply_thresholds_no_limits_keeps_all(selector, pareto_front):
    """Null limits keep every recipe."""
    kept = selector.apply_thresholds(pareto_front, {MEAN: Bounds(), STD: Bounds()})

    assert kept.height == pareto_front.height


@pytest.mark.parametrize(
    "discard_values, valid",
    [
        ({MEAN: Bounds(min=1000.0, max=2000.0)}, True),
        ({}, True),
        ({MEAN: Bounds(min=3000.0, max=2000.0)}, False),
        ({"temperature": Bounds(min=30.0)}, False),
        ({"obj:max(μ(titre))": Bounds(min=1.0)}, False),
    ],
)
def test_check_thresholds(selector, discard_values, valid):
    """Only objective columns with min <= max are accepted."""
    assert selector.check_thresholds(discard_values, [MEAN, STD]) == valid


def test_parse_answer_filter_pick_inside_thresholds(selector, pareto_front):
    """A pick that its own thresholds keep is valid."""
    response, valid = selector.parse_answer(
        thresholds_answer({MEAN: {"min": 2000.0, "max": None}}, recipe_id=2),
        VALID_IDS,
        pareto_front,
        COLUMN_LABELS,
        response_model=LLMFilterPickResponse,
    )

    assert valid
    assert response.discard_values[MEAN].min == 2000.0


def test_parse_answer_filter_pick_outside_thresholds(selector, pareto_front):
    """A pick that its own thresholds discard is invalid."""
    _, valid = selector.parse_answer(
        thresholds_answer({MEAN: {"min": 2000.0, "max": None}}, recipe_id=0),
        VALID_IDS,
        pareto_front,
        COLUMN_LABELS,
        response_model=LLMFilterPickResponse,
    )

    assert not valid


def test_parse_answer_filter_pick_bad_column(selector, pareto_front):
    """Thresholds on a column that is not an objective make the answer invalid."""
    _, valid = selector.parse_answer(
        thresholds_answer({"temperature": {"min": 0.0, "max": None}}, recipe_id=1),
        VALID_IDS,
        pareto_front,
        COLUMN_LABELS,
        response_model=LLMFilterPickResponse,
    )

    assert not valid


def test_parse_answer_filter_pick_missing_thresholds(selector, pareto_front):
    """A plain pick answer does not match the filter-and-pick format."""
    answer = json.dumps(
        {"reasoning": "x", "recipe_id": 1, "candidate_points": RECIPE_POINTS[1]}
    )

    assert selector.parse_answer(
        answer,
        VALID_IDS,
        pareto_front,
        COLUMN_LABELS,
        response_model=LLMFilterPickResponse,
    ) == (None, False)


def test_select_recipes_filter_pick_stats(selector, pareto_front):
    """The winning answer's thresholds and the number kept are recorded."""
    ask = make_ask([thresholds_answer({MEAN: {"min": 2000.0, "max": None}}, 2)])

    selected, stats = selector.select_recipes(
        pareto_front,
        "Filter and pick.",
        COLUMN_LABELS,
        ask,
        n_votes=1,
        max_calls=1,
        threshold=0,
        response_model=LLMFilterPickResponse,
    )

    assert selected["RecipeID"].to_list() == [2]
    assert stats["filter_valid"]
    assert stats["n_front"] == 3
    assert stats["n_kept"] == 2
    assert stats["discard_values"] == {MEAN: {"min": 2000.0, "max": None}}
    assert stats["response"][0]["discard_values"] == stats["discard_values"]


def test_select_recipes_filter_pick_inconsistent(selector, pareto_front):
    """An inconsistent answer gives no pick, so the run falls back."""
    ask = make_ask([thresholds_answer({MEAN: {"min": 2000.0, "max": None}}, 0)])

    selected, stats = selector.select_recipes(
        pareto_front,
        "Filter and pick.",
        COLUMN_LABELS,
        ask,
        n_votes=1,
        max_calls=1,
        threshold=0,
        response_model=LLMFilterPickResponse,
    )

    assert selected is None
    assert not stats["filter_valid"]
    assert stats["n_invalid"] == 1


def test_select_recipes_plain_pick_has_no_filter_stats(selector, pareto_front):
    """The default pick mode keeps its old stats keys."""
    answer = json.dumps(
        {"reasoning": "x", "recipe_id": 1, "candidate_points": RECIPE_POINTS[1]}
    )

    _, stats = selector.select_recipes(
        pareto_front,
        "Pick.",
        COLUMN_LABELS,
        make_ask([answer]),
        n_votes=1,
        max_calls=1,
        threshold=0,
    )

    assert "filter_valid" not in stats
    assert "discard_values" not in stats["response"][0]


def test_filter_front_keeps_recipes(selector, pareto_front):
    """Valid thresholds return the kept recipes and the filter statistics."""
    ask = make_ask([thresholds_answer({STD: {"min": None, "max": 20.0}})])

    kept, stats = selector.filter_front(pareto_front, "Filter.", COLUMN_LABELS, ask)

    assert kept["RecipeID"].to_list() == [1, 2]
    assert stats["filter_valid"]
    assert stats["n_kept"] == 2
    assert stats["n_calls"] == 1


@pytest.mark.parametrize(
    "bad_answer",
    [
        "garbage",
        "",
        thresholds_answer({MEAN: {"min": 10000.0, "max": None}}),
        thresholds_answer({MEAN: {"min": 3000.0, "max": 1000.0}}),
        thresholds_answer({"ph_value": {"min": 6.5, "max": None}}),
    ],
)
def test_filter_front_invalid_uses_full_front(selector, pareto_front, bad_answer):
    """Malformed thresholds, or ones that keep nothing, return the full front."""
    kept, stats = selector.filter_front(
        pareto_front, "Filter.", COLUMN_LABELS, make_ask([bad_answer])
    )

    assert kept.height == pareto_front.height
    assert not stats["filter_valid"]
    assert stats["n_invalid"] == 1


def test_filter_front_retries_until_valid(selector, pareto_front):
    """An invalid answer is retried while calls are left."""
    ask = make_ask(["garbage", thresholds_answer({MEAN: {"min": 3000.0, "max": None}})])

    kept, stats = selector.filter_front(
        pareto_front, "Filter.", COLUMN_LABELS, ask, max_calls=2
    )

    assert kept["RecipeID"].to_list() == [2]
    assert stats["n_calls"] == 2
    assert stats["n_invalid"] == 1


def test_two_agents_picker_sees_only_kept_recipes(selector, pareto_front):
    """The picker's prompt holds only the recipes the filter kept."""
    kept, _ = selector.filter_front(
        pareto_front,
        "Filter.",
        COLUMN_LABELS,
        make_ask([thresholds_answer({MEAN: {"min": 2000.0, "max": None}})]),
    )
    prompts: List[str] = []

    def pick_ask(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps(
            {"reasoning": "x", "recipe_id": 0, "candidate_points": RECIPE_POINTS[0]}
        )

    selected, stats = selector.select_recipes(
        kept, "Pick.", COLUMN_LABELS, pick_ask, n_votes=1, max_calls=1, threshold=0
    )

    front_ids = [
        r["RecipeID"] for r in json.loads(prompts[0].removeprefix("Pick.\n\n"))
    ]
    assert front_ids == [1, 2]
    assert selected is None
    assert stats["n_invalid"] == 1


def review_answer(recipe_id: int, accept: bool, feedback: str = "") -> str:
    """Format a picker answer that also reviews the filter."""
    return json.dumps(
        {
            "reasoning": "x",
            "recipe_id": recipe_id,
            "candidate_points": RECIPE_POINTS[recipe_id],
            "accept_filter": accept,
            "feedback": feedback,
        }
    )


@pytest.mark.parametrize("accept, feedback", [(True, ""), (False, "Keep more.")])
def test_select_recipes_review_records_decision(
    selector, pareto_front, accept, feedback
):
    """The winner's accept/reject decision and feedback are recorded."""
    selected, stats = selector.select_recipes(
        pareto_front,
        "Review and pick.",
        COLUMN_LABELS,
        make_ask([review_answer(1, accept, feedback)]),
        n_votes=1,
        max_calls=1,
        threshold=0,
        response_model=LLMReviewResponse,
    )

    assert selected["RecipeID"].to_list() == [1]
    assert stats["accept_filter"] is accept
    assert stats["feedback"] == feedback
    assert stats["response"][0]["accept_filter"] is accept


def test_select_recipes_review_missing_decision(selector, pareto_front):
    """A review answer without accept_filter is invalid."""
    answer = json.dumps(
        {"reasoning": "x", "recipe_id": 1, "candidate_points": RECIPE_POINTS[1]}
    )

    selected, stats = selector.select_recipes(
        pareto_front,
        "Review and pick.",
        COLUMN_LABELS,
        make_ask([answer]),
        n_votes=1,
        max_calls=1,
        threshold=0,
        response_model=LLMReviewResponse,
    )

    assert selected is None
    assert stats["accept_filter"] is None
