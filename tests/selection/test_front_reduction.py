"""Tests for the reduction of the Pareto front to a few recipes."""

from typing import List

import numpy as np
from numpy.typing import NDArray
import polars as pl
import pytest

from paretodo.selection.front_reduction import METHODS, FrontReducer

COLUMN_LABELS = ["temperature", "ph_value"]
MEAN = "obj:max(mu(yield))"
STD = "obj:max(sigma(yield))"
N_ROWS = 24


def inputs_of(front: pl.DataFrame) -> NDArray[np.float64]:
    """Return the input columns of a front as an array."""
    return front.select(COLUMN_LABELS).to_numpy().astype(np.float64)


def recipe_ids(front: pl.DataFrame) -> List[int]:
    """Return the RecipeIDs of a front."""
    return front["RecipeID"].to_list()


def smallest_gap(front: pl.DataFrame, full: pl.DataFrame) -> float:
    """Return the smallest distance between two recipes, in the design space of
    the full front, which is what a maximin design makes as large as it can."""
    low = inputs_of(full).min(axis=0)
    span = inputs_of(full).max(axis=0) - low
    points = (inputs_of(front) - low) / span
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


@pytest.fixture(name="reducer")
def fixture_reducer():
    """Create a FrontReducer."""
    return FrontReducer()


@pytest.fixture(name="pareto_front")
def fixture_pareto_front():
    """Create a Pareto front whose recipes lie on a curve, as the fronts NSGA-II
    returns do: neighbouring recipes are close together, and a higher mean comes
    with a lower standard deviation, along a curve rather than a straight line."""
    steps = np.linspace(0.0, 1.0, N_ROWS)
    return pl.DataFrame(
        {
            "RecipeID": list(range(N_ROWS)),
            "temperature": 30.0 + 10.0 * steps,
            "ph_value": 6.0 + 2.0 * steps**2,
            MEAN: 2000.0 + 500.0 * steps,
            STD: 300.0 - 200.0 * steps**3,
        }
    )


@pytest.mark.parametrize("method", METHODS)
def test_reduce_front_keeps_requested_number(reducer, pareto_front, method):
    """Every method keeps as many recipes as it was asked for."""
    reduced = reducer.reduce_front(pareto_front, COLUMN_LABELS, method=method, n=6)
    assert reduced.height == 6


@pytest.mark.parametrize("method", METHODS)
def test_reduce_front_keeps_whole_rows(reducer, pareto_front, method):
    """Every method keeps rows of the front itself, not made-up recipes."""
    reduced = reducer.reduce_front(pareto_front, COLUMN_LABELS, method=method, n=6)
    assert reduced.columns == pareto_front.columns
    for row in reduced.rows(named=True):
        original = pareto_front.row(
            by_predicate=pl.col("RecipeID") == row["RecipeID"], named=True
        )
        assert row == original


@pytest.mark.parametrize("method", METHODS)
def test_reduce_front_keeps_the_order_of_the_front(reducer, pareto_front, method):
    """Every method keeps the order the recipes had in the front, so the prompt
    lists them the same way whichever method made the selection."""
    reduced = reducer.reduce_front(pareto_front, COLUMN_LABELS, method=method, n=6)
    assert recipe_ids(reduced) == sorted(recipe_ids(reduced))


@pytest.mark.parametrize("method", METHODS)
def test_reduce_front_is_fixed_by_the_seed(reducer, pareto_front, method):
    """Reducing twice with the same seed keeps the same recipes."""
    first = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method=method, n=6, seed=3
    )
    second = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method=method, n=6, seed=3
    )
    assert recipe_ids(first) == recipe_ids(second)


@pytest.mark.parametrize("method", METHODS)
def test_reduce_front_leaves_a_small_front_alone(reducer, pareto_front, method):
    """A front with no more recipes than asked for is not reduced."""
    reduced = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method=method, n=N_ROWS + 5
    )
    assert reduced.height == N_ROWS


def test_reduce_front_drops_duplicate_recipes_first(reducer, pareto_front):
    """Repeated recipes do not take up room in the reduced front, so "n" counts
    distinct recipes, as it does in the selector itself."""
    doubled = pl.concat([pareto_front, pareto_front])
    reduced = reducer.reduce_front(doubled, COLUMN_LABELS, method="random", n=6)
    assert reduced.height == 6
    assert reduced.select(COLUMN_LABELS).n_unique() == 6


def test_reduce_front_rejects_an_unknown_method(reducer, pareto_front):
    """A method that does not exist raises, instead of quietly doing something."""
    with pytest.raises(ValueError, match="Unsupported reduction method"):
        reducer.reduce_front(pareto_front, COLUMN_LABELS, method="pca", n=6)


@pytest.mark.parametrize("n", [0, -1])
def test_reduce_front_rejects_a_front_of_no_recipes(reducer, pareto_front, n):
    """Asking for no recipes raises, rather than returning an empty front that
    would send the selector to its fallback for a reason that is hard to trace."""
    with pytest.raises(ValueError, match="Cannot reduce a front"):
        reducer.reduce_front(pareto_front, COLUMN_LABELS, method="random", n=n)


def test_random_follows_the_seed(reducer, pareto_front):
    """A different seed draws a different random subset."""
    first = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method="random", n=6, seed=0
    )
    second = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method="random", n=6, seed=1
    )
    assert recipe_ids(first) != recipe_ids(second)


def test_objective_spread_shows_both_ends_of_every_objective(reducer, pareto_front):
    """Spreading over the objectives shows the ends of both of them: the highest
    and lowest mean, and the highest and lowest standard deviation."""
    reduced = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method="objective_spread", n=10
    )
    for column in (MEAN, STD):
        assert reduced[column].max() == pareto_front[column].max()
        assert reduced[column].min() == pareto_front[column].min()


def test_objective_spread_splits_the_recipes_between_the_objectives(
    reducer, pareto_front
):
    """Ten recipes are five that span the mean and five that span the standard
    deviation. Each half covers nearly the whole range of its own objective; it
    can fall short of the very ends, because a recipe the other half already took
    is not taken twice."""
    indices = reducer.objective_spread(pareto_front, 10)
    assert len(indices) == 10
    halves = {MEAN: indices[:5], STD: indices[5:]}
    for column, half in halves.items():
        values = pareto_front[column].to_numpy()
        covered = values[half].max() - values[half].min()
        assert covered > 0.8 * (values.max() - values.min())


def test_objective_spread_keeps_no_recipe_twice(reducer, pareto_front):
    """A recipe picked for one objective is not picked again for the other, so
    the front really holds "n" different recipes."""
    indices = reducer.objective_spread(pareto_front, 10)
    assert len(set(indices)) == 10


def test_objective_spread_needs_objective_columns(reducer, pareto_front):
    """Spreading over the objective raises on a front that has no objectives."""
    front = pareto_front.drop(MEAN, STD)
    with pytest.raises(ValueError, match="no objective columns"):
        reducer.reduce_front(front, COLUMN_LABELS, method="objective_spread", n=6)


def test_design_spread_spreads_wider_than_a_random_subset(reducer, pareto_front):
    """The maximin design leaves a wider smallest gap between its recipes than a
    random subset of the same size, which is the point of the method."""
    spread = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method="design_spread", n=5
    )
    random = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method="random", n=5, seed=0
    )
    assert smallest_gap(spread, pareto_front) > smallest_gap(random, pareto_front)


def test_design_spread_needs_no_objectives(reducer, pareto_front):
    """The spread starts from the middle of the design space and grows by
    distances in it, so it never reads the objectives and also runs on a front
    that has no objective columns."""
    front = pareto_front.drop(MEAN, STD)
    reduced = reducer.reduce_front(front, COLUMN_LABELS, method="design_spread", n=5)
    assert reduced.height == 5


def test_design_spread_starts_from_the_middle_of_the_front(reducer, pareto_front):
    """The start is the most central recipe, not a random one, so the same front
    always gives the same spread."""
    inputs = reducer.normalise(inputs_of(pareto_front))
    distances = np.linalg.norm(inputs - inputs.mean(axis=0), axis=1)
    central = recipe_ids(pareto_front)[int(np.argmin(distances))]
    reduced = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method="design_spread", n=5
    )
    assert central in recipe_ids(reduced)


def test_kmeans_medoid_keeps_real_recipes(reducer, pareto_front):
    """The kept recipes are points of the front, not the cluster centres, which
    are averages of recipes that the Investigation Space need not allow."""
    reduced = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method="kmeans_medoid", n=6, seed=0
    )
    front_rows = {tuple(row) for row in inputs_of(pareto_front)}
    assert all(tuple(row) in front_rows for row in inputs_of(reduced))


def test_kmeans_medoid_covers_the_whole_front(reducer, pareto_front):
    """Every recipe on the front is close to one that was kept, so no part of the
    front goes unrepresented."""
    reduced = reducer.reduce_front(
        pareto_front, COLUMN_LABELS, method="kmeans_medoid", n=6, seed=0
    )
    low = inputs_of(pareto_front).min(axis=0)
    span = inputs_of(pareto_front).max(axis=0) - low
    points = (inputs_of(pareto_front) - low) / span
    kept = (inputs_of(reduced) - low) / span
    nearest = np.linalg.norm(points[:, None, :] - kept[None, :, :], axis=-1).min(axis=1)
    assert nearest.max() < 0.5


def test_normalise_scales_each_column_by_its_own_range(reducer):
    """Columns measured in different units come out on the same scale, so neither
    dominates a distance."""
    scaled = reducer.normalise(np.array([[30.0, 0.0], [40.0, 2.0]]))
    assert scaled.tolist() == [[0.0, 0.0], [1.0, 1.0]]


def test_normalise_leaves_a_constant_column_at_zero(reducer):
    """A column that does not vary across the front adds nothing to a distance,
    instead of dividing by a range of zero."""
    scaled = reducer.normalise(np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]))
    assert scaled[:, 0].tolist() == [0.0, 0.5, 1.0]
    assert scaled[:, 1].tolist() == [0.0, 0.0, 0.0]
