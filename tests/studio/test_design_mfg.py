"""Tests for the design-space embedding and the manufacturing helpers."""

import numpy as np
import pandas as pd

from paretodo import OptimizationAxis, OptimizationProblem
from paretodo.studio import analysis as an
from paretodo.studio.embedding import embed, nearest_distance, normalise
from paretodo.studio.pages.manufacturing import utopia_distance
from paretodo.studio.worker import manufacturing_problem


def test_normalise_uses_space_bounds():
    """Inputs are scaled with the investigation-space bounds, not the data range."""
    x = np.array([[30.0, 6.0], [40.0, 8.0]])
    out = normalise(x, [(20.0, 40.0), (6.0, 8.0)])
    assert np.allclose(out, [[0.5, 0.0], [1.0, 1.0]])


def test_embed_shapes_and_cache():
    """t-SNE and PCA return one 2-D point per recipe; t-SNE is cached."""
    rng = np.random.default_rng(1)
    x = rng.random((30, 4))
    a = embed(x, "tsne", 10)
    assert a.shape == (30, 2)
    assert embed(x, "tsne", 10) is a
    assert embed(x, "pca").shape == (30, 2)
    assert embed(x[:2], "tsne").shape == (2, 2)  # too few points -> PCA


def test_nearest_distance():
    """Distance to the closest experiment."""
    pts = np.array([[0.0, 0.0], [1.0, 1.0]])
    ref = np.array([[0.0, 1.0]])
    assert np.allclose(nearest_distance(pts, ref), [1.0, 1.0])
    assert np.isnan(nearest_distance(pts, ref[:0])).all()


def test_manufacturing_problem_minimises_sigma():
    """Only σ axes flip to minimise; the original problem is untouched."""
    problem = OptimizationProblem(
        problem=[
            OptimizationAxis(
                var_name="y",
                minimize=False,
                optimization_type="objective",
                lower_bound=None,
                upper_bound=None,
            ),
            OptimizationAxis(
                var_name="y",
                minimize=False,
                optimization_type="standard_deviation",
                lower_bound=None,
                upper_bound=None,
            ),
        ]
    )
    mfg = manufacturing_problem(problem)
    assert [a.minimize for a in mfg.problem] == [False, True]
    assert [a.minimize for a in problem.problem] == [False, False]


def test_utopia_distance_prefers_balanced_recipe():
    """The recipe best in both scaled objectives is closest to utopia."""
    df = pd.DataFrame(
        {"obj:max(μ(y))": [1.0, 3.0, 2.9], "obj:min(σ(y))": [0.1, 1.0, 0.15]}
    )
    dist = utopia_distance(df, an.objectives(df))
    assert int(np.argmin(dist)) == 2


def test_explained_variance_ratios():
    """Ratios sum to one and the dominant direction comes first."""
    from paretodo.studio.embedding import explained_variance

    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(0, 5, 200), rng.normal(0, 1, 200)])
    ratios = explained_variance(x)
    assert np.isclose(ratios.sum(), 1.0) and ratios[0] > 0.9
