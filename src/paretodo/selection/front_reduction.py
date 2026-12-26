"""Module for reducing the Pareto front before it is shown to an LLM."""

import logging as log
from typing import List

import numpy as np
from numpy.typing import NDArray
import polars as pl
from scipy.cluster.vq import kmeans2

METHODS = ("random", "objective_spread", "kmeans_medoid", "design_spread")


class FrontReducer:
    """Reducer for Pareto fronts, keeping a few of the recipes on the front."""

    def reduce_front(
        self,
        pareto_front: pl.DataFrame,
        column_labels: List[str],
        *,
        method: str,
        n: int,
        seed: int = 0,
    ) -> pl.DataFrame:
        """Reduce the Pareto front to "n" recipes, since the front holds many
        near-identical ones and fills most of the prompt. "random" takes a random
        subset, the control; "objective_spread" splits them between the objectives to
        span the range of each; "kmeans_medoid" keeps one of every kind of recipe;
        "design_spread" keeps the recipes furthest from each other.

        Duplicates are dropped first, as ``LLMSelector`` drops them, so "n" counts
        distinct recipes and a smaller front is returned unchanged. The result is
        whole rows of the front, in the order the front had them.

        Parameters:
            pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes.
            column_labels (List[str]): Column labels from Investigation Space.
            method (str): Which recipes to keep, one of ``METHODS``.
            n (int): Number of recipes to keep.
            seed (int): Seed for "random" and "kmeans_medoid".

        Returns:
            reduced (pl.DataFrame): The kept recipes.

        Raises:
            ValueError: If "method" is unknown, "n" is below 1, or the method needs
                objective columns and the front has none.
        """
        if method not in METHODS:
            raise ValueError(f"Unsupported reduction method: {method}")
        if n < 1:
            raise ValueError(f"Cannot reduce a front to {n} recipes.")

        pareto_front = pareto_front.unique(
            subset=column_labels, keep="first", maintain_order=True
        )
        if pareto_front.height <= n:
            log.info(
                "Front holds %d distinct recipes, not reducing to %d.",
                pareto_front.height,
                n,
            )
            return pareto_front

        inputs = self.normalise(
            pareto_front.select(column_labels).to_numpy().astype(np.float64)
        )
        if method == "random":
            rng = np.random.default_rng(seed)
            indices = [
                int(i) for i in rng.choice(pareto_front.height, n, replace=False)
            ]
        elif method == "objective_spread":
            indices = self.objective_spread(pareto_front, n)
        elif method == "kmeans_medoid":
            indices = self.kmeans_medoid(inputs, n, seed)
        else:
            centre = inputs.mean(axis=0)
            start = int(np.argmin(np.linalg.norm(inputs - centre, axis=1)))
            indices = self.farthest_first(inputs, n, [start])

        log.info(
            "Reduced the front from %d to %d recipes by %s.",
            pareto_front.height,
            len(indices),
            method,
        )
        return pareto_front[sorted(indices)]

    def objective_spread(self, pareto_front: pl.DataFrame, n: int) -> List[int]:
        """Split the "n" recipes evenly between the objectives, and for each
        objective pick the recipes closest to that many values spaced evenly from
        its lowest to its highest value on the front. With two objectives and ten
        recipes, five span the range of the mean and five the range of the
        standard deviation, so neither objective is only covered by chance.

        Parameters:
            pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes.
            n (int): Number of recipes to keep.

        Returns:
            indices (List[int]): Row numbers of the kept recipes, the recipes
                spanning each objective in turn.
        """
        objective_cols = self.objective_columns(pareto_front)
        indices: List[int] = []
        for position, column in enumerate(objective_cols):
            share = n // len(objective_cols)
            if position < n % len(objective_cols):
                share += 1
            objective = self.normalise(
                pareto_front[column].to_numpy().astype(np.float64).reshape(-1, 1)
            ).ravel()
            for target in np.linspace(0.0, 1.0, share):
                order = np.argsort(np.abs(objective - target))
                indices.append(next(int(i) for i in order if int(i) not in indices))
        return indices

    def kmeans_medoid(
        self, inputs: NDArray[np.float64], n: int, seed: int
    ) -> List[int]:
        """Cluster the recipes into "n" groups and keep the recipe closest to each
        cluster centre, since a centre is an average and need not be a recipe the
        front proposed. Centres that share a closest recipe are topped up by
        ``farthest_first``.

        Parameters:
            inputs (NDArray[np.float64]): Normalised input columns of the front.
            n (int): Number of recipes to keep.
            seed (int): Seed for the starting centres.

        Returns:
            indices (List[int]): Row numbers of the kept recipes.
        """
        centroids, _ = kmeans2(inputs, n, minit="++", rng=seed)
        indices: List[int] = []
        for centroid in centroids:
            index = int(np.argmin(np.linalg.norm(inputs - centroid, axis=1)))
            if index not in indices:
                indices.append(index)
        if len(indices) < n:
            log.info("Cluster centres shared %d closest recipes.", n - len(indices))
            indices = self.farthest_first(inputs, n, indices)
        return indices

    def farthest_first(
        self, inputs: NDArray[np.float64], n: int, indices: List[int]
    ) -> List[int]:
        """Extend "indices" to "n" recipes, each step adding the recipe furthest
        from the closest one already kept. This is the standard greedy
        approximation of a maximin design, the exact one being NP-hard.

        Parameters:
            inputs (NDArray[np.float64]): Normalised input columns of the front.
            n (int): Number of recipes to keep.
            indices (List[int]): Row numbers of the recipes to start from.

        Returns:
            indices (List[int]): Row numbers of the kept recipes.
        """
        indices = list(indices)
        distances = np.min(
            [np.linalg.norm(inputs - inputs[index], axis=1) for index in indices],
            axis=0,
        )
        while len(indices) < n:
            index = int(np.argmax(distances))
            indices.append(index)
            distances = np.minimum(
                distances, np.linalg.norm(inputs - inputs[index], axis=1)
            )
        return indices

    def normalise(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Scale every column to [0, 1] by its own range across the front, so that
        columns in different units weigh the same in a distance. A column that
        does not vary is set to zero rather than divided by a range of zero.

        Parameters:
            values (NDArray[np.float64]): The values to scale, one column per variable.

        Returns:
            normalised (NDArray[np.float64]): The values scaled to [0, 1].
        """
        low = values.min(axis=0)
        span = values.max(axis=0) - low
        span[span == 0] = 1.0
        return (values - low) / span

    def objective_columns(self, pareto_front: pl.DataFrame) -> List[str]:
        """Return the objective columns of the Pareto front (those starting with
        "obj"), and raise if it has none.

        Parameters:
            pareto_front (pl.DataFrame): DataFrame containing the Pareto front recipes.

        Returns:
            objective_cols (List[str]): The objective columns of the front.

        Raises:
            ValueError: If the front has no objective columns.
        """
        objective_cols = [col for col in pareto_front.columns if col.startswith("obj")]
        if not objective_cols:
            raise ValueError("The Pareto front has no objective columns.")
        return objective_cols
