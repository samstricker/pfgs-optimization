"""2-D embeddings of the design (input) space for the Design Space page."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Optional

import numpy as np

_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_CACHE_SIZE = 32


def normalise(x: np.ndarray, bounds: Optional[list[tuple[float, float]]]) -> np.ndarray:
    """Scale every input to [0, 1] with the investigation-space bounds."""
    x = np.asarray(x, dtype=float)
    if bounds is None or len(bounds) != x.shape[1]:
        lo, hi = np.nanmin(x, axis=0), np.nanmax(x, axis=0)
    else:
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return (x - lo) / span


def _pca(x: np.ndarray) -> np.ndarray:
    centred = x - x.mean(axis=0)
    if x.shape[1] == 1:
        return np.column_stack([centred[:, 0], np.zeros(len(x))])
    _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:2].T


def explained_variance(x: np.ndarray) -> np.ndarray:
    """Share of the total variance captured by each principal component."""
    x = np.nan_to_num(np.asarray(x, dtype=float))
    if len(x) < 2:
        return np.zeros(0)
    sing = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    var = sing**2
    total = var.sum()
    return var / total if total > 0 else np.zeros_like(var)


def _tsne(x: np.ndarray, perplexity: float, seed: int) -> np.ndarray:
    from sklearn.manifold import TSNE  # pylint: disable=import-outside-toplevel

    n = len(x)
    perp = float(max(2.0, min(perplexity, (n - 1) / 3)))
    return TSNE(
        n_components=2,
        perplexity=perp,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(x)


def embed(
    x: np.ndarray, method: str = "tsne", perplexity: float = 30, seed: int = 0
) -> np.ndarray:
    """2-D coordinates for the rows of ``x`` (already normalised).

    t-SNE keeps neighbourhoods (similar recipes stay close); PCA is linear and
    keeps the global layout. Results are cached on the data and settings.
    """
    x = np.ascontiguousarray(np.nan_to_num(np.asarray(x, dtype=float)))
    if len(x) < 4 or method == "pca":
        out = _pca(x) if len(x) else np.zeros((0, 2))
        return out
    key = (
        hashlib.sha1(x.tobytes()).hexdigest(),
        x.shape,
        method,
        round(float(perplexity), 2),
        seed,
    )
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    try:
        out = _tsne(x, perplexity, seed)
    except ImportError:  # scikit-learn missing: fall back to PCA
        out = _pca(x)
    _CACHE[key] = out
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return out


def nearest_distance(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Euclidean distance from every point to its nearest reference row."""
    if len(points) == 0 or len(reference) == 0:
        return np.full(len(points), np.nan)
    diff = points[:, None, :] - reference[None, :, :]
    return np.sqrt((diff**2).sum(axis=2)).min(axis=1)
