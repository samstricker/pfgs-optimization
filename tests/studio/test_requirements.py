"""Tests for the shared requirement helpers (Pareto + Manufacturing pages)."""

import pandas as pd

from paretodo.studio.pages.requirements import sync, translate


def test_translate_matches_sigma_across_fronts():
    """σ bounds move from the PFGS front (max σ) to the manufacturing one (min σ)."""
    pfgs = pd.DataFrame({"obj:max(μ(y))": [1.0], "obj:max(σ(y))": [0.5], "x": [1.0]})
    mfg = pd.DataFrame({"obj:max(μ(y))": [1.0], "obj:min(σ(y))": [0.1], "x": [1.0]})
    reqs = {"obj:max(σ(y))": [None, 0.3], "obj:max(μ(y))": [0.8, None], "x": [0, 2]}
    assert translate(reqs, pfgs, mfg) == {
        "obj:min(σ(y))": [None, 0.3],
        "obj:max(μ(y))": [0.8, None],
        "x": [0, 2],
    }


def test_sync_typed_value_wins_and_is_clamped():
    """A typed bound overrides the slider, is clamped and ordered."""
    ids = [{"type": "mreq", "col": "a"}, {"type": "mreq", "col": "b"}]
    trig = {"type": "mreq-lo", "col": "a"}
    reqs, sliders, los, his = sync(
        trig,
        [[0.0, 1.0], [0.0, 1.0]],
        [5.0, None],  # typed min above the range -> clamped to max
        [0.4, None],
        ids,
        [0.0, 0.0],
        [1.0, 1.0],
        False,
        "mreq",
    )
    assert sliders[0] == [0.4, 1.0] and los[0] == 0.4 and his[0] == 1.0
    assert reqs == {"a": [0.4, None]}
    assert sliders[1] == [0.0, 1.0]
    reqs, *_ = sync(
        trig,
        [[0.2, 0.3]] * 2,
        [None] * 2,
        [None] * 2,
        ids,
        [0.0, 0.0],
        [1.0, 1.0],
        True,
        "mreq",
    )
    assert not reqs
