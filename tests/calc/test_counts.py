"""Columns as bars."""

import warnings

import numpy as np
import pandas as pd
import pytest

from validmetrics.calc.counts import histogram
from validmetrics.calc.kinds import NUM

ODD, FIFTH = np.arange(300) % 2, np.arange(300) % 5 == 0


@pytest.mark.parametrize(
    "values",
    [
        np.linspace(-3, 3, 300),
        2**64 - 1 - np.arange(300, dtype="uint64"),
        np.where(FIFTH, np.where(ODD, 1.7e308, -1.7e308), 1),
        np.where(ODD, 1.0, np.nextafter(1, 2)),
        np.full(300, np.finfo(float).max),
        np.full(300, 3.3),
    ],
    ids=["usual", "end of 64 bits", "far apart", "too close", "largest", "constant"],
)
def test_bars_for_any_number(values):
    s = pd.Series(values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chart = histogram(s, s, NUM)
    assert np.isfinite(chart["edges"]).all() and (np.diff(chart["edges"]) > 0).all()
    assert chart["current"].sum() == pytest.approx(1) and len(chart["edges"]) == 25


def test_a_few_whole_numbers_have_a_bar_each():
    s = pd.Series([1, 2, 2, 4])
    assert histogram(s, None, NUM)["current"].tolist() == [0.25, 0.5, 0, 0.25]
