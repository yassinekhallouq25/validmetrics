"""Single columns: the range of their values, and texts in numbers."""

import numpy as np
import pandas as pd

from validmetrics.calc.ranges import plausible_range
from validmetrics.calc.text import describe_text


def test_plausible_range():
    rng = np.random.default_rng(0)
    shapes = {
        "normal": rng.normal(40, 10, 5000),
        "long tail": rng.lognormal(3, 1.5, 5000),
        "very long tail": rng.pareto(1.5, 5000),
        "counts": rng.poisson(0.5, 5000).astype(float),
        "mostly zero": np.where(rng.random(5000) < 0.9, 0, rng.lognormal(3, 1, 5000)),
    }
    for name, v in shapes.items():
        low, high = plausible_range(v[:2500], 2500)
        assert low < v.min() and v.max() < high, name
    low, high = plausible_range(np.append(shapes["normal"], [999, 800]), 5000)
    assert -200 < low and high < 300  # absurd values do not stretch the range
    for name, v in shapes.items():  # no real tail is taken for a group of its own
        assert plausible_range(v, 5000, groups=True) == plausible_range(v, 5000), name
    cents = np.where(np.arange(5000) % 20 == 0, 100, 1) * shapes["normal"]
    assert plausible_range(cents, 5000)[1] > 4000
    assert plausible_range(cents, 5000, groups=True)[1] < 300
    assert plausible_range(shapes["normal"][:20], 100) == (-np.inf, np.inf)  # too few to tell


def test_text_columns_in_numbers():
    got = describe_text(pd.Series(["Hello there. See https://a.io or mail me@b.org!", None, ""]))
    assert got.loc[0, ["sentences", "links", "email addresses"]].tolist() == [2, 1, 1]
    assert got.loc[1].isna().all() and got.loc[2, "length"] == 0
