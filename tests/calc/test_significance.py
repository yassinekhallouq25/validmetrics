"""Whether chance explains a difference, for whatever two samples are compared by."""

import numpy as np

from validmetrics.calc.significance import beyond_chance, dealt_again


def test_the_rows_are_dealt_out_again():
    groups = np.array(["a"] * 5 + ["b"] * 25 + ["a"] * 45 + ["b"] * 125)
    real, *random = dealt_again(30, 170, seed=0, groups=groups)
    assert real.tolist() == [True] * 30 + [False] * 170 and len(random) == 20
    for deal in random:
        assert deal.sum() == 30 and (groups[deal] == "a").sum() == 5  # as many of each as before
        assert 0 < (deal & real).sum() < 30


def test_differences_that_chance_explains():
    """Ten averages of a small sample against a large one. The last two of them really moved."""
    rng = np.random.default_rng(0)
    found = np.zeros(10)
    for k in range(100):
        rows = rng.normal(size=(330, 10))
        rows[:30, 8:] += 1.5

        def differ(first, some, rows=rows):
            return rows[first][:, some].mean(axis=0) - rows[~first][:, some].mean(axis=0)

        found += beyond_chance(differ, 10, dealt_again(30, 300, seed=k), comparisons=10)
    assert found[:8].sum() <= 10 and found[8:].min() >= 95  # at most 5% for all ten together
