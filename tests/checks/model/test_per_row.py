"""What each row counts for: right or wrong, an error, or your own cost."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds

COSTLY = {
    "GroupFairness": lambda cost: vm.GroupFairness("g", cost=cost),
    "QualityOverTime": lambda cost: vm.QualityOverTime(cost=cost),
    "SegmentHeatmap": lambda cost: vm.SegmentHeatmap("g", "x", cost=cost),
    "WeakSegments": lambda cost: vm.WeakSegments(cost=cost),
}


def answers(n=400):
    when = pd.date_range("2026-01-01", periods=n, freq="60min")
    df = pd.DataFrame({"g": np.repeat(["one", "two"], n // 2), "x": np.arange(n), "when": when})
    return ds(df.assign(y=["a", "b"] * (n // 2), p="a"), prediction="p", datetime="when")


@pytest.mark.parametrize("make", COSTLY.values(), ids=COSTLY)
@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan, -1.0], ids=str)
def test_a_cost_has_to_be_a_finite_number(make, value):
    def cost(true, said, rows):
        return np.where(rows["g"] == "two", value, 1.0)

    res = make(cost).run(answers())
    assert res.status == "error"
    assert f"finite and not below 0. It returned {value} for 200 of 400" in res.summary
    assert make(lambda true, said, rows: true != said).run(answers()).status != "error"
