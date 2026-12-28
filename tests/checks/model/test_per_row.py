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


def told_apart(n=300, **columns):
    """Right for the text "(missing)", wrong where nothing is, and half and half for the others."""
    group = np.array(["(missing)", None, "other"], dtype=object).repeat(n // 3)
    y = np.array(["a", "b"] * (n // 2))
    wrong = np.where(y == "a", "b", "a")
    half = np.where(np.arange(n) % 4 < 2, y, wrong)
    said = np.select([group == "(missing)", group == "other"], [y, half], wrong)
    return ds(pd.DataFrame({"g": group, "y": y, "p": said, **columns}), prediction="p")


def test_the_text_missing_is_no_missing_value():
    data = told_apart()
    res = vm.GroupFairness("g").run(data)
    found = {i["label"]: i["value"] for i in res.blocks[0]["items"]}
    assert found == {"(missing)": 1.0, "(missing value)": 0.0, "other": 0.5}
    assert res.status == "fail" and "weakest for (missing value), at 0%" in res.summary
    control = vm.GroupFairness("other", control="g").run(told_apart(other=["u", "v"] * 150))
    assert {row[0].split(", ")[1] for row in control.blocks[1]["rows"]} == {*found}
    segment = vm.WeakSegments(min_share=0.1).run(told_apart(1200))
    assert "where g is (missing value)" in segment.summary
    grid = vm.SegmentHeatmap("g", "x", bins=3).run(told_apart(x=np.arange(300.0)))
    assert "g is (missing value)" in grid.summary and "at 0%" in grid.summary
