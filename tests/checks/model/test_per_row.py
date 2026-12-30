"""What each row counts for: right or wrong, an error, or your own cost."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds
from validmetrics.checks.model.per_row import levels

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
    assert {row[0].split(" in ")[1] for row in control.blocks[1]["rows"]} == {*found}
    segment = vm.WeakSegments(min_share=0.1).run(told_apart(1200))
    assert "where g is (missing value)" in segment.summary
    grid = vm.SegmentHeatmap("g", "x", bins=3).run(told_apart(x=np.arange(300.0)))
    assert "g is (missing value)" in grid.summary and "at 0%" in grid.summary


def numbers_with(*odd, n=400):
    x = pd.Series(np.arange(n, dtype=float), dtype=object)
    x.iloc[: len(odd)] = pd.Series(list(odd), dtype=object)
    return x


def test_values_that_are_no_finite_number_have_groups_of_their_own():
    odd = [np.inf] * 40 + [-np.inf] * 3 + [None] * 40 + ["free"] * 40 + [[1]]
    s = numbers_with(*odd)
    found = levels(s, "num", 4)
    sizes = found.value_counts()
    assert sizes[["infinity", "-infinity", "(missing)", "(no number)"]].tolist() == [40, 3, 40, 41]
    bins = [name for name in found.cat.categories if " to " in name]
    assert len(bins) == 4 and sizes[bins].sum() == 400 - len(odd) and "124 to" in bins[0]
    few = levels(pd.Series([2.0, np.inf, 10, None, "x"] * 9, dtype=object), "num", 9)
    assert list(few.cat.categories) == ["2", "10", "inf", "x", "(missing)", "(other)"]
    with pytest.raises(vm.Unavailable, match="no number in x to make groups of"):
        levels(pd.Series([[i] for i in range(99)], name="x"), "num", 4)


def test_one_infinity_does_not_stop_a_comparison_of_groups():
    y = ["a", "b"] * 200
    df = pd.DataFrame({"x": numbers_with(np.inf).astype(float), "z": range(400), "y": y, "p": y})
    data = ds(df, prediction="p")
    res = vm.GroupFairness("x", max_groups=5).run(data)
    assert res.status == "pass" and res.left_out == {"infinity": "fewer than 30 rows"}
    assert res.metrics["compared_rows"] == 399
    grid = vm.SegmentHeatmap("x", "z", bins=3).run(data)
    assert grid.status == "info" and grid.metrics["lowest_cell"] == 1


def test_lists_where_the_reference_has_numbers():
    ref = pd.DataFrame({"x": np.arange(400.0), "z": range(400), "y": ["a", "b"] * 200})
    ref["p"] = ref["y"]
    few = ref.assign(x=[[i % 2] for i in range(400)])
    many = ref.assign(x=[[i] for i in range(400)])
    checks = vm.GroupFairness("x"), vm.SegmentHeatmap("x", "z", bins=3)
    for check in checks:
        res = check.run(ds(few, prediction="p"), ds(ref, prediction="p"))
        assert res.status in ("pass", "info"), res
        res = check.run(ds(many, prediction="p"), ds(ref, prediction="p"))
        assert res.status == "skip" and "There is no number in x" in res.summary


def test_a_map_of_columns_that_are_no_features():
    n = 400
    df = pd.DataFrame({"x": range(n), "z": range(n), "plan": ["a", "b"] * (n // 2)})
    df["note"] = [f"a text of its own for each and every row {i}" for i in range(n)]
    df["when"] = pd.date_range("2026-01-01", periods=n)
    df = df.assign(y=df["plan"], p=df["plan"])
    data = ds(df, prediction="p", features=["x", "z", "note", "when"])
    assert vm.SegmentHeatmap("plan", "x", bins=3).run(data).status == "info"
    for column, what in (("note", "text"), ("when", "date")):
        res = vm.SegmentHeatmap(column, "x").run(data)
        assert res.status == "skip" and res.summary.endswith(f"and {column} is a {what}")
    lost = vm.SegmentHeatmap("plam", "x").run(data)
    assert lost.status == "error" and lost.lacks == "column" and "'plam'" in lost.summary
