"""What each column holds, and columns with a single value."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame


def test_column_profile():
    df = frame()
    res = vm.ColumnProfile(quantiles=(0.5, 0.999)).expect("mean.a", vm.lt(-1)).run(ds(df))
    assert res.metrics["mean.a"] == pytest.approx(df["a"].mean())
    assert res.metrics["q99_9.a"] == pytest.approx(df["a"].quantile(0.999))
    assert res.status == "fail" and res.labels["mean.a"][0] == "Mean: a"


def test_one_value_with_gaps_is_not_information():
    n = 300
    flag = pd.Series(["yes"] * n).where(np.arange(n) % 3 == 0)
    df = pd.DataFrame(
        {
            "flag": flag,
            "flag_as_category": flag.astype(pd.CategoricalDtype(["yes", "no"])),
            "only_ones": pd.array([1, None] * (n // 2), dtype="Int64"),
            "empty": [None] * n,
            "same": 5,
            "rare": np.arange(n) == 0,
            "fine": np.arange(n) % 2,
        }
    )
    res = vm.ConstantColumns().run(vm.Dataset(df))
    assert res.metrics == {
        "constant_columns": 2,
        "one_value_or_gap": 3,
        "almost_constant_columns": 1,
    }
    rows = {row[0]: row[1:] for row in res.blocks[0]["rows"]}
    assert rows["flag"] == ["yes", pytest.approx(1 / 3), pytest.approx(2 / 3)]
    assert res.status == "warn" and "fine" not in rows
    assert "one value or nothing: flag" in res.summary


def test_a_column_that_is_mostly_empty_holds_no_value_called_nan():
    for others in (["x", "y"], ["x", "(missing)"]):
        s = pd.Series([None] * 2000 + others)
        table = vm.ConstantColumns().run(pd.DataFrame({"a": s, "b": range(2002)})).blocks[0]
        name = "(missing value)" if "(missing)" in others else "(missing)"
        assert table["rows"][0][:2] == ["a", name]
