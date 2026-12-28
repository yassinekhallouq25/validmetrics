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


def test_every_quantile_has_a_name_of_its_own():
    df = pd.DataFrame({"x": np.arange(1e7, step=1e4)})
    far = vm.ColumnProfile(quantiles=(0.999999, 0.9999991)).run(df)
    names = ["q99_9999.x", "q99_99991.x"]
    assert [far.metrics[k] for k in names] == list(df["x"].quantile([0.999999, 0.9999991]))
    assert [far.labels[k][0] for k in names] == ["Quantile 0.999999: x", "Quantile 0.9999991: x"]
    # A usual one is still called as before.
    usual = vm.ColumnProfile(quantiles=(0.05, 0.5, 0.5, 1 / 3)).run(df).metrics
    assert [k for k in usual if k.startswith("q")] == ["q05.x", "q50.x", "q33_3333.x"]
    with pytest.raises(ValueError, match="too close to tell apart"):
        vm.StatisticsChange(quantiles=(0.1, np.nextafter(0.1, 1)))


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
