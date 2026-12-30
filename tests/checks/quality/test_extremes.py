"""Numbers and dates far outside the usual range."""

import warnings

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import FORMS, days, ds, frame01


def test_a_few_absurd_values_are_found():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.normal(40, 10, 1000), "pay": rng.lognormal(3, 1, 1000)})
    df["children"] = rng.poisson(1, 1000)
    fine = vm.Outliers().run(df)  # a long tail is not absurd
    assert fine.status == "pass" and fine.metrics["columns_with_outliers"] > 0
    df.loc[[3, 4], "age"] = [640.0, 999.0]
    df.loc[5, "children"] = 99
    res = vm.Outliers().run(df)
    assert res.status == "warn" and res.metrics["far_values"] == 3
    assert list(res.rows[res.rows].index) == [3, 4, 5]
    assert res.summary.startswith("3 values lie far beyond the rest, such as ")
    assert {c for c, found in res.features.items() if found[0][1]} == {"age", "children"}
    height = pd.DataFrame({"height": rng.normal(170, 8, 500)})
    height.iloc[0] = 17  # a digit is missing
    res = vm.Outliers().run(height)
    assert res.summary == "1 value lies far beyond the rest: 17 in height."


@pytest.mark.parametrize("every", [15, 40, 100])
@pytest.mark.parametrize("rows", [300, 3000])
def test_many_values_in_another_unit(every, rows):
    """3% of the amounts in cents passed: too many to be a few slips, too few for the limit."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"pay": rng.normal(50, 8, rows), "children": rng.poisson(1.2, rows)})
    assert vm.Outliers().run(df).status == "pass"
    slips = np.arange(rows) % every == 0
    df.loc[slips, "pay"] *= 100
    df.loc[slips, "children"] = 99  # not asked
    res = vm.Outliers().run(df)
    assert res.status == "warn" and res.metrics["far_values"] == 2 * slips.sum()
    assert (res.rows == slips).all()


def test_a_long_tail_is_not_a_mistake():
    """Up to 10% of extreme values are what skewed columns have."""
    rng = np.random.default_rng(0)
    votes = pd.DataFrame({"votes": np.exp(rng.standard_t(4, 3000) * 1.5)})
    res = vm.Outliers().run(votes)
    assert res.status == "pass" and 0.05 < res.metrics["max_outlier_share"] < 0.1


def test_a_date_that_is_a_slip():
    for form in FORMS:
        df = pd.DataFrame({"seen": days(500, form=form)})
        assert vm.Outliers().run(df).status == "pass"
        slip = pd.Timestamp("2204-03-01")
        df.loc[7, "seen"] = slip if form is None else slip.strftime(form)
        res = vm.Outliers().run(vm.Dataset(df, datetime="seen"))
        assert res.summary == "1 value lies far beyond the rest: 2204-03-01 in seen."
        assert list(res.rows[res.rows].index) == [7]


def test_the_amounts_of_a_label():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=500), "y": rng.normal(100, 5, 500)})
    df.loc[7, "y"] = -999
    res = vm.Outliers().run(ds(df))
    assert res.summary == "1 value lies far beyond the rest: -999 in y."
    assert list(res.rows[res.rows].index) == [7] and not res.features
    for check in (vm.Outliers().ignore("y"), vm.Outliers().only("x")):
        assert check.run(ds(df)).status == "pass"
    codes = ds(df.assign(y=[0] * 499 + [999]), task="classification")
    assert vm.Outliers().run(codes).status == "pass"  # a class can have any name


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("largest", [1e39, 1.7976931348623157e308])
def test_a_placeholder_too_large_for_32_bits(largest, task):
    """Small trees look for leaks and weak segments, and those calculate in 32 bits."""
    df, before = (frame01(600, seed=seed).assign(p=lambda d: d["y"]) for seed in (1, 2))
    if task == "regression":
        df, before = (d.assign(y=3 * d["a"] + d["b"], p=3 * d["a"]) for d in (df, before))
    df.loc[[3, 6], "b"], df.loc[[500, 501], "b"], df.loc[5, "b"] = largest, -largest, None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = vm.full_suite().run(ds(df, prediction="p"), ds(before, prediction="p"))
    assert rep.counts["error"] == 0, rep
    assert "b" in rep["Outliers"].features


def test_a_sign_too_many():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.integers(18, 80, 1000), "saldo": rng.normal(20, 40, 1000)})
    assert not vm.Outliers().run(df[["age"]]).rows.any()
    df.loc[:4, "age"] *= -1
    res = vm.Outliers().run(df)
    assert res.status == "warn" and list(res.features) == ["age"]
    assert np.flatnonzero(res.rows).tolist() == [0, 1, 2, 3, 4]
