"""Numbers and dates far outside the usual range."""

import numpy as np
import pandas as pd

import validmetrics as vm
from samples import FORMS, days, ds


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
