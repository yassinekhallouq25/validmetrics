"""Checks on the quality of one table."""

import numpy as np
import pandas as pd

import validmetrics as vm
from samples import ds, frame01
from validmetrics import checks as C
from validmetrics.display.blocks import clean


def test_integrity_problems_are_caught():
    df = frame01()
    df["const"] = 1
    df["twin"] = df["a"] * 2 + 1
    df["leak"] = df["y"] * 10.0
    df["mixed"] = [str(i) if i % 7 else "unknown" for i in range(len(df))]
    df.loc[:20, "c"] = "X "
    df.loc[: len(df) * 0.6, "b"] = np.nan
    df = pd.concat([df, df.head(40)], ignore_index=True)
    rep = vm.integrity_suite().run(vm.Dataset(df, "y"))
    bad = {r.id for r in rep.results if r.status in ("fail", "warn")}
    assert {
        "MissingValues",
        "DuplicateRows",
        "ConstantColumns",
        "MixedTypes",
        "SpellingVariants",
        "CorrelatedFeatures",
        "LabelLeakage",
    } <= bad
    assert rep["DuplicateRows"].metrics["duplicate_rows"] == 40
    assert rep["LabelLeakage"].status == "fail"


def test_data_quality_is_about_one_dataset(model):
    """The same data gives the same result, whatever else is passed along."""
    cur, ref = frame01(seed=1), frame01(seed=2, shift=2.0)
    cur.loc[:200, "b"] = np.nan
    cur.loc[:20, "c"] = "X "
    ref["c"], ref["only_there"] = "new", 1
    alone = vm.integrity_suite().run(ds(cur))
    both = vm.integrity_suite().run(ds(cur), ds(ref), model=model)
    full = vm.full_suite().run(ds(cur), ds(ref), model=model)
    assert len(alone.results) == len(C.INTEGRITY) and alone.counts["warn"] > 1
    for result in alone.results:
        assert result.group == "Data quality"
        for other in (both[result.id], full[result.id]):
            assert other.metrics == result.metrics, result.id
            assert (other.status, other.summary) == (result.status, result.summary)
            assert clean(other.blocks) == clean(result.blocks), result.id
            assert other.fix == result.fix, result.id
        assert not any("reference" in name for name in result.metrics), result.id
    page = both._payload()
    assert page["alone"] and [name for name, _ in page["facts"]][0] == "Data"
    assert all(
        "reference" not in (f["data"] or {}) or f["data"]["reference"] is None
        for f in page["features"].values()
    )
    assert not full._payload()["alone"]
    by_group = vm.GroupBy(vm.MissingValues(), "c")
    assert by_group.run(ds(cur), ds(ref)).metrics == by_group.run(ds(cur)).metrics


def test_columns_that_are_too_small_or_too_large():
    df = pd.DataFrame({"x": range(6000), "few": [*range(5)] + [None] * 5995})
    res = vm.Outliers().run(df)
    assert res.status == "pass" and res.left_out == {"few": "fewer than 20 values"}
    names = df.assign(name=[f"n{i}" for i in range(6000)], g=["a", "b"] * 3000)
    res = vm.SpellingVariants().run(names)
    assert res.left_out == {"name": "more than 5,000 different values"}
