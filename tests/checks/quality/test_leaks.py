"""Columns that give the label away."""

import numpy as np
import pandas as pd

import validmetrics as vm
from samples import days, ds, frame


def test_identifier_leakage():
    df = frame()
    df["id"] = [f"C{i:05d}" for i in range(len(df))]
    assert vm.IdentifierLeakage().run(ds(df, index="id")).status == "pass"
    sorted_by_label = df.sort_values("y").reset_index(drop=True)
    assert vm.IdentifierLeakage().run(ds(sorted_by_label, index="id")).status == "fail"
    small = [vm.IdentifierLeakage().run(ds(frame(60, seed=k))) for k in range(40)]
    assert sum(res.status != "pass" for res in small) <= 1  # with few rows, by chance
    dated = df.assign(when=pd.date_range("2026-01-01", periods=len(df)).astype(str))
    dated.loc[3, "when"] = "not a date"
    assert vm.IdentifierLeakage().run(ds(dated, index="id", datetime="when")).status == "pass"


def test_dates_and_gaps_can_give_the_label_away():
    """Some columns are only filled in after the outcome."""
    df, late = frame(1000), days(1000)
    left = df["y"] == "yes"
    assert vm.LabelLeakage().run(ds(df)).status == "pass"
    stars = pd.Series(np.random.default_rng(0).choice([3, 4, 5], 1000))
    for name, values in (("cancelled_on", late), ("stars", stars)):
        for one in (values.where(left), values.astype(str).where(left)):
            res = vm.LabelLeakage().run(ds(df.assign(**{name: one})))
            assert res.status == "fail" and res.summary.startswith(f"{name} alone explains 100%")
            assert res.fix == f'df = df.drop(columns=["{name}"])'


def test_rows_that_are_sorted_by_date_have_no_position_of_their_own():
    df = frame(600)
    df = df.sort_values("y", kind="stable").assign(when=pd.date_range("2026-01-01", periods=600))
    res = vm.IdentifierLeakage().run(ds(df, datetime="when"))
    assert res.summary.startswith("The column when predicts")
    assert [i["label"] for i in res.blocks[0]["items"]] == ["when"]


def test_a_few_dates_do_not_hide_what_the_position_gives_away():
    df = frame(600).sort_values("y", kind="stable").reset_index(drop=True)
    when = pd.Series(pd.date_range("2026-01-01", periods=600))
    for dates in (when.where(when.index % 30 == 0), when.where(when.index % 2 == 0)):
        res = vm.IdentifierLeakage().run(ds(df.assign(when=dates), datetime="when"))
        assert res.status == "fail" and res.summary.startswith("The row position predicts")
