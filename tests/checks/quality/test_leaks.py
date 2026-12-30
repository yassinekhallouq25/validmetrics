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


def long_texts(count, start="Dear customer, thank you for your message about"):
    return np.array([f"{start} order {k:05d} of last week" for k in range(count)])


def test_which_text_it_is_can_give_the_label_away():
    """These all have the same length and the same number of words."""
    rng = np.random.default_rng(0)
    which = rng.integers(0, 60, 1200)
    of_each = rng.permutation(60)[which]
    df = pd.DataFrame({"note": long_texts(60)[which], "x": rng.normal(size=1200)})
    for y in (np.where(of_each % 2, "yes", "no"), of_each * 1.5):
        data = vm.Dataset(df.assign(y=y), label="y", text_features=["note"])
        res = vm.LabelLeakage().run(data)
        assert res.status == "fail" and res.summary.startswith("note alone explains")
        assert res.metrics["max_power"] > 0.99
        assert res.fix == 'df = df.drop(columns=["note"])'
    pair = pd.DataFrame({"x": ["alpha", "bravo"] * 200, "y": [0, 1] * 200})
    assert vm.LabelLeakage().run(vm.Dataset(pair, label="y", text_features=["x"])).status == "fail"


def test_texts_that_say_nothing_about_the_label():
    rng = np.random.default_rng(0)
    y = np.sort(rng.integers(0, 2, 1200))  # not even when the rows are sorted by it
    for texts in (long_texts(1200), long_texts(60)[rng.integers(0, 60, 1200)]):
        df = pd.DataFrame({"note": texts, "y": y})
        res = vm.LabelLeakage().run(vm.Dataset(df, label="y", text_features=["note"]))
        # Only numbers in the text itself could tell where a row is.
        assert res.metrics["max_power"] < 0.2, texts[:2]
