"""Values that are missing, or that stand for a missing value."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import FORMS, block, days, ds, frame


def test_missing_values():
    df = frame()
    df.loc[:59, "a"] = np.nan  # 5%
    assert vm.MissingValues().run(ds(df)).status == "pass"
    df.loc[:239, "a"] = np.nan
    df.loc[:10, "b"] = np.nan
    res = vm.MissingValues().run(ds(df))
    assert res.status == "warn" and res.metrics["max_missing"] == pytest.approx(0.2)
    assert res.summary == "2 of 3 columns have missing values. The worst is a at 20%."
    assert [bad for ((_, bad),) in res.features.values()] == [True, False]
    assert res.rows.sum() == 240  # those of the column with a problem
    df.loc[:700, "a"] = np.nan
    assert vm.MissingValues().run(ds(df)).status == "fail"


def test_hidden_missing():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "job": rng.choice(["cook", "N/A", "?", "nurse"], 300),
            "age": np.where(rng.random(300) < 0.1, -999, rng.integers(18, 80, 300)),
            "visits": np.where(rng.random(300) < 0.1, -1, rng.integers(0, 9, 300)),
            "temperature": rng.integers(-30, 30, 300),
            "score": rng.integers(0, 100, 300),
        }
    )
    df.loc[:5, "temperature"] = -9
    res = vm.HiddenMissing().run(vm.Dataset(df))
    assert res.status == "warn" and set(res.features) == {"job", "age", "visits"}


def test_infinite_values_and_your_own_words_for_a_gap():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"ratio": rng.normal(size=300), "city": rng.choice(["Oslo", "Rome"], 300)})
    assert vm.HiddenMissing().run(vm.Dataset(df)).status == "pass"
    df.loc[:2, "ratio"], df.loc[3, "ratio"] = np.inf, -np.inf
    res = vm.HiddenMissing().run(vm.Dataset(df))
    assert res.status == "warn" and res.metrics["hidden_share"] == pytest.approx(4 / 300)
    assert res.blocks[0]["rows"][0][2] == "infinity (3), -infinity (1)"
    df.loc[:4, "city"], df.loc[10:11, "ratio"] = " TBD", 7777
    res = vm.HiddenMissing(also=["tbd", 7777]).run(vm.Dataset(df))
    assert [row[0] for row in res.blocks[1]["rows"]] == ["ratio", "city"]
    assert res.blocks[1]["rows"][0][2] == "infinity (3), 7,777 (2), -infinity (1)"


@pytest.mark.parametrize("form", FORMS)
def test_dates_that_stand_for_a_gap(form):
    df = pd.DataFrame({"seen": days(500, form=form), "x": range(500)})
    assert vm.HiddenMissing().run(df).status == "pass"
    old = pd.Series([pd.Timestamp("1900-01-01")] * 3)
    df.loc[:2, "seen"] = (old if form is None else old.dt.strftime(form)).to_numpy()
    for data in (df, vm.Dataset(df, datetime="seen")):  # a feature, or a column with a role
        res = vm.HiddenMissing().run(data)
        assert res.status == "warn" and list(res.rows[res.rows].index) == [0, 1, 2]
        assert "1900" in res.blocks[0]["rows"][0][2]
    assert vm.HiddenMissing().ignore("seen").run(vm.Dataset(df, datetime="seen")).status == "pass"


def test_impossible_dates_and_dates_that_only_look_like_gaps():
    df = pd.DataFrame({"seen": days(500, form="%Y-%m-%d")})
    df.loc[:3, "seen"] = ["0000-00-00", "9999-12-31", "n/a", "0000-00-00 00:00:00"]
    res = vm.HiddenMissing().run(df)
    assert res.metrics["hidden_share"] == pytest.approx(4 / 500)
    assert res.fix.count('"0000-00-00') == 2 and '"9999-12-31"' in res.fix and '"n/a"' in res.fix
    births = days(20000, "1930-01-01", within=365 * 70)
    many = pd.concat([births, pd.Series([pd.Timestamp("1970-01-01")] * 100)], ignore_index=True)
    assert vm.HiddenMissing().run(pd.DataFrame({"born": births})).status == "pass"
    assert vm.HiddenMissing().run(pd.DataFrame({"born": many})).status == "warn"
    for step in ("YS", "MS", "10YS"):  # a series that happens to start there
        series = pd.DataFrame({"when": pd.date_range("1900-01-01", periods=30, freq=step)})
        assert vm.HiddenMissing().run(series).status == "pass", step


def test_gaps_in_the_label():
    df = pd.DataFrame({"x": range(60), "y": ["yes", "no"] * 29 + ["N/A", "yes"]})
    res = vm.HiddenMissing().run(ds(df))
    assert res.status == "warn" and list(res.rows[res.rows].index) == [58]
    assert res.blocks[0]["rows"][0][0] == "y" and not res.features  # the label is no feature
    scope = dict(df=df.copy(), np=np)
    exec(res.fix, scope)
    assert scope["df"]["y"].isna().sum() == 1
    for check in (vm.HiddenMissing().ignore("y"), vm.HiddenMissing().only("x")):
        assert check.run(ds(df)).status == "pass"


@pytest.mark.parametrize("role", ["label", "feature"])
@pytest.mark.parametrize(
    "names,unclear",
    [
        ([-1, 1], ""),
        (["missing", "present"], ""),
        (["+", "-"], ""),
        ([-1, 0, 1], "-1"),
        (["none", "mild", "severe"], "'none'"),
        (["NA", "EU", "ASIA"], "'NA'"),
    ],
    ids=str,
)
def test_the_name_of_a_category_is_no_gap(names, unclear, role):
    """The code that is offered would delete a class. When nothing tells, the result says so."""
    y = pd.Series(np.random.default_rng(0).choice(np.array(names, dtype=object), 600))
    df = pd.DataFrame({"x": np.arange(600.0), "y": y.infer_objects()})
    data = ds(df, label="y" if role == "label" else None, task="classification")
    res = vm.HiddenMissing().run(data)
    assert res.status == "pass" and vm.JunkText().run(data).status in ("pass", "n/a")
    assert res.left_out == ({"y": f"{unclear} can be a gap or a category"} if unclear else {})


def test_a_sign_among_words_is_a_gap_however_common_it_is():
    df = pd.DataFrame({"x": np.arange(600.0), "y": ["stayed", "left", "-"] * 200})
    res = vm.HiddenMissing().run(ds(df))
    assert res.blocks[0]["rows"] == [["y", pytest.approx(1 / 3), "'-' (200)"]]
    assert not res.fix  # though it can be a third answer


def test_what_can_have_a_meaning_is_for_you_to_check():
    df = pd.DataFrame({"x": np.arange(600.0), "size": ["S", "M", "L"] * 200, "y": [0, 1] * 300})
    df.loc[:9, "size"], df.loc[10:11, "size"], df.loc[20:24, "y"] = "none", "N/A", -1
    data = ds(df, task="classification")
    res = vm.HiddenMissing().run(data)
    block = res.blocks[1]
    assert [name for name, _ in block["columns"][2:]] == ["Values (rows)", "Check first (rows)"]
    assert [row[2:] for row in block["rows"]] == [["'N/A' (2)", "'none' (10)"], ["", "-1 (5)"]]
    assert 'HiddenMissing(also=["none", -1])' in block["note"]
    assert res.fix == 'df["size"] = df["size"].replace(["N/A"], np.nan)'
    assert res.summary == (
        "1 column hides missing values behind other values. 1 more column may do so."
    )
    scope = dict(df=df.copy(), np=np)
    exec(vm.HiddenMissing(also=["none", -1]).run(data).fix, scope)
    assert scope["df"].isna().sum().tolist() == [0, 12, 5]


def test_a_single_unclear_class_is_reported_and_not_replaced():
    """It may be a gap, or patients without any pain."""
    df = pd.DataFrame({"x": range(200), "y": ["mild"] * 99 + ["severe"] * 100 + ["none"]})
    res = vm.HiddenMissing().run(ds(df))
    assert res.status == "warn" and list(res.rows[res.rows].index) == [199] and not res.fix
    assert res.summary == "1 column may hide missing values behind other values."


@pytest.mark.parametrize("task", ["regression", "classification", None])
def test_numbers_that_can_be_real_are_not_replaced(task):
    """999 can be a price or the number of a class, and nothing but you can tell."""
    label = "y" if task else None
    y = np.r_[np.resize([3, 5, 8], 300), [999] * 60]
    data = ds(pd.DataFrame({"x": range(360), "y": y}), label=label, task=task)
    for also, fix in (((), ""), (999, 'df["y"] = df["y"].replace([999], np.nan)')):
        res = vm.HiddenMissing(also=also).run(data)
        assert res.status == "warn" and res.rows.sum() == 60 and res.fix == fix


@pytest.mark.parametrize("form", FORMS)
def test_dates_that_can_be_real_are_not_replaced(form):
    """A company can be founded on 1900-01-01, but no order was placed then."""
    odd = days(3, "1900-01-01", within=1, form=form)
    for within, sure in ((400, True), (365 * 70, False)):
        df = pd.DataFrame({"seen": days(500, "1950-01-01", within, form)})
        df.loc[:2, "seen"] = odd.to_numpy()
        res = vm.HiddenMissing().run(df)
        assert res.rows.sum() == 3 and bool(res.fix) == sure
        assert ("HiddenMissing(also=" in res.blocks[0]["note"]) != sure
        assert vm.HiddenMissing(also="1900-01-01").run(df).fix


def test_the_code_for_dates_with_a_time_zone():
    seen = pd.concat([days(4, "1970-01-01", within=1), days(500)], ignore_index=True)
    for zone, said in (("Europe/Paris", 'tz="Europe/Paris"'), ("UTC", 'tz="UTC"')):
        df = pd.DataFrame({"seen": seen.dt.tz_localize(zone)})
        scope, code = dict(df=df.copy(), np=np, pd=pd), vm.HiddenMissing().run(df).fix
        assert f'pd.Timestamp("1970-01-01", {said})' in code
        exec(code, scope)
        assert scope["df"]["seen"].isna().sum() == 4


@pytest.mark.parametrize("form", FORMS)
def test_your_own_date_for_a_gap(form):
    df = pd.DataFrame({"seen": days(500, form=form)})
    for also in ("2024-02-29", [pd.Timestamp("2024-02-29"), 7]):
        res = vm.HiddenMissing(also=also).run(df)
        there = df["seen"] == days(1, "2024-02-29", within=1, form=form)[0]
        assert res.rows.tolist() == there.tolist() and there.any()
        scope = dict(df=df.copy(), np=np, pd=pd)
        exec(res.fix, scope)
        assert scope["df"]["seen"].isna().sum() == there.sum()


def test_a_value_that_was_filled_in():
    rng = np.random.default_rng(0)
    pay = pd.Series(rng.lognormal(3, 1, 1000))
    assert vm.FilledGaps().run(vm.Dataset(pd.DataFrame({"pay": pay}))).status == "pass"
    filled = pay.where(pay.index % 20 > 0, pay.mean())
    res = vm.FilledGaps().run(vm.Dataset(pd.DataFrame({"pay": filled})))
    assert res.status == "warn" and res.metrics["filled_share"] == 0.05
    assert list(res.features) == ["pay"] and list(np.flatnonzero(res.rows)[:3]) == [0, 20, 40]
    for real in (0.0, pay.min(), pay.max()):  # nothing earned, or a limit
        often = pay.where(pay.index % 20 > 0, real)
        assert vm.FilledGaps().run(vm.Dataset(pd.DataFrame({"pay": often}))).status == "pass"
    words = pd.DataFrame({"word": ["a", "b"] * 100})
    assert vm.FilledGaps().run(vm.Dataset(words)).status == "skip"


def test_filled_gaps_say_what_they_did_not_judge():
    rng = np.random.default_rng(0)
    few = vm.FilledGaps().run(vm.Dataset(pd.DataFrame({"a": rng.normal(size=50)})))
    assert few.status == "skip" and "fewer than 100 values" in few.summary
    df = pd.DataFrame({"a": rng.normal(size=1000), "b": rng.integers(0, 9, 1000)})
    df.loc[:49, "a"], df.loc[500:, "a"] = 0.0, np.nan
    res = vm.FilledGaps().run(vm.Dataset(df))
    assert res.status == "pass" and "0 in a" in res.summary and list(res.left_out) == ["b"]
    df.loc[:49, "a"] = 0.123
    res = vm.FilledGaps().run(vm.Dataset(df))
    assert res.metrics["filled_share"] == 0.1  # of the 500 values that are there


def test_columns_that_are_missing_together():
    """A join that found no match leaves gaps in all columns of the other table."""
    df = frame(1000).assign(city="Rome", size=1.0, score=np.arange(1000.0))
    lost = np.random.default_rng(1).random(1000) < 0.15
    df.loc[lost, ["city", "size"]] = np.nan
    df.loc[df.index % 9 == 0, "score"] = np.nan
    res = vm.MissingValues().run(ds(df))
    assert res.metrics["missing_together"] == 2
    assert f"city and size are missing in the same {lost.sum()} rows" in res.summary
    shared = block(res, "Columns that are missing together")
    where = {(a, b): v for a, row in zip(shared["rows"], shared["values"])
             for b, v in zip(shared["cols"], row)}  # fmt: skip
    assert where["city", "size"] == 1 and where["score", "city"] < 0.3
    alone = vm.MissingValues().run(ds(df.drop(columns=["size", "score"])))
    assert alone.metrics["missing_together"] == 0
    assert not [b for b in alone.blocks if b["type"] == "matrix"]


def test_a_zero_far_below_all_other_values():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"pressure": rng.normal(120, 12, 800).round(), "visits": rng.poisson(2, 800)})
    assert vm.HiddenMissing().run(df).status == "pass"  # 0 visits are nothing special
    df.loc[:39, "pressure"] = 0
    res = vm.HiddenMissing().run(df)
    assert res.status == "warn" and "No other value comes near the 0 in pressure." in res.summary
    assert not res.fix and np.asarray(res.rows).sum() == 40
    note = block(res, "")["note"]
    assert 'df["pressure"].replace(0, np.nan)' in note and "also=" not in note


@pytest.mark.parametrize("share", [0.3, 0.05])
def test_zeros_that_mean_none(share):
    """Many people without income, or amounts that begin close to 0."""
    rng = np.random.default_rng(0)
    pay = rng.lognormal(3, 1, 2000) if share < 0.1 else rng.normal(3000, 200, 2000)
    pay[rng.random(2000) < share] = 0
    assert vm.HiddenMissing().run(pd.DataFrame({"pay": pay, "x": 1})).status == "pass"


def test_the_value_that_filled_the_gaps_is_drawn():
    age = np.random.default_rng(0).normal(40, 9, 2000).round(3)
    age[:300] = 40.123
    res = vm.FilledGaps().run(pd.DataFrame({"age": age}))
    assert res.status == "warn" and block(res, "Values of age, where 40.1")
