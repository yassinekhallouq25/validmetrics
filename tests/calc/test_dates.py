"""Dates of any kind."""

import warnings

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import FORMS, days, ds, frame
from validmetrics.calc.dates import (
    length_of_time,
    names_of_periods,
    on_one_clock,
    read_alike,
    seconds,
    tells_zone,
    timestamps,
)
from validmetrics.calc.kinds import infer_kind


@pytest.mark.parametrize("form", ["%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "%m/%d/%Y", "%d %B %Y"])
def test_dates_can_be_strings(form):
    when = pd.Series(pd.date_range("2026-01-20", periods=900, freq="2h"))
    df = frame(900).assign(when=when.dt.strftime(form))
    df["p"] = df["y"]
    df.loc[3, "when"] = "0000-00-00"  # raw data holds junk
    seen = timestamps(df["when"])
    assert seen.isna().tolist() == (np.arange(900) == 3).tolist()
    assert (seen.dt.normalize() == when.dt.tz_localize("UTC").dt.normalize()).sum() == 899
    res = vm.QualityOverTime().run(ds(df, datetime="when", prediction="p"))
    assert res.status == "pass" and res.blocks[0]["x_labels"][0].startswith("20 Jan")


def test_dates_can_be_numbers():
    for value, day in ((2026, "2026-01-01"), (20260305, "2026-03-05"), (1772668800, "2026-03-05")):
        assert timestamps(pd.Series([value, None]))[0] == pd.Timestamp(day, tz="UTC")
    asked = vm.QualityOverTime().run(ds(frame().assign(p="yes", at="2026-03-05"), prediction="p"))
    assert asked.summary == 'Needs a datetime column, such as datetime="at"'


def test_dates_of_any_time_zone_compare():
    """Without a zone, a date counts as UTC. All of these are the same moment."""
    noon = pd.Series(pd.to_datetime(["2026-07-01 12:00", None]))
    paris = noon.dt.tz_localize("UTC").dt.tz_convert("Europe/Paris")
    written = pd.Series(["2026-07-01T07:00:00-05:00", None])
    seen = on_one_clock({"a": paris, "b": noon, "c": written, "d": paris.astype(object)})
    assert {str(when.dt.tz) for when in seen.values()} == {"Europe/Paris"}
    for when in seen.values():
        assert when[0] == pd.Timestamp("2026-07-01 12:00", tz="UTC") and pd.isna(when[1])
        assert when[0].hour == 14  # as the first of them writes it
    ticks = [seconds(s) for s in (paris, noon, written)]
    assert len({t[0] for t in ticks}) == 1 and all(np.isnan(t[1]) for t in ticks)


def test_strings_that_are_dates():
    for form in FORMS[1:]:
        assert ds(pd.DataFrame({"when": days(50, form=form)}), label=None).kind("when") == "date"
    for values in (["10.0.0.1", "192.168.1.1"], ["1.2.3", "2.0.1"], ["12/50", "3/4"], ["", "-"]):
        assert vm.Dataset(pd.DataFrame({"v": values})).kind("v") == "cat", values
    old, new = (
        frame(seed=k).assign(when=days(1200, start, form="%Y-%m-%d"))
        for k, start in ((1, "2024-01-01"), (2, "2025-06-01"))
    )
    rep = vm.drift_suite().run(ds(new), ds(old))  # later dates are no new categories
    assert rep.counts["fail"] == rep.counts["warn"] == 0, rep
    as_dates = old.assign(when=pd.to_datetime(old["when"]))
    res = vm.SchemaMatch().run(ds(new), ds(as_dates))
    assert res.blocks[0]["rows"] == [["when", "type changed", "date to date as text"]]


def test_a_length_of_time_has_a_unit():
    week = pd.Timedelta(7, "D")
    for given in (
        "7D",
        "7 days",
        "168h",
        "168:00:00",
        week,
        week.to_pytimedelta(),
        week.to_numpy(),
    ):
        assert length_of_time(given) == week, given
    for wrong in ("7", " 7.0", 7, 7.0, np.int64(7), "", "-7D", "0D", "weekly", None):
        with pytest.raises(ValueError, match='such as "7D"'):
            length_of_time(wrong)


@pytest.mark.parametrize(
    "first, last, second",
    [
        ("1996-01-01", "2025-06-24", "Jun 1998"),
        ("1677-10-01", "2262-04-01", "Jun 1726"),  # all that pandas can hold in nanoseconds
        ("1700-01-01", "1990-01-01", "Mar 1724"),  # eleven times that is more than pandas can hold
        ("2025-12-20", "2026-02-20", "25 Dec 2025"),
        ("2026-01-01", "2026-12-31", "31 Jan"),
        ("2026-01-01", "2026-01-01 12:00", "01 Jan 01:00"),
        ("2026-01-01", "2026-01-01 00:06", "01 Jan 00:00:30"),
        ("2026-01-01", "2026-01-01 00:00:06", "01 Jan 00:00:00.500"),
        ("2026-01-01", "2026-01-01 00:00:00.000120", "01 Jan 00:00:00.000010"),
        ("2026-01-01", "2026-01-01 00:00:00.000000002", "01 Jan 00:00:00.000000 (2)"),
    ],
)
def test_no_two_periods_have_the_same_name(first, last, second):
    names = names_of_periods(*(pd.Timestamp(t, tz="UTC") for t in (first, last)), 12)
    assert len({*names}) == 12 and names[1] == second


@pytest.mark.parametrize(
    "dates, known",
    [
        (["2026-01-01 10:00+01:00", None], True),
        (["2026-01-01T10:00:00.5Z", "2026-01-01T10:00-0500"], True),
        (["2026-01-01 10:00 UTC"], True),
        (["2026-01-01 10:00+01:00", "2026-01-01 10:00"], False),  # nobody can tell for all
        (["2026-01-01"], False),
        (["01-02-2026 10:00"], False),
        ([1767261600, None], True),  # seconds since 1970
        ([20260101, 20260102], False),
        ([pd.Timestamp("2026-01-01", tz="Asia/Tokyo")], True),
        ([pd.Timestamp("2026-01-01")], False),
        ([None], False),
    ],
    ids=str,
)
def test_which_dates_can_be_compared_with_a_clock(dates, known):
    assert tells_zone(pd.Series(dates)) == known
    if isinstance(dates[0], pd.Timestamp):
        assert tells_zone(pd.Series(dates, dtype=object)) == known


def test_an_hour_that_comes_twice():
    """When summer time ends, the clock shows 02:00 once more."""
    ends = (pd.Timestamp(f"2026-10-25 {hour}:00", tz="Europe/Paris") for hour in ("00", "11"))
    names = names_of_periods(*ends, 12)
    assert names[2:4] == ["25 Oct 02:00 +0200", "25 Oct 02:00 +0100"]


def test_dates_that_are_centuries_apart():
    """Older versions of pandas can't subtract one of them from the other."""
    when = np.array(
        ["1700-01-01", "1900-01-01", "2000-01-01", "2250-01-01"], dtype="datetime64[ns]"
    )
    data = frame(400).assign(p=lambda d: d["y"], when=np.repeat(when, 100))
    data = ds(data, datetime="when", prediction="p")
    res = vm.QualityOverTime().run(data)
    assert res.status == "pass" and res.metrics["coverage"] == 1
    chart = res.blocks[0]
    named = [chart["x_labels"][x] for x, _ in chart["series"][0]["points"]]
    assert named == ["Jan 1700", "May 1883", "Jan 1975", "Mar 2204"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # such as one about a chart that failed
        assert vm.drift_suite().run(data, data).features["g"]["time"]


@pytest.mark.parametrize("dtype", ["int64", "Int64", "uint64"])
def test_whole_numbers_keep_their_last_nanosecond(dtype):
    start = pd.Timestamp("2026-03-08").value
    t = pd.Series(start + np.arange(200), index=[7] * 200).astype(dtype)
    when = timestamps(t)
    assert when.index.equals(t.index)
    assert list(when) == list(pd.to_datetime(start + np.arange(200), utc=True))
    if dtype == "Int64":
        t = t.reset_index(drop=True)
        t[3] = pd.NA
        assert timestamps(t).isna().tolist() == [k == 3 for k in range(200)]
    old, now = (pd.DataFrame({"x": range(100), "t": t.iloc[k : k + 100]}) for k in (0, 100))
    res = vm.DateOverlap().run(*(vm.Dataset(df, datetime="t") for df in (now, old)))
    assert res.status == "pass" and res.metrics == {"earlier_share": 0, "shared_share": 0}


def us(start, n):
    """So many days in a row, with the month first."""
    return pd.Series(pd.date_range(start, periods=n)).dt.strftime("%m/%d/%Y")


def test_the_other_column_tells_the_day_from_the_month():
    april, winter = us("2024-04-01", 12), us("2024-01-01", 60)
    for pair in ((april, winter), (winter, april)):
        read = [timestamps(s) for s in read_alike(*pair)]
        assert {(t.min().month, t.max().month) for t in read} == {(4, 4), (1, 2)}
    gaps = pd.Series(["04/01/2024", None, "n/a"] + ["04/02/2024"] * 30, index=range(5, 38))
    turned, _ = read_alike(gaps, winter)
    assert turned.dropna().iloc[:3].tolist() == ["2024-04-01", "n/a", "2024-04-02"]
    assert turned.isna().equals(gaps.isna())
    assert turned.index.equals(gaps.index)


def test_dates_stay_as_they_are_when_the_other_column_does_not_help():
    april, first = us("2024-04-01", 12), days(50, form="%d/%m/%Y")
    for other in (april, first, pd.Series(["a"]), pd.Series([1]), first.str[:0], days(50)):
        assert read_alike(april, other) == (None, None) == read_alike(other, april)
    assert read_alike(first, us("2024-01-01", 60)) == (None, None)  # each tells for itself


def test_a_test_set_of_a_few_days_with_the_month_first():
    """12 days of April alone look like the 4th of every month."""
    train = frame(600).assign(when=us("2024-01-01", 75).sample(600, replace=True).to_numpy())
    test = frame(300).assign(day=us("2024-04-01", 12).sample(300, replace=True).to_numpy())
    cur, ref = ds(test, datetime="day"), ds(train, datetime="when")
    res = vm.DateOverlap().run(cur, ref)
    assert res.status == "pass" and res.metrics["earlier_share"] == 0
    assert cur.df["day"].str.contains("/").all()  # your table stays as it is


@pytest.mark.parametrize(
    "texts, days",
    [
        (["13/01/2024 2:30 PM", "03/02/2024 11:05 AM"], ["2024-01-13 14:30", "2024-02-03 11:05"]),
        (["01/13/2024 2:30 PM", "03/02/2024 11:05 AM"], ["2024-01-13 14:30", "2024-03-02 11:05"]),
        (["03/01/2024 2:30 PM", "03/02/2024 1:05 am"], ["2024-03-01 14:30", "2024-03-02 01:05"]),
        (["03/01/2024 14:30", "03/02/2024 1:05"], ["2024-01-03 14:30", "2024-02-03 01:05"]),
        (["01/13/2024 12:05:09 am", "1/2/2024 12 p.m."], ["2024-01-13 00:05", "2024-01-02 12:00"]),
        ([" 2024-03-01 ", "2024-03-02"], ["2024-03-01 00:00", "2024-03-02 00:00"]),
    ],
)
def test_the_order_holds_for_the_whole_column(texts, days):
    """With 2:30 PM, pandas read each row by itself: 13/01 with the day first, and 03/02 not."""
    assert timestamps(pd.Series(texts)).dt.strftime("%Y-%m-%d %H:%M").tolist() == days


def test_the_other_column_also_tells_that_the_day_is_first():
    sure, open_ = (pd.Series([f"{d} 2:30 PM"] * 3) for d in ("13/01/2024", "03/02/2024"))
    for pair in ((sure, open_), (open_, sure)):
        assert {timestamps(s)[0].month for s in read_alike(*pair)} == {1, 2}


def test_days_that_are_written_as_numbers():
    """20240131 is a date. An amount, an ID, a year or the seconds since 1970 is none."""
    days = pd.date_range("2023-06-01", periods=400).strftime("%Y%m%d").astype(int)
    s = pd.Series(days)
    odd = s.where(s.index % 50 != 0, 99991231).where(s.index % 40 != 0, 0)
    gaps = s.astype(float).where(s.index % 3 != 0)
    for one in (s, odd, gaps, gaps.astype("Int64"), s.head(1)):
        assert infer_kind(one) == "date"
    assert timestamps(odd).notna().sum() >= 380 and timestamps(gaps)[1] == pd.Timestamp(
        "2023-06-02", tz="UTC"
    )
    ids = pd.Series(np.arange(20240101, 20240501))
    for one in (
        ids,
        s % 10000,
        s // 10000,
        s * 1000,
        pd.Series([1.7067e9, 1.7e9]),
    ):
        assert infer_kind(one) != "date"
