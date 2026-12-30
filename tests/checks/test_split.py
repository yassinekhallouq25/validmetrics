"""Checks on a train/test split."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import block, days, ds, frame, survey


def test_new_labels_ids_and_size():
    cur, ref = frame(seed=1).assign(id=range(1200)), frame(seed=2).assign(id=range(5000, 6200))
    assert vm.IndexOverlap().run(ds(cur, index="id"), ds(ref, index="id")).status == "pass"
    assert vm.NewLabels().run(ds(cur), ds(ref)).status == "pass"
    cur.loc[:99, "id"] = range(5000, 5100)
    cur.loc[:99, "y"] = "maybe"
    assert vm.IndexOverlap().run(ds(cur, index="id"), ds(ref, index="id")).status == "fail"
    assert vm.NewLabels().run(ds(cur), ds(ref)).metrics["new_labels"] == 1
    assert vm.SampleSize().run(ds(cur.head(40)), ds(ref)).status == "warn"


def test_rows_on_both_sides_by_chance():
    cur, ref = survey(300, seed=1), survey(600, seed=2)
    res = vm.RowOverlap().run(ds(cur), ds(ref))
    assert res.metrics["overlap_share"] > 0.5 and res.status == "pass"
    assert res.summary.endswith("With so few different values, that can happen by chance.")
    # But not all of them, as when one side was cut from the other.
    for part in (ref, ref.sample(200, random_state=0)):
        assert vm.RowOverlap().run(ds(part), ds(ref)).status == "warn"
    # With numbers that hardly ever repeat, a single shared row is worth a look.
    cur, ref = frame(300, seed=1), frame(600, seed=2)
    assert vm.RowOverlap().run(ds(cur), ds(ref)).status == "pass"
    leaked = pd.concat([cur, ref.head(1)], ignore_index=True)
    res = vm.RowOverlap().run(ds(leaked), ds(ref))
    assert res.status == "warn" and res.metrics["chance.overlap_share"] == 0
    leaked = pd.concat([cur, ref.head(40)], ignore_index=True)
    assert vm.RowOverlap().run(ds(leaked), ds(ref)).status == "fail"


def test_a_few_more_equal_rows_than_chance_explains():
    """Of 20 real tables cut in two at random, 5 were blamed for up to a point more than that."""
    found = vm.core.Measured({"overlap_share": 0.049, "chance.overlap_share": 0.043})
    warn, fail, _ = vm.RowOverlap().default_conditions(found)
    assert warn.op.bounds(found.metrics, "overlap_share") == (None, pytest.approx(0.053))
    assert fail.op.bounds(found.metrics, "overlap_share") == (None, pytest.approx(0.093))
    none = vm.core.Measured({"overlap_share": 0.001})
    assert vm.RowOverlap().default_conditions(none)[0].op.bounds(none.metrics, "overlap_share") == (
        0,
        0,
    )


def test_overlap_survives_a_dtype_change():
    ref = pd.DataFrame({"a": range(100), "c": ["k"] * 100})
    cur = pd.DataFrame({"a": np.arange(95.0, 195), "c": pd.Categorical(["k"] * 100)})
    assert vm.RowOverlap().run(vm.Dataset(cur), vm.Dataset(ref)).metrics["overlap_rows"] == 5
    # One file can hold the same numbers as text, or as categories.
    for start in (0, 2**60):
        old = pd.DataFrame({"a": start + np.arange(100), "b": np.arange(100) / 8})
        for form in (str, "string", "category"):
            new = old[60:].astype(form).reset_index(drop=True)
            for sides in ((new, old), (old, new)):
                res = vm.RowOverlap().run(*map(vm.Dataset, sides))
                assert res.metrics["overlap_rows"] == 40, (form, res.summary)


@pytest.mark.parametrize("form", ["%Y-%m-%d", "%d/%m/%Y", "%Y-%m-%dT%H:%M:%S"])
def test_overlap_reads_dates_that_are_text_on_one_side(form):
    old = frame(seed=2)[["a", "g", "y"]].assign(day=days(1200, seed=2))
    new = frame(300, seed=1)[["a", "g", "y"]].assign(day=days(300, seed=1))
    new.iloc[:50] = old.iloc[:50]
    old.loc[[0, 1], "day"], new.loc[[0, 1], "day"] = None, None
    text = new.assign(day=new["day"].dt.strftime(form))
    text.loc[0, "day"] = "unknown"  # which is no gap, so this row is another one
    res = vm.RowOverlap().run(ds(text), ds(old))
    assert res.status == "fail" and list(np.flatnonzero(res.rows)) == [*range(1, 50)]
    back = vm.RowOverlap().run(ds(old[:300]), ds(text))
    assert back.metrics["overlap_rows"] == 49


def test_overlap_goes_by_the_microsecond():
    """Many files keep no nanoseconds, so one side can have lost them."""
    start = pd.Timestamp("2026-10-25 00:00:00.123456", tz="Europe/Paris")  # with 02:00 twice
    when = pd.Series([start + pd.Timedelta(minutes=2 * k) for k in range(100)])
    old = pd.DataFrame({"when": when + pd.Timedelta(789, "ns"), "x": 1.0})
    settings = dict(datetime="when", features=["when", "x"])
    for later, shared in ((pd.Timedelta(0), 100), (pd.Timedelta(1, "us"), 0)):
        new = vm.Dataset(pd.DataFrame({"when": when + later, "x": 1.0}), **settings)
        res = vm.RowOverlap().run(new, vm.Dataset(old, **settings))
        assert res.metrics["overlap_rows"] == shared


def test_time_order_across_time_zones():
    """Ten o'clock in New York is later than two o'clock in London."""
    df = pd.DataFrame({"x": range(3)})
    before = df.assign(at=pd.Timestamp("2026-01-05 10:00", tz="America/New_York"))
    for clock, share in (("14:00", 1), ("16:00", 0)):
        now = df.assign(at=pd.Timestamp(f"2026-01-05 {clock}", tz="Europe/London"))
        for form in (str, lambda at: at):
            sides = [d.assign(at=d["at"].map(form)) for d in (now, before)]
            sides = [vm.Dataset(d, datetime="at") for d in sides]
            res = vm.DateOverlap().run(*sides)
            assert res.metrics["earlier_share"] == share and res.rows.all() == bool(share)
    ends = [row[1] for row in res.blocks[0]["rows"]]
    assert ends == ["2026-01-05 15:00", "2026-01-05 16:00"]  # both on the clock of the new data


def test_rows_without_an_id_or_a_date():
    cur, ref = frame(300, seed=1), frame(300, seed=2)
    for d, start in ((cur, 1000), (ref, 0)):
        d["id"], d["at"] = np.arange(300.0) + start, pd.date_range("2026-01-01", periods=300)
    cur["at"] += pd.Timedelta(days=400)
    roles = dict(index="id", datetime="at")
    for check, column, one in (
        (vm.IndexOverlap(), "id", "an ID"),
        (vm.DateOverlap(), "at", "a date"),
    ):
        some = cur.assign(**{column: cur[column].where(cur.index > 11)})
        res = check.run(ds(some, **roles), ds(ref, **roles))
        assert res.status == "pass"
        assert res.summary.endswith(f"12 rows have no {one.split()[1]} and don't count.")
        empty = cur.assign(**{column: None})
        for now, old, where in ((empty, ref, ""), (cur, empty, " of the reference")):
            res = check.run(ds(now, **roles), ds(old, **roles))
            assert res.status == "skip" and res.summary == f"No row{where} has {one}"


def test_small_reference():
    frame = pd.DataFrame({"x": range(1000)})
    assert vm.SampleSize().run(frame, frame.head(1)).status == "warn"
    assert vm.SampleSize().run(frame, frame).status == "pass"


@pytest.mark.parametrize(
    "value,text,same",
    [
        (999999999999999, "999999999999999.01", False),
        (1.0, "1.00000000000000001", False),
        (1, "001", False),
        (1e-6, "1e-6", True),
        (2**53 + 1, "9007199254740993.0", True),
        (2**53, "9007199254740993.0", False),
        (-0.0, "+0.00", True),
    ],
)
def test_numeric_text_overlap_preserves_exact_values(value, text, same):
    def side(v):
        return vm.Dataset(pd.DataFrame({"x": range(200), "amount": v}))

    for left, right in [(value, text), (text, value)]:
        result = vm.RowOverlap().run(side(left), side(right))
        assert result.metrics["overlap_rows"] == (200 if same else 0)
        if not same:
            assert result.status == "pass" and not result.fix


def test_rows_that_are_nearly_equal():
    """Such as after rounding, or after a trip through another file format."""
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(50, 9, (800, 3)), columns=list("abc"))
    ref["g"] = rng.choice(["x", "y"], 800)
    cur = pd.DataFrame(rng.normal(50, 9, (400, 3)), columns=list("abc")).assign(g="x")
    assert vm.RowOverlap().run(vm.Dataset(cur), vm.Dataset(ref)).status == "pass"
    copies = ref[:40].copy()
    copies[["a", "b", "c"]] = copies[["a", "b", "c"]].round(3)
    now = pd.concat([cur, copies], ignore_index=True)
    res = vm.RowOverlap().run(vm.Dataset(now), vm.Dataset(ref))
    assert res.status == "warn" and res.metrics["overlap_rows"] == 0
    assert list(np.flatnonzero(res.rows)) == list(range(400, 440))
    assert "40 rows are nearly the same" in res.summary
    now.loc[now.index[400:], "g"] = "z"  # another category is another row
    assert vm.RowOverlap().run(vm.Dataset(now), vm.Dataset(ref)).status == "pass"


@pytest.mark.parametrize("far", [0, 1e6, 1e9, 1e12, 1e15, -1e12])
def test_large_numbers_are_no_copies(far):
    """What counts is how far numbers are apart, wherever they lie."""
    rng = np.random.default_rng(0)
    cur, ref = (pd.DataFrame(rng.normal(size=(1000, 3)) + far, columns=list("abc")) for _ in "ab")
    res = vm.RowOverlap().run(vm.Dataset(cur), vm.Dataset(ref))
    assert res.status == "pass" and res.metrics["near_overlap_rows"] == 0 and not res.fix


def test_long_ids_are_no_copies():
    """A float can't tell 2**60 from 2**60 + 1."""
    rng = np.random.default_rng(0)
    now, old = (pd.DataFrame({"a": rng.normal(size=500).round(3)}) for _ in "ab")
    now["a"], one, other = old["a"], 2**60 + 2 * np.arange(500), 2**60 + 2 * np.arange(500) + 1
    now, old = now.assign(b=old["a"] * 2, n=one), old.assign(b=old["a"] * 2, n=other)
    res = vm.RowOverlap().run(vm.Dataset(now), vm.Dataset(old))
    assert res.metrics["near_overlap_rows"] == res.metrics["overlap_rows"] == 0


@pytest.mark.parametrize("apart, near", [("2000D", 0), ("1h", 0), ("1ms", 300)])
def test_nearly_equal_rows_are_of_the_same_time(apart, near):
    rng = np.random.default_rng(0)
    old = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    old["on"] = pd.date_range("2015-01-01", periods=300)
    now = old.assign(a=old["a"] + 1e-7, on=old["on"] + pd.Timedelta(apart))
    res = vm.RowOverlap().run(vm.Dataset(now), vm.Dataset(old))
    assert res.metrics["near_overlap_rows"] == near and not res.fix  # never remove these unseen
    assert vm.RowOverlap().run(vm.Dataset(old), vm.Dataset(old)).fix


def test_two_columns_and_many_rows_have_near_twins_by_chance():
    rng = np.random.default_rng(0)
    now, old = (pd.DataFrame(rng.random((n, 2)), columns=list("ab")) for n in (2000, 200_000))
    res = vm.RowOverlap().run(vm.Dataset(now), vm.Dataset(old))
    assert res.metrics["near_overlap_share"] > 0.01 and res.status == "pass"
    assert "by chance" in res.summary


def test_the_days_of_both_sides_are_drawn():
    when = pd.Series(pd.date_range("2026-01-01", periods=600, freq="4h"))
    df = pd.DataFrame({"when": when, "x": range(600)})
    old, now = (vm.Dataset(part, datetime="when") for part in (df[:400], df[300:]))
    res = vm.DateOverlap().run(now, old)
    chart = block(res, "Rows in each")
    assert {s["role"]: sum(n for _, n in s["points"]) for s in chart["series"]} == {
        "current": 300, "reference": 400,
    }  # fmt: skip
