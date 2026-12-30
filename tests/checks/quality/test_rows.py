"""Equal and unusual rows."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import block, ds, frame, survey


def test_rows_that_are_equal_by_chance():
    """In a table with few different values, equal rows are no copies."""
    for check, metric in ((vm.DuplicateRows, "duplicate"), (vm.ConflictingLabels, "conflict")):
        res = check().run(ds(survey()))
        assert res.metrics[f"{metric}_share"] > 0.1 and res.status == "pass", check
        assert "(chance explains up to " in res.conditions[0].text
    df = frame(500)
    res = vm.DuplicateRows().run(ds(pd.concat([df, df.head(60)], ignore_index=True)))
    assert res.status == "fail" and res.metrics["chance.duplicate_share"] == 0
    assert res.conditions[0].text == "Warns above 0.5%"


def test_unusual_rows():
    rng = np.random.default_rng(0)

    def base(seed):
        values = np.random.default_rng(seed).normal(size=(1500, 4))
        return pd.DataFrame(values, columns=list("abcd"))

    quiet = vm.UnusualRows().run(vm.Dataset(base(1)))
    assert quiet.status == "pass" and quiet.summary.endswith("normal for data of this size.")
    odd = base(1)
    odd.iloc[:120] = rng.choice([-4.5, 4.5], (120, 4))
    res = vm.UnusualRows().run(vm.Dataset(odd))
    assert res.status == "warn" and res.rows[:120].mean() > 0.9 and res.rows[120:].mean() < 0.01
    skewed = np.random.default_rng(3).lognormal(0, 1, (1500, 2))  # many far values, none odd
    assert vm.UnusualRows().run(pd.DataFrame(skewed, columns=["a", "b"])).status == "pass"


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64"])
def test_long_numbers_are_told_apart(dtype):
    """A float has no room for all digits of a long ID, so many of them would look the same."""
    many = pd.DataFrame({"account": 2**60 + np.arange(2000), "kind": [1, 2] * 1000}).astype(dtype)
    assert vm.DuplicateRows().run(many).metrics["duplicate_rows"] == 0
    old, new = many[:1200], many[1000:].reset_index(drop=True)
    res = vm.RowOverlap().run(vm.Dataset(new), vm.Dataset(old))
    assert res.metrics["overlap_rows"] == 200 and res.rows[:200].all()


@pytest.mark.parametrize("dtype", ["int64", "Int64", object])
def test_ids_where_a_float_starts_to_skip_numbers(dtype):
    """2**53 + 1 as a float is 2**53. With advice to drop rows, that must not count as the same."""
    rest = pd.DataFrame({"x": np.arange(200), "y": ["yes", "no"] * 100})
    even, odd = (rest.assign(id=pd.Series([v] * 200, dtype=dtype)) for v in (2**53, 2**53 + 1))
    both = pd.concat([even, odd.assign(y=["no", "yes"] * 100)], ignore_index=True)
    assert vm.DuplicateRows().run(both[["x", "id"]]).metrics["duplicate_rows"] == 0
    assert vm.ConflictingLabels().run(ds(both)).metrics["conflict_groups"] == 0
    assert vm.RowOverlap().run(ds(odd), ds(even)).metrics["overlap_rows"] == 0

    again = pd.concat([both, odd[:50]], ignore_index=True)
    res = vm.DuplicateRows().run(again[["x", "id"]])
    assert np.flatnonzero(res.rows).tolist() == [*range(400, 450)]
    assert vm.ConflictingLabels().run(ds(again)).metrics["conflict_groups"] == 50
    res = vm.RowOverlap().run(ds(both), ds(odd))
    assert np.flatnonzero(res.rows).tolist() == [*range(200, 400)]


def test_a_zero_with_a_sign_is_the_same_zero():
    rest = pd.DataFrame({"x": np.arange(200), "y": ["yes", "no"] * 100})
    plus, minus = rest.assign(b=0.0), rest.assign(b=-0.0, y=["no", "yes"] * 100)
    both = pd.concat([plus, minus], ignore_index=True)
    assert vm.DuplicateRows().run(both[["x", "b"]]).metrics["duplicate_rows"] == 200
    assert vm.ConflictingLabels().run(ds(both)).metrics["conflict_groups"] == 200
    assert vm.RowOverlap().run(ds(plus), ds(minus)).metrics["overlap_rows"] == 200


def test_a_gap_is_no_empty_text():
    df = pd.DataFrame({"a": np.arange(200) // 2, "b": ["", None] * 100})
    assert vm.DuplicateRows().run(df).metrics["duplicate_rows"] == 0


def test_an_id_with_two_rows():
    df = pd.DataFrame({"id": np.arange(200), "a": np.random.default_rng(0).normal(size=200)})
    df["when"] = pd.date_range("2024-01-01", periods=200)
    plain, dated = {"index": "id"}, {"index": "id", "datetime": "when"}
    assert vm.RepeatedIds().run(vm.Dataset(df, **plain)).status == "pass"
    assert vm.RepeatedIds().run(vm.Dataset(df)).status == "skip"
    df.loc[[50, 60], "id"] = [3, 4]
    res = vm.RepeatedIds().run(vm.Dataset(df, **plain))
    assert res.status == "warn" and list(np.flatnonzero(res.rows)) == [50, 60]
    back = vm.RepeatedIds().run(vm.Dataset(df, **dated))  # a customer who came back
    assert back.status == "pass" and "with another date" in back.summary
    df.loc[50, "when"] = df.loc[3, "when"]
    same = vm.RepeatedIds().run(vm.Dataset(df, **dated))
    assert same.status == "warn" and list(np.flatnonzero(same.rows)) == [50]
    several = vm.RepeatedIds().run(vm.Dataset(df.assign(id=df["id"] // 4), **plain))
    assert several.status == "info" and "don't have to be unique" in several.summary
    gaps = df.assign(id=df["id"].where(df.index >= 70))  # a missing ID repeats nothing
    assert vm.RepeatedIds().run(vm.Dataset(gaps, **plain)).metrics["repeated_id_rows"] == 0


def test_the_same_id_at_nearly_the_same_time():
    """A float of seconds can't tell two such times apart."""
    first = pd.Timestamp("2024-01-01 00:00:00.000000100")
    when = pd.Series([first, first + pd.Timedelta(1, "ns")] * 10)
    df = pd.DataFrame({"id": np.repeat(np.arange(10), 2), "when": when, "a": range(20)})
    df = pd.concat([df, df.assign(id=df.index + 100)] * 1, ignore_index=True)
    df = pd.concat([df, df[20:].assign(id=lambda d: d["id"] + 100)], ignore_index=True)
    res = vm.RepeatedIds().run(vm.Dataset(df, index="id", datetime="when"))
    assert res.status == "pass" and res.metrics["repeated_id_rows"] == 0
    assert res.metrics["all_id_rows"] == 10


def test_two_missing_dates_are_not_the_same_date():
    df = pd.DataFrame({"id": np.arange(100), "a": np.arange(100)})
    df["when"] = pd.date_range("2024-01-01", periods=100)
    df.loc[1, "id"], df.loc[:1, "when"] = 0, pd.NaT
    res = vm.RepeatedIds().run(vm.Dataset(df, index="id", datetime="when"))
    assert res.metrics["repeated_id_rows"] == 0 and res.metrics["undated_id_rows"] == 2
    assert res.status == "warn" and not res.fix and "nobody can tell" in res.summary


def test_only_copies_can_go():
    """Two rows with one ID and other values: nobody knows which one is right."""
    df = pd.DataFrame({"id": np.arange(100), "a": np.arange(100)})
    df.loc[1] = df.loc[0]
    assert vm.RepeatedIds().run(vm.Dataset(df, index="id")).fix
    df.loc[1, "a"] = 77
    res = vm.RepeatedIds().run(vm.Dataset(df, index="id"))
    assert res.status == "warn" and not res.fix and "look which one is right" in res.summary


def test_a_strict_key():
    df = pd.DataFrame({"id": np.arange(100) // 2, "when": pd.date_range("2024", periods=100)})
    roles = {"index": "id", "datetime": "when"}
    df["a"] = 1.0
    assert vm.RepeatedIds().run(vm.Dataset(df, **roles)).status == "info"
    res = vm.RepeatedIds(strict=True).run(vm.Dataset(df, **roles))
    assert res.status == "fail" and res.metrics["repeated_id_rows"] == 50
    gap = df.assign(id=pd.Series(np.arange(100.0)).where(df.index > 0))
    res = vm.RepeatedIds(strict=True).run(vm.Dataset(gap, **roles))
    assert res.status == "fail" and res.metrics["missing_ids"] == 1


def test_unusual_rows_are_drawn_among_the_others():
    df = frame(1500).drop(columns=["y"]).assign(c=np.random.default_rng(5).normal(size=1500))
    df.loc[:9, ["a", "c"]] = [[9.0, -9.0]] * 10
    res = vm.UnusualRows().run(df)
    chart = block(res, "Unusual rows among the others")
    odd, others = chart["series"]
    assert {chart["x_title"], chart["y_title"]} == {"a", "c"}
    assert len(others["points"]) == 400
    assert sum(abs(x) == abs(y) == 9 for x, y in odd["points"]) == 10
