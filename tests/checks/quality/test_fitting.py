"""Columns that belong together, such as a total and its parts."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm


def orders(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    net, count = rng.lognormal(3, 1, n).round(2), rng.integers(1, 30, n)
    tax = (net * rng.choice([0.05, 0.2], n)).round(2)
    begin = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    end = begin + pd.to_timedelta(rng.integers(0, 60, n), unit="D")
    return pd.DataFrame(
        {
            "net": net,
            "tax": tax,
            "gross": (net + tax).round(2),
            "count": count,
            "all": (count * net).round(2),
            "begin": begin,
            "end": end,
        }
    )


@pytest.mark.parametrize(
    "column, rule",
    [("gross", "gross = net + tax"), ("all", "all = net * count"), ("end", "end is not before")],
)
def test_rows_that_break_a_rule(column, rule):
    df, off = orders(), pd.Timedelta(90, "D") if column == "end" else 5.0
    healthy = vm.BrokenRules().run(vm.Dataset(df))
    assert healthy.status == "pass" and "rules" in healthy.summary
    df.loc[10:29, column] -= off
    res = vm.BrokenRules().run(vm.Dataset(df))
    assert res.status == "warn" and rule in res.summary and column in res.features
    assert set(np.flatnonzero(res.rows)) == set(range(10, 30))


def test_no_rule_where_there_is_none():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(500, 6)), columns=list("abcdef"))
    df["nearly a"] = df["a"] + rng.normal(0, 0.01, 500)
    df["zero"] = np.where(rng.random(500) < 0.05, 1.0, 0.0)  # b + zero is nearly always b
    df["b again"] = df["b"]
    one, other = (pd.Timestamp("2024-01-01") + pd.to_timedelta(d, unit="D") for d in (df.a, df.b))
    res = vm.BrokenRules().run(vm.Dataset(df.assign(one=one, other=other)))
    assert res.status == "info" and "nothing was tested" in res.summary


def test_it_needs_columns_and_rows():
    df = orders()
    assert vm.BrokenRules().run(vm.Dataset(df[["net", "tax"]])).status == "skip"
    assert vm.BrokenRules().run(vm.Dataset(df[:50])).status == "skip"
    gaps = df.assign(tax=df["tax"].where(df.index % 3 > 0))
    assert vm.BrokenRules().run(vm.Dataset(gaps)).status == "pass"


@pytest.mark.parametrize("before", [0, 25, 60, 97])
def test_the_place_of_the_columns_does_not_matter(before):
    df, rng = orders()[["net", "tax", "gross"]], np.random.default_rng(1)
    df.loc[:9, "gross"] += 5
    others = pd.DataFrame({f"other{i}": rng.normal(size=len(df)) for i in range(before)})
    res = vm.BrokenRules().run(vm.Dataset(pd.concat([others, df], axis=1)))
    assert res.status == "warn" and "gross = net + tax" in res.summary and not res.left_out


def test_columns_that_it_did_not_look_at():
    rng = np.random.default_rng(1)
    many = pd.DataFrame({f"c{i}": rng.normal(size=200) for i in range(103)})
    res = vm.BrokenRules().run(vm.Dataset(many))
    assert set(res.left_out) == {"c100", "c101", "c102"} and "Not checked" in res.summary
    assert res.metrics["coverage"] == pytest.approx(100 / 103)


def test_columns_of_zeros_take_no_time(monkeypatch):
    """Nearly all rows of three such columns fit together, because 0 + 0 is 0. To look at all rows
    of each three took minutes for a wide table."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(3000, 30)) * (rng.random((3000, 30)) < 0.01))
    df = df.add_prefix("w").assign(net=rng.gamma(2, 20, 3000), tax=rng.gamma(2, 5, 3000))
    df["total"] = df["net"] + df["tax"]
    df.loc[:9, "total"] += 5
    looked, whole = [], vm.BrokenRules._rule
    monkeypatch.setattr(
        vm.BrokenRules, "_rule", lambda *a: looked.append(a[1:4]) or whole(*a), raising=True
    )
    res = vm.BrokenRules().run(vm.Dataset(df))
    assert res.metrics["broken_rules"] == 1 and "total = net + tax" in res.summary
    assert len(looked) < 100


def test_a_rule_where_most_rows_have_a_gap():
    df = orders(3000)[["net", "tax", "gross"]]
    df.loc[:9, "gross"] += 5
    df.loc[df.index % 12 > 0, "tax"] = np.nan
    res = vm.BrokenRules().run(vm.Dataset(df))
    assert res.status == "warn" and res.metrics["broken_rules"] == 1


def test_a_rule_and_the_rows_that_break_it_are_drawn():
    df = orders()
    df.loc[:19, "gross"] += 5
    res = vm.BrokenRules().run(df)
    chart = next(b for b in res.blocks if b.get("diagonal"))
    wrong, right = (s["points"] for s in chart["series"])
    assert len(wrong) == 20 and all(abs(abs(x - y) - 5) < 0.02 for x, y in wrong)
    assert len(right) == 300 and all(abs(x - y) < 0.02 for x, y in right)
