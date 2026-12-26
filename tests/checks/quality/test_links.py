"""Columns that move together, and copies."""

import numpy as np
import pandas as pd

import validmetrics as vm
from samples import ds, frame


def test_correlation_matrix():
    df = frame()
    df["twin"], df["far"] = df["a"] * 2, -df["b"] + np.random.default_rng(0).normal(0, 0.5, 1200)
    res = vm.CorrelatedFeatures().run(ds(df))
    grid = res.blocks[0]
    assert grid["title"] == "Correlation matrix" and grid["rows"] == ["a", "b", "g", "twin", "far"]
    assert np.argwhere(np.triu(grid["values"], 1) > 0.95).tolist() == [[0, 3]]
    assert sorted(map(list, grid["marks"])) == [[0, 3], [3, 0]]  # what is above the limit
    assert grid["values"][1][4] < -0.8  # a correlation has a direction
    pairs = grid["pairs"]
    assert pairs["kinds"]["g"] == "cat" and pairs["rows"] == len(pairs["current"]["a"]) == 300
    assert "reference" not in pairs
    assert vm.CorrelatedFeatures().run(ds(df), examples=False).blocks[0]["pairs"] is None
    calm = vm.CorrelatedFeatures().run(ds(df.drop(columns="twin")))
    assert calm.status == "pass" and "The strongest is -0.9" in calm.summary


def test_unique_names_say_nothing():
    df = frame().assign(name=np.random.default_rng(0).permutation([f"n{i}" for i in range(1200)]))
    df["mail"] = np.random.default_rng(1).permutation([f"m{i}@x.org" for i in range(1200)])
    by_label = df.sort_values("y")  # files are often sorted by the label
    assert vm.LabelLeakage().run(ds(by_label[["name", "mail", "y"]])).metrics["max_power"] < 0.1
    grid = vm.CorrelatedFeatures().run(ds(df)).blocks[0]
    i, j = (grid["rows"].index(c) for c in ("name", "mail"))
    assert abs(grid["values"][i][j]) < 0.1


def test_columns_of_lists():
    df = frame(300).assign(tags=[[i % 3, 1] for i in range(300)])
    for check in (vm.CorrelatedFeatures, vm.CorrelationChange, vm.ColumnProfile):
        res = check().run(ds(df), ds(df.sample(frac=1, random_state=0)))
        assert res.status in ("pass", "info"), res.summary
    twin = df.assign(kind=[f"kind {i % 3}" for i in range(300)])
    assert vm.CorrelatedFeatures().run(ds(twin)).metrics["redundant_pairs"] == 1


def test_duplicate_columns():
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "g": rng.choice(list("xyz"), n),
            "id": range(n),
        }
    )
    assert vm.DuplicateColumns().run(vm.Dataset(df)).status == "pass"
    df["copy"] = df["a"]
    df["renamed"] = df["g"].map({"x": "one", "y": "two", "z": "three"})
    df["almost"] = df["b"].where(rng.random(n) > 0.004, 0)
    res = vm.DuplicateColumns().run(vm.Dataset(df))
    pairs = {tuple(row[:2]) for row in res.blocks[0]["rows"]}
    assert pairs == {("a", "copy"), ("g", "renamed"), ("b", "almost")}
    assert res.metrics["duplicate_columns"] == 2


def test_copies_are_looked_for_in_all_rows():
    """A large table is searched in some random rows. One that differs elsewhere is no copy."""
    a = pd.Series(np.random.default_rng(0).normal(size=30_000))
    seen = a.sample(20_000, random_state=0).index
    other = a.where(a.index != a.index.difference(seen)[0], 0.0)
    res = vm.DuplicateColumns().run(pd.DataFrame({"a": a, "copy": a, "other": other}))
    assert res.metrics["duplicate_columns"] == res.metrics["almost_duplicate_columns"] == 1
    assert res.fix == 'df = df.drop(columns=["copy"])'
