"""Columns that move together, and copies."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame
from validmetrics.checks.quality import links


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
    assert res.metrics["duplicate_columns"] == 1
    assert res.metrics["equivalent_columns"] == 1


def test_a_copy_can_be_saved_in_another_way(recwarn):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"id": rng.permutation(500), "x": rng.normal(size=500)})
    df["id_text"], df["id_float"], df["x_text"] = (
        df["id"].map(str),
        df["id"] * 1.0,
        df["x"].map(str),
    )
    df.loc[3, ["x", "x_text"]] = None
    df["code"] = df["id"].map("{:03}".format).where(df.index < 499, "?")  # no numbers
    long = 2**60 + rng.permutation(500)
    df["long"], df["long_text"] = long, pd.Series(long + 1).map(str)  # equal once they are floats
    df["empty"] = None
    res = vm.DuplicateColumns().run(vm.Dataset(df))
    assert not recwarn.list
    pairs = {tuple(row[:2]) for row in res.blocks[0]["rows"]}
    assert pairs == {("id", "id_text"), ("id", "id_float"), ("x", "x_text")}


def test_a_wide_table_is_searched_in_one_go(monkeypatch):
    """A look at every two of 300 columns took 28 s."""
    rng, looks, same_as = np.random.default_rng(0), [], links._Coded.same_as
    monkeypatch.setattr(links._Coded, "same_as", lambda *two: looks.append(two) or same_as(*two))
    columns = {}
    for i in range(50):
        columns[f"number {i}"] = rng.normal(size=500)
        columns[f"rare {i}"] = (rng.random(500) < 0.04).astype(int)
        columns[f"mostly 0 {i}"] = columns[f"number {i}"] * (rng.random(500) > 0.9)
    df = pd.DataFrame(columns)
    df["copy"], df["other names"] = df["number 7"], df["rare 7"].map({0: "no", 1: "yes"})
    df["almost"] = df["mostly 0 7"].where(rng.random(500) > 0.004, 5)
    res = vm.DuplicateColumns().run(vm.Dataset(df))
    assert (
        res.metrics
        == {"duplicate_columns": 1, "equivalent_columns": 1, "almost_duplicate_columns": 1}
        and len(looks) < 9
    )


def test_copies_are_looked_for_in_all_rows():
    """A large table is searched in some random rows. One that differs elsewhere is no copy."""
    a = pd.Series(np.random.default_rng(0).normal(size=30_000))
    seen = a.sample(20_000, random_state=0).index
    other = a.where(a.index != a.index.difference(seen)[0], 0.0)
    res = vm.DuplicateColumns().run(pd.DataFrame({"a": a, "copy": a, "other": other}))
    assert res.metrics["duplicate_columns"] == res.metrics["almost_duplicate_columns"] == 1
    assert res.fix == 'df = df.drop(columns=["copy"])'


@pytest.mark.parametrize(
    "texts",
    [
        ["1", "01", "2", "02"],
        ["1.1", "1.10", "2.1", "2.10"],
        ["1", "1.0000000000000001", "2", "2.0000000000000001"],
    ],
)
def test_two_codes_are_no_copy_of_one_number(texts):
    """Without the column, nobody could tell them apart any more."""
    numbers = [float(t) for t in texts]
    df = pd.DataFrame({"a": numbers * 100, "b": texts * 100})
    for one in (df, df[["b", "a"]]):
        res = vm.DuplicateColumns().run(one)
        assert res.status == "pass" and not res.fix


def test_a_dependency_is_not_a_deletion_candidate():
    df = pd.DataFrame({"region": ["north", "south"] * 100, "price": [100, 200] * 100})
    result = vm.DuplicateColumns().run(df)
    assert result.metrics["equivalent_columns"] == 1
    assert result.metrics["duplicate_columns"] == 0 and not result.fix
    result = vm.DuplicateColumns().run(df.assign(copy=df.price))
    assert result.fix == 'df = df.drop(columns=["copy"])'
    assert result.metrics["equivalent_columns"] == result.metrics["duplicate_columns"] == 1


@pytest.mark.parametrize("kind", ["int32", "float64", "Int64", "category", "str"])
def test_a_copy_can_be_stored_in_another_way(kind):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.integers(0, 40, 300), "z": rng.normal(size=300)})
    res = vm.DuplicateColumns().run(df.assign(b=df["a"].astype(kind)))
    assert res.status == "warn" and res.fix == 'df = df.drop(columns=["b"])'


def test_matching_objects_with_different_types_are_not_safe_to_drop():
    df = pd.DataFrame({"a": [True, "a"] * 50, "b": [1, "a"] * 50}, dtype=object)
    result = vm.DuplicateColumns().run(df)
    assert not result.fix and result.metrics["duplicate_columns"] == 0


LONG = 2**53 + 1 + 2 * (np.arange(300) % 101)  # a float would round half of these


@pytest.mark.parametrize("kind", ["Int64", "uint64", str, "string", "category", object])
def test_copies_of_long_numbers_keep_all_digits(kind):
    long = pd.Series(LONG)
    df = pd.DataFrame({"id": long, "copy": long.astype(kind), "x": np.arange(300) % 7})
    res = vm.DuplicateColumns().run(df)
    assert res.metrics["duplicate_columns"] == 1 and 'columns=["copy"]' in res.fix


@pytest.mark.parametrize("other", [LONG.astype(float), LONG + 1, (LONG + 1).astype(str)])
def test_long_numbers_that_differ_in_the_last_digit_are_no_copies(other):
    df = pd.DataFrame({"id": LONG, "other": other, "x": np.arange(300) % 7})
    res = vm.DuplicateColumns().run(df)
    assert res.metrics["duplicate_columns"] == 0 and not res.fix


def test_long_numbers_with_gaps_are_compared_as_well():
    gaps = pd.Series(LONG, dtype="Int64").mask(np.arange(300) % 9 == 0)
    df = pd.DataFrame({"id": gaps, "copy": gaps.astype(object), "text": gaps.astype("string")})
    assert vm.DuplicateColumns().run(df).metrics["duplicate_columns"] == 2


@pytest.mark.parametrize("number", [int, float, str, "Int64"])
@pytest.mark.parametrize("truth", [bool, "boolean", object])
def test_true_is_not_the_number_1(truth, number):
    yes = pd.Series(np.arange(300) % 3 == 0)
    df = pd.DataFrame({"yes": yes.astype(truth), "one": yes.astype(int).astype(number)})
    df["same"], df["x"] = yes, np.arange(300) % 7
    res = vm.DuplicateColumns().run(df)
    assert (res.metrics["duplicate_columns"], res.metrics["equivalent_columns"]) == (1, 1)
    assert 'columns=["same"]' in res.fix


@pytest.mark.filterwarnings("error:Casting complex")
@pytest.mark.parametrize("as_objects", [False, True])
def test_numbers_that_differ_in_their_imaginary_part_are_no_copies(as_objects):
    """A float would make the same column of both, and the code would delete one of them."""
    x = np.arange(100) % 3
    df = pd.DataFrame({"a": x + 1j, "b": x + 2j, "c": np.arange(100)})
    df = df.astype(object) if as_objects else df
    res = vm.DuplicateColumns().run(df)
    assert res.metrics["duplicate_columns"] == 0 and "drop" not in res.fix
    assert res.metrics["equivalent_columns"] == 1
    same = vm.DuplicateColumns().run(df.assign(b=df["a"]))
    assert same.metrics["duplicate_columns"] == 1 and "drop" in same.fix


def test_complex_numbers_without_an_imaginary_part_are_plain_ones():
    x = pd.Series([1.5, np.nan, 3.0] * 40)
    df = pd.DataFrame({"a": x, "b": x.astype(complex), "c": range(120)})
    assert vm.DuplicateColumns().run(df).metrics["duplicate_columns"] == 1
    assert (
        vm.DuplicateRows().run(df.assign(c=0)).metrics
        == vm.DuplicateRows().run(df.assign(b=x, c=0)).metrics
    )


def test_rows_that_differ_in_an_imaginary_part_are_no_repeats():
    df = pd.DataFrame({"a": np.arange(100) * 1j, "b": 1.0})
    assert vm.DuplicateRows().run(df).metrics["duplicate_rows"] == 0
