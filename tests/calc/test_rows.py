"""Which rows count as equal."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from validmetrics.calc.rows import go_together, mixed_up, row_keys

END = 2**53  # from here on, a float skips whole numbers: 2**53 + 1 becomes 2**53


def repeats(values, dtype=None):
    df = pd.DataFrame({"id": pd.array(values, dtype=dtype), "x": 1.5})
    return row_keys(df).duplicated().tolist()


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
def test_whole_numbers_that_a_float_takes_for_each_other(dtype):
    signs = [1, -1] if dtype.lower() == "int64" else [1]
    for sign in signs:
        near = [sign * v for v in (END - 1, END, END + 1)]
        assert repeats([*near, *near], dtype) == [False] * 3 + [True] * 3
    if dtype[0] in "IU":
        assert repeats([END, None, END + 1, None], dtype) == [False, False, False, True]


def test_the_ends_of_every_type():
    ends = {
        "int64": [-(2**63), -(2**63) + 1, 2**63 - 2, 2**63 - 1],
        "uint64": [2**64 - 2, 2**64 - 1],
    }
    for dtype, values in ends.items():
        assert not any(repeats(values, dtype))
        assert all(repeats([*values, *values], dtype)[len(values) :])


def test_a_zero_has_no_sign():
    assert repeats([0.0, -0.0, 1.0]) == [False, True, False]


def test_numbers_that_the_other_table_holds_as_text():
    df = pd.DataFrame({"id": [1, END + 1, -3], "price": [0.5, 2.0, -0.0]})
    words = pd.DataFrame({"id": ["1", str(END + 1), "-3"], "price": ["0.50", "2.0", "0"]})
    keys = [row_keys(d, numbers=["id", "price"]) for d in (df, words, df.astype("category"))]
    assert keys[0].equals(keys[1]) and keys[0].equals(keys[2])
    codes, numbers = pd.DataFrame({"id": ["01", "1.10"]}), pd.DataFrame({"id": [1, 1.1]})
    same = row_keys(codes, numbers=["id"]) == row_keys(numbers, numbers=["id"])
    assert same.tolist() == [False, True]  # 01 can be a code


def test_columns_that_say_the_same_stay_together():
    rng = np.random.default_rng(0)
    cm = pd.Series(rng.normal(170, 10, 500))
    df = pd.DataFrame({"cm": cm, "inch": cm / 2.54, "kg": rng.normal(70, 9, 500), "g": "x"})
    df["down"], df["one"], df["gap"] = -cm, 1.0, np.nan
    groups = {frozenset(g) for g in go_together(df)}
    assert frozenset({"cm", "inch", "down"}) in groups
    assert sorted(c for g in groups for c in g) == sorted(df)
    mixed = mixed_up(df, 0, go_together(df))
    assert list(mixed) == list(df) and np.allclose(mixed["cm"], mixed["inch"] * 2.54)
    assert not np.allclose(mixed["cm"], df["cm"])
    assert go_together(df[["g"]]) == [["g"]]
    assert len(go_together(df[["cm", "kg"]].assign(odd=df["kg"] * 1j))) == 3


def test_the_same_amount_in_two_units():
    """Counted as two, rows are close to others by chance more often than expected."""

    def table(seed):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({"a": rng.normal(size=600), "b": rng.choice(list("xyz"), 600)})
        return df.assign(other=df["a"] * 2.54)

    now, before = table(0), table(1)
    assert vm.RowOverlap().run(vm.Dataset(now), vm.Dataset(before)).status == "pass"
    assert vm.UnusualRows().run(vm.Dataset(now)).status == "pass"
    now, before = (d.assign(c=np.random.default_rng(len(d)).random(600)) for d in (now, before))
    now.iloc[:30] = before.iloc[:30]
    now.loc[:29, "a"] *= 1 + 1e-6
    assert vm.RowOverlap().run(vm.Dataset(now), vm.Dataset(before)).status == "warn"
