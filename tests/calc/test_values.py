"""Values as plain strings and numbers, whatever they are stored as."""

import numpy as np
import pandas as pd

import validmetrics as vm
from validmetrics.calc.values import (
    GAP,
    as_str,
    categories,
    distinct,
    lost_as_numbers,
    shown,
    stored_as_numbers,
    tally,
)


def test_numbers_and_texts_in_one_column():
    parts = pd.Series([1, "1", 2.5, np.int64(3), "x", True], dtype=object)
    assert stored_as_numbers(parts).tolist() == [True, False, True, True, False, False]
    assert stored_as_numbers(pd.Series([1, 2])).all()
    assert not stored_as_numbers(pd.Series(["1", "2"])).any()


def test_what_gets_lost_when_a_text_becomes_a_number():
    kept = pd.Series(["1", " 2.50 ", "-3", "+0.5", ".5", "10", "0", "unknown", "N/A", ""])
    lost = pd.Series(["1,200", "5+", "<1", "12%", "007", "V57", "none", "-", "9" * 16, "1e5"])
    assert not lost_as_numbers(kept).any() and lost_as_numbers(lost).all()


def test_a_whole_number_has_one_name():
    """One gap in a column of whole numbers is enough for pandas to turn 1 into 1.0."""
    gap = pd.Series([1.0, None, 0.0], index=[4, 4, 2])
    assert categories(gap).tolist() == ["1", GAP, "0"]
    assert categories(gap).index.equals(gap.index)
    for dtype in (object, "category", "Float64", "float32"):
        assert categories(gap.astype(dtype)).tolist() == ["1", GAP, "0"], dtype
    assert categories(pd.Series([1, 0])).tolist() == ["1", "0"]
    half = pd.Series([0.5, 1.0, np.inf, 1e300, -0.0])
    assert categories(half).tolist() == ["0.5", "1", "inf", "1e+300", "0"]
    assert categories(pd.Series([True, "x", [1], None], dtype=object)).tolist() == [
        "True",
        "x",
        "[1]",
        GAP,
    ]
    assert as_str([1, 1.0, 0.5, np.nan]).tolist() == ["1", "1", "0.5", "nan"]


def test_lists_and_arrays_are_counted_by_what_they_hold():
    """A file of Parquet holds lists as arrays, and to pandas each array is another value."""
    for kind in (list, np.array):
        tags = pd.Series([kind([1, 2]) for _ in range(99)] + [kind([3]), None], dtype=object)
        assert tally(tags).tolist() == [99, 1] and tally(tags, dropna=False).sum() == 101
        assert distinct(tags) == 2
        res = vm.ConstantColumns().run(pd.DataFrame({"tags": tags[:99], "a": range(99)}))
        assert res.metrics["constant_columns"] == 1, kind


def test_a_gap_is_no_text_of_yours():
    """Whatever a text says, and in every way a column can be stored."""
    for dtype in (object, "category", "string"):
        both = pd.Series(["(missing)", None, "a"], dtype=dtype)
        names = categories(both).tolist()
        assert names == ["(missing)", GAP, "a"] and len({*names}) == 3, dtype
        assert shown(names) == ["(missing)", "(missing value)", "a"]
    assert shown(["a", GAP]) == ["a", "(missing)"]
    assert shown([GAP], every=["(missing)", "(missing value)"]) == ["(missing value value)"]
