"""Which rows count as equal."""

import pandas as pd
import pytest

from validmetrics.calc.rows import row_keys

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
