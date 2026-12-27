"""Columns in the plainest type that holds the same values."""

from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from validmetrics.calc.storage import alike, plain, with_columns


def objects(*values):
    return pd.Series(values, dtype=object)


def plainly(df):
    return with_columns(df, {c: plain(df[c]) for c in df})


def test_numbers_and_dates_become_what_they_are():
    df = pd.DataFrame(
        {
            "price": objects(Decimal("1.50"), None, Decimal("3")),
            "count": objects(Decimal("2.00"), Decimal("10"), Decimal("7")),
            "gap": objects(1, None, 3),
            "both": objects(1, 2.5, np.float32(0.5)),
            "id": objects(2**60, None, 2**60 + 1),
            "day": objects(date(2026, 1, 1), None, date(2026, 3, 1)),
        }
    ).set_axis([5, 5, 7])
    before, out = df.copy(), plainly(df)
    pd.testing.assert_frame_equal(df, before)  # the table that you pass stays as it is
    assert out.index.equals(df.index) and list(out) == list(df)
    assert out["price"].dtype == float and out["price"].tolist()[::2] == [1.5, 3.0]
    assert out["count"].dtype.kind == "i" and out["count"].tolist() == [2, 10, 7]
    assert out["gap"].dtype == float and out["both"].tolist() == [1.0, 2.5, 0.5]
    assert out["id"].tolist()[::2] == [2**60, 2**60 + 1]  # a float can't tell them apart
    assert out["day"].dtype.kind == "M" and out["day"].iloc[2] == pd.Timestamp("2026-03-01")
    assert all(out[c].isna().equals(df[c].isna()) for c in df)


def test_nothing_gets_lost():
    df = pd.DataFrame(
        {
            "words": objects("a", None),
            "mixed": objects(1, "1"),
            "flag": objects(True, None),
            "huge": objects(2**70, 2**70 + 1),
            "lists": objects([1], [2]),
            "int": [1, 2],
        }
    )
    assert plainly(df) is df
    never = pd.DataFrame({"end": objects(date(2026, 1, 1), date(9999, 12, 31))})
    assert str(plainly(never)["end"].iloc[1])[:4] == "9999"  # not every pandas has room for it


def test_what_arrow_holds_can_be_checked():
    pa = pytest.importorskip("pyarrow")
    when = pd.date_range("2026-01-01", periods=300, freq="h")
    values = {
        "price": (pa.decimal128(18, 2), [None, *(Decimal(i) / 4 for i in range(299))]),
        "ns": (pa.timestamp("ns"), [None, *when[1:]]),
        "zone": (pa.timestamp("ns", tz="Europe/Paris"), list(when)),
        "day": (pa.date32(), [None, *when[1:].date]),
        "list": (pa.list_(pa.int64()), [[1, 2], [3], None] * 100),
        "pair": (pa.struct([("a", pa.int64())]), [{"a": i % 2} for i in range(300)]),
    }
    df = pd.DataFrame(
        {c: pd.Series(pa.array(v, type=t), dtype=pd.ArrowDtype(t)) for c, (t, v) in values.items()}
    )
    out = plainly(df)
    assert out["price"].dtype == float and out["price"].isna().sum() == 1
    assert [out[c].dtype.kind for c in ("ns", "zone", "day")] == ["M"] * 3
    data = vm.Dataset(df.assign(y=["yes", "no", "no"] * 100), "y", datetime="ns")
    report = vm.full_suite().run(data, data)
    assert report.counts["error"] == 0, report


def test_a_column_is_stored_like_the_one_it_is_compared_with():
    ones, flags = pd.Series([1, 0, 1]), pd.Series([True, False, True], index=[2, 2, 5])
    assert alike(flags, ones).tolist() == [1, 0, 1] and alike(flags, ones).index.equals(flags.index)
    assert alike(ones, flags) is None and alike(flags, flags) is None
    for dtype in ("boolean", object, "category"):
        assert alike(flags.astype(dtype), ones).tolist() == [1, 0, 1], dtype
    gap = alike(objects(True, None, False), ones)
    assert gap.isna().tolist() == [False, True, False] and gap.tolist()[::2] == [1, 0]
    empty = pd.Series([np.nan] * 3)  # it says nothing about how the other one is stored
    assert alike(flags, empty) is None and alike(objects("a", "b", "c"), ones) is None

    exact = pd.Series([0.1, 0.2, np.nan])
    coarse = exact.astype("float32")
    assert not (exact[:2] == coarse[:2]).any() and alike(coarse, exact) is None
    assert (alike(exact, coarse)[:2] == coarse[:2]).all()
    assert alike(exact, ones) is None and alike(ones, coarse).tolist() == [1, 0, 1]
