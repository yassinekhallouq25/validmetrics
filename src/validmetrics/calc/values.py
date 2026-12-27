"""Columns as plain numbers or strings, whatever type they are stored in."""

from __future__ import annotations

import re
from numbers import Number
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as pt

from .placeholders import says_no_number

MISSING = "(missing)"
EXACT = 2**53  # a float knows every whole number up to this one
# Not 007, which can be a code, and no more digits than a number can hold.
_PLAIN_NUMBER = re.compile(r"\s*[+-]?(?:(?:0|[1-9]\d{0,14})(?:\.\d*)?|\.\d+)\s*")


def numbers(s: pd.Series) -> np.ndarray:
    """One float per row. Missing, infinite and unreadable values become NaN."""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(v), v, np.nan)


def is_number(s: pd.Series) -> bool:
    """Whether the column is stored as numbers. True and False are none."""
    return pt.is_numeric_dtype(s) and not pt.is_bool_dtype(s)


def is_yes_or_no(s: pd.Series) -> bool:
    """Whether the column holds True and False. One gap makes Python objects of them."""
    return pt.is_bool_dtype(s) or s.dtype == object and pt.infer_dtype(s, skipna=True) == "boolean"


def stored_as_numbers(s: pd.Series) -> pd.Series:
    """True for each value that is a number and no text. A column can hold both, when its parts were
    read one by one."""
    if s.dtype != object:
        return pd.Series(is_number(s), index=s.index)
    return s.map(lambda v: isinstance(v, Number) and not isinstance(v, bool)).astype(bool)


def lost_as_numbers(s: pd.Series) -> pd.Series:
    """True for strings that would lose something if a column became all numbers.

    '1,200' and '5+' would be gaps, the code 007 would be 7, and the last digits of a very long ID
    would change. A word such as 'none' or 'free' may stand for 0, but 'unknown' loses nothing.
    """
    return ~(s.str.fullmatch(_PLAIN_NUMBER) | says_no_number(s)).astype(bool)


def has_decimals(s: pd.Series) -> bool:
    """Whether some of the numbers in a column without gaps are not whole."""
    return is_number(s) and bool((np.mod(s.to_numpy(dtype=float), 1) != 0).any())


def finite(s: pd.Series) -> np.ndarray:
    """Only the values that are real numbers."""
    v = numbers(s)
    return v[np.isfinite(v)]


def infinities(s: pd.Series) -> dict:
    """How many values are infinite, by their name. Usually the result of a division by zero."""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    counts = {"infinity": int((v == np.inf).sum()), "-infinity": int((v == -np.inf).sum())}
    return {name: n for name, n in counts.items() if n}


def strings(s: pd.Series) -> pd.Series:
    """The values that are present, as strings."""
    return s.dropna().astype(object).map(str)


def with_places(s: pd.Series) -> pd.Series:
    """The values that are present, each with its position in the column as its index."""
    return s.set_axis(np.arange(len(s))).dropna()


def name_of(v: Any) -> str:
    """How to write a category. A whole number has no decimals, because one gap in a column of them
    is enough for pandas to turn 1 into 1.0."""
    whole = isinstance(v, (float, np.floating)) and v.is_integer() and abs(v) < 2**64
    return str(int(v) if whole else v)


def categories(s: pd.Series, missing: str = MISSING) -> pd.Series:
    """One string per row, with missing values as a category of their own."""
    if s.dtype == object:
        return s.where(s.notna(), missing).map(name_of).astype(object)
    code, values = pd.factorize(s)  # -1 for a gap
    names = np.array([*map(name_of, values), missing], dtype=object)
    return pd.Series(names[code], index=s.index, dtype=object)


def as_str(values) -> np.ndarray:
    """Class labels as plain strings, so 1, 1.0 and np.int64(1) all agree."""
    return np.array([*map(name_of, np.asarray(values).tolist())], dtype=object)


def in_order(classes) -> list:
    """Class labels, sorted as numbers when every one of them is a number."""
    try:
        return sorted(classes, key=float)
    except ValueError:
        return sorted(classes)


def tally(s: pd.Series, dropna: bool = True) -> pd.Series:
    """Counts per value, most common first.

    Also works for lists, which pandas can't count, and for arrays, which are all different to it.
    A file of Parquet holds lists as arrays.
    """
    if s.dtype != object or not any(isinstance(v, np.ndarray) for v in s):
        try:
            return s.value_counts(dropna=dropna)
        except TypeError:
            pass
    return (strings(s) if dropna else s.astype(object).map(str)).value_counts()


def distinct(s: pd.Series) -> int:
    """Number of different values, not counting missing ones. Also works for lists."""
    try:
        return s.nunique()
    except TypeError:
        return strings(s).nunique()
