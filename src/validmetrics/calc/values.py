"""Columns as plain numbers or strings, whatever type they are stored in."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from numbers import Number
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from pandas.api import types as pt

from .placeholders import says_no_number

# What stands for a missing value among the names of categories. No text of yours is that, and no
# reader ever sees it (see ``shown``).
GAP = "\ue000gap\ue000"
# A float knows every whole number below this one. 2**53 + 1 as a float is 2**53 too.
EXACT = 2**53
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


def from_the_smallest(*columns: pd.Series) -> list:
    """The finite numbers of some columns. Whole ones are counted from the smallest of all, because
    long IDs only differ in digits for which a float has no room."""
    if all(s.dtype.kind in "iu" for s in columns):
        known = [s.dropna() for s in columns]
        start, end = min(int(s.min()) for s in known), max(int(s.max()) for s in known)
        if end - start < EXACT:
            form = np.dtype("int64" if start < 0 else "uint64")
            return [(s.to_numpy(dtype=form) - form.type(start)).astype(float) for s in known]
    return [finite(s) for s in columns]


def near_one(*samples: np.ndarray) -> tuple:
    """(the samples in a unit where their largest number is about 1, the power of 2 of that unit).

    A float has no room for the square of 1e200, and takes that of 1e-200 for 0. So whatever works
    with squares, such as a spread, needs this first. To divide by a power of 2 changes no digit.
    """
    power = int(np.frexp(max(np.abs(v).max(initial=0) for v in samples))[1])
    return [np.ldexp(v, -power) for v in samples], power


def infinities(s: pd.Series) -> dict:
    """How many values are infinite, by their name. Usually the result of a division by zero."""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    counts = {"infinity": int((v == np.inf).sum()), "-infinity": int((v == -np.inf).sum())}
    return {name: n for name, n in counts.items() if n}


def number_or_none(v: Any, what: str) -> Optional[float]:
    """What a function of yours returned. It can also be none, or an infinite number, which is for
    the caller to judge. ``what`` starts the message when it is something else."""
    try:
        return None if v is None or v is pd.NA else float(v)
    except (TypeError, ValueError):
        raise TypeError(f"{what} returned a {type(v).__name__}, not a number") from None


def strings(s: pd.Series) -> pd.Series:
    """The values that are present, as strings."""
    return s.dropna().astype(object).map(str)


def with_places(s: pd.Series) -> pd.Series:
    """The values that are present, each with its position in the column as its index."""
    return s.set_axis(np.arange(len(s))).dropna()


def name_of(v: Any) -> str:
    """How to write a category. A whole number has no decimals, because one gap in a column of them
    is enough for pandas to turn 1 into 1.0. An array looks like a list. By itself, numpy leaves out
    the middle of a long one."""
    v = v.tolist() if isinstance(v, np.ndarray) else v
    whole = isinstance(v, (float, np.floating)) and v.is_integer() and abs(v) < 2**64
    return str(int(v) if whole else v)


def categories(s: pd.Series) -> pd.Series:
    """One string per row, and ``GAP`` where there is no value."""
    if s.dtype == object:
        return s.where(s.notna(), GAP).map(name_of).astype(object)
    code, values = pd.factorize(s)  # -1 for a gap
    stored = s.dtype.categories.dtype if isinstance(s.dtype, pd.CategoricalDtype) else s.dtype
    if str(stored).lower() == "float32":
        values = np.asarray(values, dtype="float32")  # or Python makes 0.10000000149011612 of 0.1
    names = np.array([*map(name_of, values), GAP], dtype=object)
    return pd.Series(names[code], index=s.index, dtype=object)


_NUMBER_TEXT = re.compile(r"[+-]?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _number_key(text: str) -> str:
    """Compare decimal spellings exactly, without rounding long IDs or expanding exponents."""
    value = text.strip()
    if not _NUMBER_TEXT.fullmatch(value):
        return text
    try:
        number = Decimal(value)
    except InvalidOperation:
        return text
    if not number:
        return "0"
    sign, digits, exponent = number.as_tuple()
    coefficient = "".join(map(str, digits)).rstrip("0")
    return f"{'-' if sign else ''}{coefficient}e{exponent + len(digits) - len(coefficient)}"


def names_of_numbers(s: pd.Series) -> pd.Series:
    """Like ``categories``, but the text "8.0" has the name of the number 8. The code 007 keeps its
    own."""
    return categories(s).map(_number_key)


def name_of_gap(names: Iterable[str]) -> str:
    """What to call the missing values beside these categories: "(missing)", unless one of them is
    a text of yours with that name."""
    word, taken = "(missing)", {*names}
    while word in taken:
        word = word[:-1] + " value)"
    return word


def shown(names: Sequence[str], every: Optional[Iterable[str]] = None) -> list:
    """Categories as a reader sees them.

    every: all of the column, when these are only some of them
    """
    word = name_of_gap(names if every is None else every) if GAP in names else ""
    return [word if name == GAP else name for name in names]


def as_str(values) -> np.ndarray:
    """Class labels as plain strings, so 1, 1.0 and np.int64(1) all agree."""
    if str(getattr(values, "dtype", "")) == "Float32":  # some versions make 64 bits of these
        values = values.to_numpy(dtype="float32", na_value=np.nan)
    v = np.asarray(values)
    v = v if v.dtype == "float32" else v.tolist()  # see ``categories``
    return np.array([*map(name_of, v)], dtype=object)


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
    return (strings(s) if dropna else s.astype(object).map(str, na_action="ignore")).value_counts(
        dropna=dropna
    )


def distinct(s: pd.Series) -> int:
    """Number of different values, not counting missing ones. Also works for lists."""
    try:
        return s.nunique()
    except TypeError:
        return categories(s.dropna()).nunique()
