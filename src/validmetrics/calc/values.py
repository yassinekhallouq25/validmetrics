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
# A number such as 12,50 or 1.234,50 or 1 234,50.
COMMA = r"[-+]?(?:\d{1,3}(?:[\s.]\d{3})+|\d+),\d+"
# A number such as $1,234.50, 12% or 1.234,50 €.
_MONEY = r"(?:[$€£¥₹]|USD|EUR|GBP|CHF)"
_SIGNED = rf"[-+]?(?:{_MONEY}\s*)?[-+]?%s(?:\s*(?:{_MONEY}|%%))?"
POINT = _SIGNED % r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
SIGNED_COMMA = _SIGNED % COMMA.replace("[-+]?", "")
# Not 007, which can be a code, and no more digits than a number can hold.
_PLAIN_NUMBER = re.compile(r"\s*[+-]?(?:(?:0|[1-9]\d{0,14})(?:\.\d*)?|\.\d+)\s*")


def numbers(s: pd.Series) -> np.ndarray:
    """One float per row. Missing, infinite and unreadable values become NaN."""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(v), v, np.nan)


def is_number(s: pd.Series) -> bool:
    """Whether the column is stored as numbers. True and False are none, and neither are complex
    numbers, because a float would lose a part of them."""
    return pt.is_numeric_dtype(s) and not pt.is_bool_dtype(s) and s.dtype.kind != "c"


def is_yes_or_no(s: pd.Series) -> bool:
    """Whether the column holds True and False. One gap makes Python objects of them."""
    return pt.is_bool_dtype(s) or s.dtype == object and pt.infer_dtype(s, skipna=True) == "boolean"


def stored_as_numbers(s: pd.Series) -> pd.Series:
    """True for each value that is a number and no text. A column can hold both, when its parts were
    read one by one."""
    if s.dtype != object:
        return pd.Series(is_number(s), index=s.index)
    return s.map(lambda v: isinstance(v, Number) and not isinstance(v, bool)).astype(bool)


def amounts_with_signs(s: pd.Series) -> pd.Series:
    """True for each text that is an amount to people only, such as $1,234.50 or 12%."""
    texts = strings(s)
    dressed = texts.str.fullmatch(rf"(?:{POINT}|{SIGNED_COMMA})")
    return dressed & pd.to_numeric(texts, errors="coerce").isna()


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


def float_type(s: pd.Series) -> Optional[np.dtype]:
    """How a column stores its decimals, or None when it holds whole numbers or no numbers."""
    stored = getattr(s.dtype, "numpy_dtype", s.dtype)
    return stored if isinstance(stored, np.dtype) and stored.kind == "f" else None


def rounding(level: Any, stored: Optional[np.dtype], steps: int = 4) -> np.ndarray:
    """How far two decimals of this size can be apart and still say the same thing: a few of the
    steps from one float to the next. 0.1 + 0.2 is one step above 0.3.

    It is 0 for whole numbers, and where it would be half of one or more. Such a difference is real.
    """
    if stored is None:
        return np.zeros(np.shape(level))
    with np.errstate(over="ignore", invalid="ignore"):
        room = steps * np.spacing(np.abs(np.asarray(level)).astype(stored)).astype(float)
    return np.where(room < 0.5, room, 0.0)


def long_start(*columns: pd.Series) -> int:
    """Where to count from, so that no digit of long whole numbers gets lost: the smallest of them.
    It is 0 when a float has room for all, which is nearly always."""
    whole = [s.dropna() for s in columns if s.dtype.kind in "iu"]
    ends = [(int(s.min()), int(s.max())) for s in whole if len(s)]
    if not any(max(-low, high) >= EXACT for low, high in ends):
        return 0
    return min(low for low, _ in ends)


def counted_from(s: pd.Series, start: int) -> np.ndarray:
    """Like ``numbers``, but less ``start``, taken away before anything is rounded."""
    if not start:
        return numbers(s)
    there = s.notna().to_numpy()
    known = s[there] if is_number(s) else pd.to_numeric(s[there], errors="coerce")
    out = np.full(len(s), np.nan)
    if known.dtype.kind in "iu":
        out[there] = (known.astype(object).to_numpy() - start).astype(float)
    else:
        near = float(start)
        out[there] = (numbers(known) - near) - float(start - int(near))
    return out


def counted_back(v: np.ndarray, start: int) -> Any:
    """The numbers that ``counted_from`` was given: whole ones, when all of them were."""
    if not start:
        return v
    there = np.isfinite(v)
    if not (v[there] == np.round(v[there])).all():
        return v + float(start)
    values = [int(x) + start for x in v[there]]
    large = max(values, default=0) >= 2**63
    if there.all():
        return np.array(values, dtype="uint64" if large else "int64")
    out = pd.Series(pd.NA, index=range(len(v)), dtype="UInt64" if large else "Int64")
    out[there] = values
    return out.array


def from_the_smallest(*columns: pd.Series) -> list:
    """The finite numbers of some columns. Whole ones are counted from the smallest of all, because
    long IDs only differ in digits for which a float has no room. Others are counted from their
    middle where they are close together and far from zero, such as seconds since 1970."""
    if all(s.dtype.kind in "iu" for s in columns):
        known = [s.dropna() for s in columns]
        start, end = min(int(s.min()) for s in known), max(int(s.max()) for s in known)
        if end - start < EXACT:
            form = np.dtype("int64" if start < 0 else "uint64")
            return [(s.to_numpy(dtype=form) - form.type(start)).astype(float) for s in known]
    start = long_start(*columns)
    if start:
        found = [counted_from(s, start) for s in columns]
        return [v[np.isfinite(v)] for v in found]
    return _from_the_middle(columns)


def _from_the_middle(columns: Sequence) -> list:
    """The finite numbers, less their median when it is far larger than what they differ by. What
    is only rounding is gone then, and what is more than that can be measured."""
    found = [finite(s) for s in columns]
    every = np.concatenate(found)
    if not len(every):
        return found
    low, middle, high = np.quantile(every, [0.25, 0.5, 0.75])
    if not abs(middle) > 1e3 * (high - low):
        return found
    away = [v - middle for v in found]
    if not all(np.isfinite(v).all() for v in away):
        return found
    if (every == np.round(every)).all():
        return away
    step = 2 * max(float(rounding(middle, float_type(s), 16)) for s in columns)
    return [np.round(v / step) * step for v in away] if step else away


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


def changed_as_numbers(s: pd.Series, now: pd.Series) -> pd.Series:
    """True for each value that says something else after a column became numbers, such as a long
    one that was rounded, or the code 007.

    now: the column as numbers. A value that is a gap there is not looked at
    """
    here = now.notna()
    before, after = names_of_numbers(s[here]), names_of_numbers(now[here])
    return (before != after).reindex(s.index, fill_value=False)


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
