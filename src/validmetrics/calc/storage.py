"""The plainest way to store a column, so that a check sees what it says and not how it came.

A database can send the number 1.5 as a Decimal, a file can keep dates in a type of Arrow, and a
table built row by row can hold plain Python objects.
"""

from __future__ import annotations

import warnings
from decimal import Decimal
from typing import Any, Optional

import numpy as np
import pandas as pd
from pandas.api import types as pt

from .damage import mended
from .values import (
    EXACT,
    finite,
    float_type,
    is_number,
    is_yes_or_no,
    rounding,
    stored_as_numbers,
)

_NUMBERS = ("integer", "floating", "mixed-integer-float", "decimal")
_DATES = ("date", "datetime", "datetime64")


def with_columns(df: pd.DataFrame, new: dict) -> pd.DataFrame:
    """The table with these columns in place of its own, but for those that are None. The table that
    you pass stays as it is."""
    new = {c: s for c, s in new.items() if s is not None}
    if not new:
        return df
    out = df.copy(deep=False)
    for c, s in new.items():
        out[c] = s
    return out


# ---- one column ----


def plain(s: pd.Series) -> Optional[pd.Series]:
    """Numbers stored as numbers, dates as dates, and texts without half characters. None when the
    column is plain already, or can't be."""
    full = in_full(s)
    if full is not s:
        found = plain(full)
        return full if found is None else found
    arrow = isinstance(s.dtype, getattr(pd, "ArrowDtype", ())) and s.dtype.kind not in "iufbU"
    if arrow:  # pandas can do little with its dates, decimals and lists
        import pyarrow

        s = pyarrow.array(s.array).to_pandas(date_as_object=False).set_axis(s.index)
    of_python = s.dtype == object or getattr(s.dtype, "storage", "") == "python"
    found = _from_objects(s) if of_python else None
    return s if arrow and found is None else found


def without_sparse(df: pd.DataFrame) -> pd.DataFrame:
    """The table with dense columns in place of its sparse ones."""
    kinds = dict(zip(df.columns, df.dtypes))
    sparse = [c for c, kind in kinds.items() if isinstance(kind, pd.SparseDtype)]
    return with_columns(df, {c: df[c].sparse.to_dense() for c in sparse})


def in_full(s: pd.Series) -> pd.Series:
    """The same column, unless it is a sparse one or holds complex numbers.

    A sparse column becomes a dense one, because each version of pandas counts and joins those in a
    way of its own. Numbers with an imaginary part become texts: no check has an order for them, and
    without that part, different ones would look the same.
    """
    if isinstance(s.dtype, pd.SparseDtype):
        s = s.sparse.to_dense()
    return _from_complex(s) if s.dtype.kind == "c" else s


def _from_objects(s: pd.Series) -> Optional[pd.Series]:
    kind = pt.infer_dtype(s, skipna=True)
    if kind in _NUMBERS or kind.startswith("mixed") and stored_as_numbers(s.dropna()).all():
        return _as_numbers(s)
    if kind in _DATES:
        return _as_dates(s)
    return _as_texts(s) if kind == "string" else None


def _as_numbers(s: pd.Series) -> Optional[pd.Series]:
    """None when they are too large for any type. Then their last digits would get lost."""
    there = s.notna().to_numpy()
    values = s[there].map(_whole).astype(object)
    whole = pt.infer_dtype(values) == "integer"
    values = pd.to_numeric(values).to_numpy()
    if values.dtype.kind == "c":
        return _from_complex(s)
    if values.dtype.kind not in ("iu" if whole else "iuf"):
        return None
    if there.all():
        return pd.Series(values, index=s.index)
    out = np.full(len(s), np.nan)
    if whole and np.abs(values.astype(float)).max(initial=0) >= EXACT:
        out = pd.array([pd.NA] * len(s), dtype="Int64" if values.dtype.kind == "i" else "UInt64")
    out[there] = values
    return pd.Series(out, index=s.index)


def _from_complex(s: pd.Series) -> pd.Series:
    there = s.notna().to_numpy()
    values = s[there].to_numpy(dtype=complex)
    if not values.imag.any():  # they are plain numbers
        out = np.full(len(s), np.nan)
        out[there] = values.real
    else:
        out = np.full(len(s), None, dtype=object)
        out[there] = [f"{v}" for v in values]
    return pd.Series(out, index=s.index)


def _whole(v: Any) -> Any:
    """Many databases keep whole numbers as decimals: Decimal('2.00') becomes 2."""
    return int(v) if isinstance(v, Decimal) and v.is_finite() and v == int(v) else v


def _as_dates(s: pd.Series) -> Optional[pd.Series]:
    """None when one of them would get lost, such as the year 9999 that stands for a gap."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # about several time zones, which are left as they are
        try:
            when = pd.to_datetime(s, errors="coerce")
        except (TypeError, ValueError):
            return None
    kept = when.dtype.kind == "M" and when.notna().sum() == s.notna().sum()
    return when if kept else None


def _as_texts(s: pd.Series) -> Optional[pd.Series]:
    """None when no text has half a character, which hardly any function of pandas can take."""
    there = s.notna().to_numpy()
    values = s.to_numpy(dtype=object)[there]
    if all(map(str.isascii, values)):
        return None
    whole = [mended(v) for v in values]
    if all(a == b for a, b in zip(whole, values)):
        return None
    out = np.full(len(s), None, dtype=object)
    out[there] = whole
    return pd.Series(out, index=s.index, dtype=object)


# ---- two columns ----


def yes_as_one(s: pd.Series, other: pd.Series) -> Optional[pd.Series]:
    """The column with 1 for True and 0 for False, when the other one has numbers. Otherwise None.
    Nothing gets lost by it, so it is all that may happen to a label or a prediction."""
    if not is_number(other) or not other.notna().any() or not is_yes_or_no(s):
        return None
    return pd.Series(s.astype("boolean").to_numpy(dtype=float, na_value=np.nan), index=s.index)


def alike(s: pd.Series, other: pd.Series) -> Optional[pd.Series]:
    """The column stored like the one that it is compared with, or None when it is already.

    True becomes 1 when the other one has numbers. A number is no more exact than the other ones,
    because in 32 bits 0.1 is not quite 0.1.
    """
    if not is_number(other) or not other.notna().any():
        return None
    if is_yes_or_no(s):
        return yes_as_one(s, other)
    if is_number(s) and _size(s) > _size(other):
        with np.errstate(over="ignore"):
            v = s.to_numpy(dtype=float, na_value=np.nan).astype(f"f{_size(other)}")
        return pd.Series(v, index=s.index)
    return None


def like_known(s: pd.Series, known: pd.Series, most: int = 1000) -> Optional[pd.Series]:
    """The column with the numbers of another one wherever it has nearly the same, or None when
    that changes nothing. As a category, 0.1 + 0.2 would be a new one next to 0.3.

    Only for a look at distributions and categories. Whatever scores, names or removes rows needs
    the numbers as they are. Nearly the same is what ``rounding`` allows, and never more than a
    small part of what the known numbers differ by among themselves.

    most: with more different numbers, a column is no list of categories
    """
    if float_type(s) is None or float_type(known) is None or known.head(2 * most).nunique() > most:
        return None
    ours, theirs = s.to_numpy(dtype=float, na_value=np.nan), np.unique(finite(known))
    if not 0 < len(theirs) <= most:
        return None
    place = np.searchsorted(theirs, ours)
    below, above = theirs[np.maximum(place - 1, 0)], theirs[np.minimum(place, len(theirs) - 1)]
    near = np.where(np.abs(ours - below) < np.abs(ours - above), below, above)
    room = np.minimum(rounding(near, float_type(s)), 1e-3 * np.diff(theirs).min(initial=np.inf))
    odd = (ours != near) & (np.abs(ours - near) <= room)
    return pd.Series(np.where(odd, near, ours), index=s.index) if odd.any() else None


def _size(s: pd.Series) -> int:
    """How many bytes each number has to be exact. Whole numbers count as exact."""
    stored = float_type(s)
    return 8 if stored is None else stored.itemsize
