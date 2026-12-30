"""Which rows are equal, and how many of them would be by chance."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .dates import seconds, timestamps
from .kinds import NUM
from .values import EXACT, categories, is_number, names_of_numbers, numbers


def row_keys(df: pd.DataFrame, dates: Sequence = (), numbers: Sequence = ()) -> pd.Series:
    """One hash per row, the same for int and float versions of a column.

    dates, numbers: the columns to read as such, also where they are texts or categories. A table
    to compare with needs the same ones. Dates go by the microsecond, because many files keep no
    more than that
    """
    plain, rest = {}, {}
    for i, c in enumerate(df.columns):
        s = df[c]
        if c in dates:
            when = seconds(timestamps(s).dt.tz_convert("UTC").dt.floor("us"))
            plain[i], plain[f"{i} unread"] = (
                when,
                categories(s).where(when.isna(), ""),
            )
        elif c in numbers:
            plain[i] = names_of_numbers(s)
        elif is_number(s):
            v = s.to_numpy(dtype=float, na_value=np.nan) + 0.0  # which makes 0.0 of -0.0
            plain[i] = pd.Series(v, index=s.index)
            if s.dtype.kind in "iu" and np.abs(plain[i]).max() >= EXACT:
                rest[i] = _lost_by_float(s.fillna(0), plain[i].fillna(0).to_numpy())
        else:
            plain[i] = categories(s)
    keys = pd.util.hash_pandas_object(pd.DataFrame(plain, index=df.index), index=False)
    for i, lost in rest.items():  # nothing changes for a number that a float holds exactly
        more = pd.util.hash_pandas_object(pd.DataFrame({0: lost, 1: i}), index=False).to_numpy()
        keys = keys.where(lost == 0, keys ^ more)
    return keys


def near_copies(now: pd.DataFrame, before: pd.DataFrame, kinds: dict) -> np.ndarray:
    """For each row of ``now``, the position of a row in ``before`` that is nearly the same, or -1:
    all categories are equal, and no number is off by more than a thousandth of its spread."""
    none, near = np.full(len(now), -1), []
    many = 0
    for c in now:
        if kinds[c] != NUM:
            code = pd.factorize(pd.concat([categories(before[c]), categories(now[c])]))[0]
            near.append(code * 10.0)
            continue
        v = np.concatenate([numbers(before[c]), numbers(now[c])])
        there = np.isfinite(v)
        spread = np.subtract(*np.quantile(v[there], [0.84, 0.16])) / 2 if there.any() else 0
        spread = spread or (v[there].std() if there.any() else 0) or 1.0
        many += len(np.unique(v[there][:2000])) > 50
        v = np.clip(np.where(there, v, 0) / spread, -1e9, 1e9)
        near += [v, np.where(there, 0.0, 10.0)] if not there.all() else [v]
    if many < 2:
        return none  # too few different rows to call any of them a copy
    table = np.column_stack(near)
    tree = cKDTree(table[: len(before)])
    far, at = tree.query(table[len(before) :], distance_upper_bound=1e-3, p=np.inf)
    return np.where(np.isfinite(far), at, -1)


def _lost_by_float(s: pd.Series, rounded: np.ndarray) -> np.ndarray:
    """What is missing in each whole number after it became a float, such as a long ID."""
    v, half = s.to_numpy(dtype="uint64" if s.dtype.kind == "u" else "int64"), 2.0**32
    high, low = (v >> 32).astype(float), (v & 0xFFFFFFFF).astype(float)
    known = np.floor(rounded / half)
    return (high - known) * half + (low - (rounded - known * half))


def mixed_up(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The same values, with every column in an order of its own. Rows that are still equal are so
    by chance."""
    rng = np.random.default_rng(seed)
    parts = [df[c].iloc[rng.permutation(len(df))].reset_index(drop=True) for c in df]
    return pd.concat(parts, axis=1)


def most_by_chance(found: np.ndarray, rows: int, times: float = 2) -> float:
    """The largest share to expect among so many rows, in a table with few different values.

    ``found`` tells for each row of a mixed-up table (see ``mixed_up``) whether it is a
    finding there. In a real table columns depend on each other, which can make twice as many
    rows equal.
    """
    share = float(found.mean())
    error = float(np.sqrt(share * (1 - share) * (1 / len(found) + 1 / rows)))
    return min(1.0, times * share + 3 * error)
