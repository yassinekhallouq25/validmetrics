"""Which rows are equal, and how many of them would be by chance."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .dates import seconds, timestamps
from .kinds import DATE, NUM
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
    """For each row of ``now``, the position of a row in ``before`` that is nearly the same, or -1.

    No number is off by more than a thousandth of its spread, and no date by more than a second.
    Everything else is equal.
    """
    near, many = [], 0
    for c in now:
        both = pd.concat([before[c], now[c]], ignore_index=True)
        if kinds[c] == DATE:
            when = pd.concat([timestamps(d[c]).dt.tz_convert("UTC") for d in (before, now)])
            v = (when - when.min()).dt.total_seconds().to_numpy(dtype=float)
            spread = 1000.0  # seconds, so that a thousandth is one
        elif kinds[c] == NUM and (v := _from_the_middle(both)) is not None:
            known = v[np.isfinite(v)]
            spread = np.subtract(*np.quantile(known, [0.84, 0.16])) / 2 or known.std() or 1.0
            many += len(np.unique(known[:2000])) > 50
        else:
            whole = pd.concat([categories(before[c]), categories(now[c])])
            near.append(pd.factorize(whole)[0] * 10.0)
            continue
        there = np.isfinite(v)
        near += [np.where(there, v, 0) / spread, np.where(there, 0.0, 10.0)]
    if many < 2:
        return np.full(len(now), -1)  # too few different rows to call any of them a copy
    table = np.column_stack(near)
    tree = cKDTree(table[: len(before)])
    far, at = tree.query(table[len(before) :], distance_upper_bound=1e-3, p=np.inf)
    return np.where(np.isfinite(far), at, -1)


def _from_the_middle(s: pd.Series) -> Optional[np.ndarray]:
    """How far each number is from the middle one, so that large ones keep their differences. None
    when a float can't hold them, or when there is no number."""
    v = numbers(s)
    known = v[np.isfinite(v)]
    if not len(known) or np.abs(known).max() >= 2.0**53 and s.dtype.kind != "f":
        return None
    out = v - np.median(known)
    return out if np.isfinite(out[np.isfinite(v)]).all() else None


def _lost_by_float(s: pd.Series, rounded: np.ndarray) -> np.ndarray:
    """What is missing in each whole number after it became a float, such as a long ID."""
    v, half = s.to_numpy(dtype="uint64" if s.dtype.kind == "u" else "int64"), 2.0**32
    high, low = (v >> 32).astype(float), (v & 0xFFFFFFFF).astype(float)
    known = np.floor(rounded / half)
    return (high - known) * half + (low - (rounded - known * half))


def mixed_up(df: pd.DataFrame, seed: int, groups: Optional[list] = None) -> pd.DataFrame:
    """The same values, with every column in an order of its own. Rows that are still equal are so
    by chance.

    groups: names of columns that stay together, see ``go_together``
    """
    rng = np.random.default_rng(seed)
    parts = [
        df[group].iloc[rng.permutation(len(df))].reset_index(drop=True)
        for group in (groups or [[c] for c in df])
    ]
    return pd.concat(parts, axis=1)[list(df.columns)]


def go_together(df: pd.DataFrame, limit: float = 0.9) -> list:
    """The names of the columns in groups. In a group, each column of numbers says nearly the same
    as another one, such as a height in centimetres and in inches. What is close in one of them is
    close in all, so together they count as one."""
    some = df.sample(min(len(df), 2000), random_state=0)
    known = {c: pd.Series(numbers(some[c])) for c in df if is_number(df[c])}
    ranks = {c: v.rank() for c, v in known.items() if v.nunique() > 1}
    others = [[c] for c in df if c not in ranks]
    if not ranks:
        return others
    table = np.column_stack([(v - v.mean()).fillna(0) for v in ranks.values()])
    table /= np.sqrt((table**2).sum(axis=0))
    _, group = connected_components(np.abs(table.T @ table) >= limit)
    names = np.array([*ranks, None], dtype=object)[:-1]
    return [*([*names[group == g]] for g in range(group.max() + 1)), *others]


def most_by_chance(found: np.ndarray, rows: int, times: float = 2) -> float:
    """The largest share to expect among so many rows, in a table with few different values.

    ``found`` tells for each row of a mixed-up table (see ``mixed_up``) whether it is a
    finding there. In a real table columns depend on each other, which can make twice as many
    rows equal.
    """
    share = float(found.mean())
    error = float(np.sqrt(share * (1 - share) * (1 / len(found) + 1 / rows)))
    return min(1.0, times * share + 3 * error)
