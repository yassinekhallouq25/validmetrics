"""Columns of any kind as one table of numbers, for the small models that some checks train."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from .kinds import NUM
from .values import categories, counted_from, long_start

LARGEST = 1e37  # scikit-learn calculates trees in 32 bits, which end soon after


class Unit(NamedTuple):
    """How a tree gets the numbers of a column or a label: less ``start``, times 2**``power``.

    It takes numbers that are closer than 1e-7 for the same one, and in 32 bits also two IDs of 11
    digits. So it would find nothing in lengths of a few micrometres that are given in metres.
    """

    start: float = 0.0
    power: int = 0

    @classmethod
    def of(cls, v: np.ndarray) -> Unit:
        """Nearly every column stays as it is. No absurd value decides about the others."""
        there = v[np.isfinite(v)]
        middle = np.median(there) if len(there) else 0.0
        away = np.abs(there - middle)
        if not away.any():
            return cls()
        usual = np.median(away[away > 0])
        if 1e-3 <= usual <= 1e30 and abs(middle) <= 1e4 * usual:
            return cls()
        return cls(float(middle), 10 - int(np.frexp(usual)[1]))

    def put(self, v: np.ndarray) -> np.ndarray:
        return v if self == Unit() else np.ldexp(v - self.start, self.power)

    def back(self, v):
        return v if self == Unit() else np.ldexp(v, -self.power) + self.start


def for_trees(s: pd.Series) -> tuple:
    """(the numbers of a column as a tree gets them, their unit). A placeholder such as 1.8e308 is
    only a very large one."""
    start = long_start(s)
    v = counted_from(s, start)
    unit = Unit.of(v)
    coded = np.clip(unit.put(v), -LARGEST, LARGEST)
    return coded, unit._replace(start=unit.start + start)


def encode(df: pd.DataFrame, kinds: dict, gaps_apart: bool = False) -> pd.DataFrame:
    """Numeric matrix for the small helper models. Categories become codes by frequency.

    Equally common ones go by their names: in the order of the rows, a column of unique names would
    tell a model where each row stands. Columns are numbered, because scikit-learn rejects a mix of
    string and other names.

    gaps_apart: missing numbers get a value below all others, so that a model can tell them apart.
        Otherwise they get the median
    """
    out = {}
    for i, c in enumerate(df.columns):
        if kinds[c] == NUM:
            v, _ = for_trees(df[c])
            there = v[np.isfinite(v)]
            instead = 0.0
            if len(there):
                instead = there.min() - np.ptp(there) - 1 if gaps_apart else np.median(there)
            out[i] = np.where(np.isnan(v), instead, v)
        else:
            t = categories(df[c])
            code = t.value_counts().sort_index().rank(method="first")
            out[i] = t.map(code).to_numpy(dtype=float)
    return pd.DataFrame(out, index=df.index)
