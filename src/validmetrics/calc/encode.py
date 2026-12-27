"""Columns of any kind as one table of numbers, for the small models that some checks train."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .kinds import NUM
from .values import categories, numbers

LARGEST = 1e37  # scikit-learn calculates trees in 32 bits, which end soon after


def for_trees(s: pd.Series) -> np.ndarray:
    """The numbers of a column, where a placeholder such as 1.8e308 is only a very large one."""
    return np.clip(numbers(s), -LARGEST, LARGEST)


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
            v = for_trees(df[c])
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
