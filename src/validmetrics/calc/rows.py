"""Which rows are equal, and how many of them would be by chance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api import types as pt

from .values import categories


def row_keys(df: pd.DataFrame) -> pd.Series:
    """One hash per row, the same for int, float and category versions of a column."""
    plain = {}
    for i, c in enumerate(df.columns):
        s = df[c]
        if pt.is_numeric_dtype(s) and not pt.is_bool_dtype(s):
            values = pd.to_numeric(s).to_numpy(dtype=float, na_value=np.nan)
            plain[i] = pd.Series(values, index=s.index)
        else:
            plain[i] = categories(s, missing="\0")
    return pd.util.hash_pandas_object(pd.DataFrame(plain, index=df.index), index=False)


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
