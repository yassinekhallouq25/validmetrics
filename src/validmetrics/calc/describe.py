"""A column in numbers: its gaps, its distinct values, and how its numbers spread."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api import types as pt

from .values import finite, near_one, tally


def statistics(s: pd.Series, quantiles=()) -> dict:
    """Its numbers by name. Columns of anything else have no average and the like."""
    counts = tally(s)
    total, different = int(counts.sum()), int((counts > 0).sum())
    out = {
        "missing": float(s.isna().mean()),
        "unique": different,
        "unique_share": different / total if total else None,
        "top_share": float(counts.iloc[0] / total) if total else None,
    }
    if not pt.is_numeric_dtype(s) or pt.is_bool_dtype(s):
        return out
    v = finite(s)
    if len(v):
        (near,), power = near_one(v)
        spread = near.std(ddof=1) if v.min() < v.max() else 0.0  # no 1e-17 by rounding
        out.update(
            mean=float(np.ldexp(near.mean(), power)),
            std=float(np.ldexp(spread, power)),
            min=float(v.min()),
            max=float(v.max()),
            sum=float(v.sum()),
            median=float(np.median(v)),
        )
        out.update(zip(quantile_names(quantiles), map(float, np.quantile(v, quantiles))))
    return out


def quantile_names(quantiles) -> list:
    """0.05 is q05 and 0.999 is q99_9; a dot would clash with 'metric.column'. When two of them
    would have the same name, all have more digits."""
    names = [_quantile_name(q, 6) for q in quantiles]
    if len({*names}) < len({*quantiles}):
        names = [_quantile_name(q, 15) for q in quantiles]
    if len({*names}) < len({*quantiles}):
        raise ValueError(f"quantiles has two that are too close to tell apart: {list(quantiles)}")
    return names


def _quantile_name(q: float, digits: int) -> str:
    p = round(q * 100, digits)
    return f"q{int(p):02d}" if p == int(p) else f"q{p:.{digits}g}".replace(".", "_")
