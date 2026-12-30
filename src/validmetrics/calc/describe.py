"""A column in numbers: its gaps, its distinct values, and how its numbers spread."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pandas.api import types as pt

from .values import counted_from, from_the_smallest, long_start, near_one, tally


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
    start = long_start(s)
    v = counted_from(s, start)
    v = v[np.isfinite(v)]
    if len(v):
        (near,), power = near_one(v)
        spread = near.std(ddof=1) if v.min() < v.max() else 0.0  # no 1e-17 by rounding
        out.update(
            mean=float(_plus(start, np.ldexp(near.mean(), power))),
            std=float(np.ldexp(spread, power)),
            min=_plus(start, v.min()),
            max=_plus(start, v.max()),
            sum=float(_plus(start * len(v), v.sum())),
            median=_plus(start, np.median(v)),
        )
        ends = (_plus(start, q) for q in np.quantile(v, quantiles))
        out.update(zip(quantile_names(quantiles), ends))
    return out


def _plus(start: int, v: float):
    """A number that was counted from ``start``. A long whole one keeps all of its digits."""
    v = float(v)
    if not start:
        return v
    return start + int(v) if v.is_integer() else start + v


def move_of_average(before: pd.Series, now: pd.Series) -> float:
    """How far the average of a column of numbers moved, and 0 when that is only rounding."""
    (a, b), power = near_one(*from_the_smallest(before, now))
    span = np.ptp(np.concatenate([a, b]))
    old, new = float(a.mean()), float(b.mean())
    if math.isclose(old, new, rel_tol=1e-12, abs_tol=1e-12 * span):
        return 0.0
    return float(np.ldexp(new - old, power))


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
