"""How many rows come from each day, week or month."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ...display import blocks as B

# (what one point stands for, how pandas calls it, how to write it)
_STEPS = (
    ("hour", "h", "%Y-%m-%d %H:%M"),
    ("day", "D", "%Y-%m-%d"),
    ("week", "W", "%Y-%m-%d"),
    ("month", "M", "%Y-%m"),
    ("quarter", "Q", "%Y-%m"),
    ("year", "Y", "%Y"),
)
_MOST = 70  # points in the chart


def timeline(sides: dict) -> Optional[dict]:
    """A line with the number of rows over time, for each side. None when all are from one moment.

    A few dates far away from all others, such as 1970-01-01, are left out, because the rest would
    be a single point beside them.

    sides: {"current": dates}, and "reference" when there is one
    """
    here = {side: _plain(when) for side, when in sides.items()}
    here = {side: when[_near(when)] for side, when in here.items() if len(when)}
    if not here:
        return None
    first, last = min(w.min() for w in here.values()), max(w.max() for w in here.values())
    fits = ((word, form, _periods(first, last, step)) for word, step, form in _STEPS)
    word, form, every = next((one for one in fits if one[2] is not None), ("", "", ()))
    if len(every) < 3:
        return None
    series = []
    for side, when in here.items():
        place = every.get_indexer(pd.PeriodIndex(when, freq=every.freq))
        rows = np.bincount(place, minlength=len(every))
        inside = range(place.min(), place.max() + 1)
        series.append({"role": side, "points": [[i, int(rows[i])] for i in inside]})
    labels = [p.start_time.strftime(form) for p in every]
    return B.line(f"Rows in each {word}", series, y_fmt="int", x_labels=labels)


def _plain(when: pd.Series) -> pd.Series:
    when = when.dropna()
    return when if when.dt.tz is None else when.dt.tz_localize(None)


def _near(when: pd.Series) -> pd.Series:
    """True for all but a few dates that lie far away from the rest."""
    if len(when) < 100:
        return pd.Series(True, when.index)
    low, high = when.quantile(0.02), when.quantile(0.98)
    room = max(high - low, pd.Timedelta(days=1))
    return (when >= low - room) & (when <= high + room)


def _periods(first, last, step: str) -> Optional[pd.PeriodIndex]:
    """All steps from the first date to the last, when there are not too many."""
    size = {"h": 1 / 24, "D": 1, "W": 7, "M": 28, "Q": 90, "Y": 365}[step]
    if (last - first) / pd.Timedelta(days=1) / size > _MOST + 2:
        return None
    freq = step
    if step == "h" and not _knows("h"):
        freq = "H"
    if step == "Y" and not _knows("Y"):
        freq = "A"
    every = pd.period_range(pd.Period(first, freq), pd.Period(last, freq), freq=freq)
    return every if len(every) <= _MOST else None


def _knows(freq: str) -> bool:
    """Older versions of pandas have other names for some of them."""
    try:
        pd.Period("2024-01-01", freq)
    except ValueError:
        return False
    return True
