"""The range of values to expect in a column, so that only absurd ones lie outside."""

from __future__ import annotations

import numpy as np


def plausible_range(v: np.ndarray, rows: int) -> tuple:
    """The lowest and highest value to expect among ``rows`` more like those in ``v``.

    Only absurd values lie outside: an age of 999, or a price that is a thousand times too high.
    """
    return -_plausible_end(-v, rows), _plausible_end(v, rows)


def _plausible_end(v: np.ndarray, rows: int) -> float:
    """The 50 highest values (or 5% of a small column) tell how fast it thins out, and a power law
    goes on from there. Hardly any real column has a longer tail than that. A few absurd values in
    ``v`` itself don't stretch the range."""
    if len(v) < 30:
        return np.inf
    mid = np.median(v)
    away = np.sort(v[v > mid] - mid)[::-1]
    spare = max(3, len(v) // 200)  # so many could be absurd
    k = min(max(10, len(v) // 20), 50, len(away) - spare - 1)
    if k < 10:
        return np.inf
    logs = np.log(away[: spare + k + 1])
    total = np.concatenate([[0], np.cumsum(logs)])
    skip = np.arange(spare + 1)  # judged by the k values that follow after leaving out so many
    start = logs[skip + k]
    slope = (total[skip + k] - total[skip]) / k - start
    slope = np.maximum(0.2, slope * (1 + 1 / np.sqrt(k)))  # on the safe side
    limit = start + slope * np.log(rows * k / (0.01 * len(v)))
    apart = np.flatnonzero(logs[:spare] > limit[1:])
    return float(mid + np.exp(limit[apart[-1] + 1 if len(apart) else 0]))
