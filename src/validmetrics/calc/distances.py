"""How far apart are two samples, as one number? Large samples and small ones give the same."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy import stats as sps

# ---- between two rows of counts ----


def _shares(a, b, least: float = 0.0):
    """Counts as shares. ``least`` keeps empty bins above zero, where logarithms need it."""
    return np.clip(a / a.sum(), least, None), np.clip(b / b.sum(), least, None)


def _divergence(p, q, log=np.log) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nansum(np.where(p > 0, p * log(p / q), 0)))


def psi(a, b) -> float:
    p, q = _shares(a, b, least=1e-4)
    return float(np.sum((q - p) * np.log(q / p)))


def kl(a, b) -> float:
    p, q = _shares(a, b, least=1e-4)
    return _divergence(q, p)


def js(a, b) -> float:
    p, q = _shares(a, b)
    middle = (p + q) / 2
    both = _divergence(p, middle, np.log2) + _divergence(q, middle, np.log2)
    return math.sqrt(max(0.0, both / 2))


def hellinger(a, b) -> float:
    p, q = _shares(a, b)
    return float(np.sqrt(((np.sqrt(p) - np.sqrt(q)) ** 2).sum() / 2))


def total_variation(a, b) -> float:
    p, q = _shares(a, b)
    return float(np.abs(p - q).sum() / 2)


def cramers_v(table: np.ndarray) -> float:
    """Association between two categorical variables, corrected for sample size (Bergsma 2013)."""
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    r, k = table.shape
    n = table.sum()
    if min(r, k) < 2 or n < 2:
        return 0.0
    phi2 = sps.chi2_contingency(table, correction=False)[0] / n
    phi2 = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    room = min(r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)) - 1
    return float(min(1.0, math.sqrt(phi2 / room))) if room > 0 else 0.0


def link_with_side(a, b) -> float:
    """Cramér's V between the category and the side a row comes from."""
    return cramers_v(np.vstack([a, b]))


# ---- between values ----


def _usual_range(a: np.ndarray, b: np.ndarray) -> tuple:
    """Where all but a few absurd values lie. What a twentieth of one side has is not absurd,
    however few rows that side has next to the other."""
    lo, hi = np.quantile(np.concatenate([a, b]), [0.001, 0.999])
    for side in (a, b):
        few = (len(side) - 1) // 20
        ends = np.partition(side, [few, len(side) - 1 - few])
        lo, hi = min(lo, ends[few]), max(hi, ends[len(side) - 1 - few])
    return lo, hi


def in_spreads(distance: Callable) -> Callable:
    """Measure a distance in spreads of the reference, so that units don't matter. The largest
    numbers have to be near one (see ``near_one``), and counted from their middle when they are far
    from zero (see ``from_the_smallest``)."""

    def measure(a, b):
        # A single absurd value would otherwise decide the result. The Outliers check reports those.
        lo, hi = _usual_range(a, b)
        a, b = np.clip(a, lo, hi), np.clip(b, lo, hi)
        if lo == hi:
            return 0.0
        noise = 1e-12 * (hi - lo)  # a smaller spread is only rounding
        spread = next((s for s in map(np.std, (a, b)) if s > noise), 0.0)
        if spread:
            return float(distance(a / spread, b / spread))
        return float(abs(a.mean() - b.mean()) > noise)

    return measure
