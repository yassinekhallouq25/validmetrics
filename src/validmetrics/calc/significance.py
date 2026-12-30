"""Could the difference between two samples be chance? Each test returns (statistic, p-value)."""

from __future__ import annotations

import math
import warnings
from typing import Callable, Iterator, Optional

import numpy as np
from scipy import stats as sps

from ..errors import Unavailable


def least_p(rows: int, others: int) -> float:
    """The p-value of two samples that don't overlap at all, the clearest difference there is.

    With a few rows that is not small, because such a split comes about by chance. Then no test can
    tell whether something changed.
    """
    ways = math.lgamma(rows + others + 1) - math.lgamma(rows + 1) - math.lgamma(others + 1)
    return min(1.0, 2 * math.exp(-ways))


# ---- for whatever two samples can be compared by ----


def dealt_again(rows: int, others: int, seed: int, groups=None, rounds: int = 20) -> Iterator:
    """Ways to deal the rows of two samples out: as they are, and then again and again at random.
    Each is True for the rows of the first sample. What differs in a random one is chance.

    groups: one name for each row of both. Each sample then keeps as many rows of each group
    """
    first, rng = np.arange(rows + others) < rows, np.random.default_rng(seed)
    yield first
    codes = np.zeros(len(first), dtype=int)
    if groups is not None:
        codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)[1].ravel()
    same = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    for _ in range(rounds):
        mixed = first.copy()
        for places in same:
            mixed[places] = rng.permutation(first[places])
        yield mixed


def beyond_chance(differ: Callable, size: int, deals: Iterator, comparisons: int) -> np.ndarray:
    """True for each of several differences between two samples that chance does not explain. It has
    to be larger than in every random deal, and farther from their average than one in twenty times
    for all ``comparisons`` together.

    This also holds where no formula does, such as for a class with a handful of rows.

    differ: works out some of the differences, as a function of a deal and of their positions
    size:   how many differences there are
    """
    left, by_chance = np.arange(size), np.empty((0, size))
    found = np.nan_to_num(differ(next(deals), left))
    for deal in deals:
        if not len(left):
            break
        again = np.nan_to_num(differ(deal, left))
        smaller = np.abs(again) < np.abs(found[left])
        left, by_chance = left[smaller], np.vstack([by_chance, again])[:, smaller]
    if not len(left):
        return np.zeros(size, dtype=bool)
    rounds = len(by_chance)
    away = np.abs(found[left] - by_chance.mean(axis=0)) / math.sqrt(1 + 1 / rounds)
    errors = sps.t.isf(0.025 / comparisons, rounds - 1) * by_chance.std(axis=0, ddof=1)
    return np.isin(np.arange(size), left[away > errors])


# ---- for counts ----


def largest_by_chance(distance: Callable, a, b, rare: float = 0.01, rounds: int = 200) -> float:
    """The largest distance to expect between two rows of counts when nothing changed. Chance gets
    beyond it about as often as ``rare`` says.

    The rows of both are drawn again and again from what the two have in common.
    """
    rng, n, m = np.random.default_rng(0), int(np.sum(a)), int(np.sum(b))
    share = (np.asarray(a) + np.asarray(b)) / (n + m)
    draws = zip(rng.multinomial(n, share, rounds), rng.multinomial(m, share, rounds))
    found = np.array([distance(p, q) for p, q in draws])
    # So few rounds hold no value that is rare enough, so go on from their spread.
    return float(found.mean() + sps.norm.isf(rare) * found.std())


def on_counts(test: Callable, pairs_only: str = "") -> Callable:
    """Give a test the table of counts. ``pairs_only`` names a test that takes two categories."""

    def measure(a, b, comparisons):
        table = np.vstack([a, b])
        table = table[:, table.sum(axis=0) > 0]
        size = table.shape[1]
        if size < 2:
            return 0.0, 1.0
        if pairs_only and size != 2:
            raise ValueError(
                f"{pairs_only} compares two categories, and this column has {size}. "
                "Use chi2 or g_test"
            )
        return test(table)

    return measure


def chi2(table):
    return _contingency(table, "pearson")


def g_test(table):
    return _contingency(table, "log-likelihood")


FEW = 5  # with fewer expected rows in a category, the usual p-value of these two is wrong


def _contingency(table, statistic: str) -> tuple:
    found, p, _, expected = sps.chi2_contingency(table, correction=False, lambda_=statistic)
    if expected.min() < FEW:
        p = _with_few_rows(table)
    return float(math.sqrt(max(0.0, found) / table.sum())), float(p)


def _with_few_rows(table: np.ndarray) -> float:
    """The p-value when many categories have few rows, such as cities in a small batch.

    It is that of chi-squared, from its exact mean and variance among all tables with the same
    totals (Haldane 1940, Dawson 1954).
    """
    n = table.sum()
    if n < 4:
        raise Unavailable("too few rows to tell")

    def parts(totals):
        k = len(totals)
        return (k - 1) * (n - k) / (n - 1), (n * (1 / totals).sum() - k * k) / (n - 2)

    (v, w), (other_v, other_w) = (parts(table.sum(axis=axis)) for axis in (0, 1))
    mean = n / (n - 1) * (table.shape[0] - 1) * (table.shape[1] - 1)
    spread = 2 * n / (n - 3) * (v - w) * (other_v - other_w) + n * n / (n - 1) * w * other_w
    if spread <= 1e-9 * mean:  # every table looks the same
        raise Unavailable("every value is a different one")
    found = sps.chi2_contingency(table, correction=False)[0]
    return float(sps.gamma.sf(found, mean * mean / spread, scale=spread / mean))


def fisher(table):
    statistic, p = sps.fisher_exact(table.astype(int))
    return float(statistic), float(p)


# ---- for values ----


def _unless_constant(test: Callable) -> Callable:
    """Two constant samples are equal, or they don't overlap. Most tests can't handle them."""

    def measure(a, b, comparisons):
        if np.ptp(a) == 0 and np.ptp(b) == 0:
            return (0.0, 1.0) if a[0] == b[0] else (1.0, least_p(len(a), len(b)))
        return test(a, b, comparisons)

    return measure


def _need_rows(least: int, a, b):
    """For a test that can't do with a single row, because it has no spread."""
    if min(len(a), len(b)) < least:
        raise Unavailable("too few rows to tell")


def from_scipy(
    test: Callable, first: Optional[Callable] = None, least: int = 1, **options
) -> Callable:
    """first: what to do with both samples before the test gets them
    least: how many rows it needs on each side
    """

    @_unless_constant
    def measure(a, b, comparisons):
        _need_rows(least, a, b)
        with warnings.catch_warnings():
            # scipy says so when it can't work out the exact p-value. It then takes one that is
            # close enough, and nobody who reads a report has anything to do about it.
            warnings.simplefilter("ignore", RuntimeWarning)
            res = test(*(first(a, b) if first else (a, b)), **options)
        return float(res.statistic), float(res.pvalue)

    return measure


def without_ties(a: np.ndarray, b: np.ndarray) -> tuple:
    """Each value as its place from low to high, with equal ones in a random order.

    The tests on such places expect that no value is there twice. With zeros or whole numbers, and
    more rows on one side, scipy's Cramér-von Mises test would always find a difference.
    """
    both = np.concatenate([a, b])
    order = np.lexsort([np.random.default_rng(0).random(len(both)), both])
    places = np.empty(len(both))
    places[order] = np.arange(len(both))
    return places[: len(a)], places[len(a) :]


@_unless_constant
def anderson(a, b, comparisons):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sps.anderson_ksamp([*without_ties(a, b)])
        p = res.pvalue if hasattr(res, "pvalue") else res[2]  # scipy before 1.10
    return float(res.statistic), _beyond_the_table(float(res.statistic), float(p))


def _beyond_the_table(statistic: float, p: float) -> float:
    """scipy looks p-values up in a table that ends at 0.001, too early for many comparisons.

    The statistic behaves like a weighted sum of squared normals, with the weights 1/2, 1/6, 1/12
    and so on. Far out, only the first weight counts. The others add a factor of sqrt(3).
    """
    if p > 0.0011:
        return p
    spread = math.sqrt(2 * (math.pi**2 / 3 - 3))  # scipy has standardised it
    return min(p, math.sqrt(3) * math.erfc(math.sqrt(1 + spread * statistic)))


@_unless_constant
def mmd_test(a, b, comparisons):
    _need_rows(2, a, b)
    # Enough rounds for the p-value to be able to fall below the corrected limit.
    return mmd(a, b, rounds=max(200, 40 * comparisons))


def mmd(x: np.ndarray, y: np.ndarray, seed: int = 0, sample: int = 500, rounds: int = 200):
    """Maximum mean discrepancy between two sets of vectors, with a permutation p-value.

    Stops before all rounds are over when it is clear that chance explains the gap.
    """
    rng = np.random.default_rng(seed)
    x, y = (v if v.ndim == 2 else v[:, None] for v in (x, y))
    x, y = (v[rng.choice(len(v), sample, replace=False)] if len(v) > sample else v for v in (x, y))
    z, n, m = np.vstack([x, y]).astype(float), len(x), len(y)
    sq = (z**2).sum(axis=1)
    d = np.maximum(sq[:, None] + sq[None] - 2 * z @ z.T, 0)
    scale = np.median(d[d > 0]) if (d > 0).any() else 1.0
    k = np.exp(-d / scale)
    np.fill_diagonal(k, 0)
    total = k.sum(axis=1)[:, None]

    def gaps(left):
        """One for each column of ``left``, which is 1 for the rows of the first sample."""
        near = k @ left
        within, across = (left * near).sum(axis=0), (left * (total - near)).sum(axis=0)
        others = ((1 - left) * (total - near)).sum(axis=0)
        return within / (n * (n - 1)) + others / (m * (m - 1)) - 2 * across / (n * m)

    first = (np.arange(n + m) < n).astype(float)[:, None]
    seen, hits, done = gaps(first)[0], 0, 0
    while done < rounds and hits < 20:
        size = min(200, rounds - done)
        mixed = rng.permuted(np.repeat(first, size, axis=1), axis=0)
        hits, done = hits + int((gaps(mixed) >= seen).sum()), done + size
    return float(seen), (hits + 1) / (done + 1)  # the +1 keeps the p-value above zero
