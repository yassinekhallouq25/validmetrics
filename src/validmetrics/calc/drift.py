"""Has a column drifted? The methods that answer it, and how they decide."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Real
from typing import Callable, NamedTuple, Optional, Union

import pandas as pd
from scipy import stats as sps

from ..errors import Unavailable
from . import distances as D
from . import significance as S
from .counts import binned, counts_of
from .kinds import CAT, NUM
from .values import categories, finite, from_the_smallest, near_one, number_or_none, shown

# ---- the methods. To add one, write a distance or a test, and give it a line here ----


class Method(NamedTuple):
    """One way to compare two samples of a column.

    ``measure`` gets the reference and the current sample. A distance returns one
    number; a test returns (statistic, p-value) and also gets the number of
    comparisons being made.
    """

    kinds: tuple  # the kinds of column it works for
    threshold: float
    is_test: bool  # decides on a p-value instead of a distance
    title: str
    measure: Callable
    counts: bool = False  # measure() gets rows per bin or category instead of single values


NUMBERS, CATEGORIES, BOTH = (NUM,), (CAT,), (NUM, CAT)

METHODS = {
    # distances: how large is the change?
    "wasserstein": Method(
        NUMBERS, 0.1, False, "Wasserstein distance", D.in_spreads(sps.wasserstein_distance)
    ),
    "energy": Method(NUMBERS, 0.1, False, "Energy distance", D.in_spreads(sps.energy_distance)),
    "psi": Method(BOTH, 0.2, False, "PSI", D.psi, counts=True),
    "js": Method(BOTH, 0.1, False, "Jensen-Shannon distance", D.js, counts=True),
    "kl": Method(BOTH, 0.1, False, "KL divergence", D.kl, counts=True),
    "hellinger": Method(BOTH, 0.1, False, "Hellinger distance", D.hellinger, counts=True),
    "tvd": Method(BOTH, 0.1, False, "Total variation distance", D.total_variation, counts=True),
    "cramers_v": Method(CATEGORIES, 0.1, False, "Cramér's V", D.link_with_side, counts=True),
    # tests: could the change be chance?
    "ks": Method(NUMBERS, 0.05, True, "Kolmogorov-Smirnov", S.from_scipy(sps.ks_2samp)),
    "anderson": Method(NUMBERS, 0.05, True, "Anderson-Darling", S.anderson),
    "cramer_von_mises": Method(
        NUMBERS,
        0.05,
        True,
        "Cramér-von Mises",
        S.from_scipy(sps.cramervonmises_2samp, S.without_ties, least=2),
    ),
    "mann_whitney": Method(NUMBERS, 0.05, True, "Mann-Whitney", S.from_scipy(sps.mannwhitneyu)),
    "t_test": Method(
        NUMBERS, 0.05, True, "Welch's t", S.from_scipy(sps.ttest_ind, least=2, equal_var=False)
    ),
    "mmd": Method(NUMBERS, 0.05, True, "Maximum mean discrepancy", S.mmd_test),
    "chi2": Method(CATEGORIES, 0.05, True, "Chi-squared", S.on_counts(S.chi2), counts=True),
    "g_test": Method(CATEGORIES, 0.05, True, "G", S.on_counts(S.g_test), counts=True),
    "fisher": Method(
        CATEGORIES, 0.05, True, "Fisher's exact", S.on_counts(S.fisher, "fisher"), counts=True
    ),
    # For two categories, the z test on proportions is the same test as chi-squared.
    "z_test": Method(CATEGORIES, 0.05, True, "Z", S.on_counts(S.chi2, "z_test"), counts=True),
}


@dataclass(frozen=True)
class Drift:
    score: float
    drifted: bool
    method: str
    threshold: float
    p_value: Optional[float]
    strength: float  # 1.0 is exactly at the threshold, whatever the method. It counts as drifted

    @property
    def title(self) -> str:
        return METHODS[self.method].title if self.method in METHODS else self.method

    @property
    def is_test(self) -> bool:
        return self.method in METHODS and METHODS[self.method].is_test

    @property
    def within_chance(self) -> bool:
        """Whether the change is large, and still no more than chance explains."""
        too_far = _times(self.score, self.threshold) >= 1
        return too_far and not self.is_test and not self.drifted

    def beyond(self, usual: float) -> Drift:
        """The same measurement, where a strength of up to ``usual`` is normal."""
        if usual <= 1 or self.is_test:
            return self
        strength = self.strength / usual
        limit = self.threshold * usual
        return replace(
            self, strength=strength, threshold=limit, drifted=self.drifted and strength > 1
        )

    @property
    def said(self) -> str:
        """The measurement in words."""
        if self.is_test:
            return f"{self.title} test, p = {self.p_value:.2g}, limit {self.threshold:.2g}"
        size, limit = f"{self.title} {self.score:.3g}", f"{self.threshold:.3g}"
        if self.within_chance:
            return f"{size}, above the limit of {limit} but within what chance explains"
        return f"{size}, limit {limit}"


def measure_drift(
    ref: pd.Series,
    cur: pd.Series,
    kind: str,
    method: Union[str, dict, Callable] = "auto",
    threshold: Optional[float] = None,
    comparisons: int = 1,
) -> Drift:
    """Compare two samples of one column. Raises ``Unavailable`` when they can't tell, such as a
    handful of rows.

    ``auto`` asks two questions and needs a yes to both. Is the change large
    enough to matter (a distance)? Is it larger than chance explains (a test at
    1%, divided by ``comparisons``)? A distance alone raises false alarms on small
    samples, and a test alone flags trivial changes on large ones.

    A test you name decides on its own, at its usual threshold. So does a distance with a threshold
    of yours. At its usual one, a distance also has to be larger than chance explains. A column that
    is exactly at the threshold has drifted, whichever way it is measured.
    """
    if isinstance(method, dict):
        method = method.get(kind, "auto")
    a, b = (finite(s) if kind == NUM else s for s in (ref, cur))
    for side, values in (("the reference", a), ("the current data", b)):
        if not len(values):
            raise Unavailable(f"no values in {side}")
    if callable(method):
        return _by_function(method, a, b, threshold)
    if method == "auto":
        return _by_size_and_evidence(ref, cur, kind, threshold, comparisons)
    if method not in METHODS:
        raise ValueError(
            f"Unknown drift method {method!r}; choose from {sorted(METHODS)} or 'auto'"
        )
    how = METHODS[method]
    if kind not in how.kinds:  # the threshold was meant for the other kind of column
        return _by_size_and_evidence(ref, cur, kind, None, comparisons)
    if kind == NUM:
        a, b = from_the_smallest(ref, cur)  # which is all the same to each of them
    if not how.is_test:
        return _by_distance(how, method, kind, a, b, threshold, comparisons)
    limit = how.threshold if threshold is None else threshold
    limit = _checked_p_value(limit, how.title) / max(1, comparisons)
    if S.least_p(len(a), len(b)) >= limit:
        raise Unavailable("too few rows to tell")
    score, p = how.measure(*_as_wanted(how, kind, a, b), comparisons)
    if math.isnan(p):  # such as from a test that wants the spread of a single row
        raise Unavailable("too few rows to tell")
    strength = math.log(max(p, 1e-300)) / math.log(limit)
    return Drift(score, strength >= 1, method, limit, p, strength)


def _as_wanted(how: Method, kind: str, a, b) -> tuple:
    """Both samples as the method gets them: single values, or rows per bin or category. None of
    them depends on the unit of the values."""
    if kind == NUM:
        (a, b), _ = near_one(a, b)
    if not how.counts:
        return a, b
    if kind == NUM:
        return binned(a, b)
    # A test gets every category. To pick some that differ would make chance look like drift.
    found = counts_of(a, b, None if how.is_test else 20)
    return found.before, found.now


def _checked_p_value(threshold, test: str) -> float:
    if not (isinstance(threshold, Real) and 0 < threshold < 1):
        raise ValueError(
            f"The threshold of the {test} test is a p-value such as 0.05, between 0 and 1. "
            f"{threshold!r} is none"
        )
    return threshold


def _checked_distance(threshold) -> float:
    if not (isinstance(threshold, Real) and 0 <= threshold < math.inf):
        raise ValueError(
            "The threshold is the distance from which a column has drifted, such as 0.1. "
            f"{threshold!r} is none"
        )
    return threshold


def _times(score: float, limit: float) -> float:
    """A distance as a multiple of its limit. When the limit is 0, any distance is far beyond it."""
    if score <= 0:
        return 0.0
    return score / limit if limit else 99.0


def _by_size(score: float, method: str, limit: float) -> Drift:
    strength = _times(score, limit)
    return Drift(score, strength >= 1, method, limit, None, strength)


def _by_distance(how, method: str, kind: str, a, b, threshold, comparisons: int) -> Drift:
    """At its usual threshold, a distance only counts when chance does not explain it: in 150 rows,
    a PSI of 0.2 is nothing unusual. A threshold of yours decides alone."""
    limit = _checked_distance(how.threshold if threshold is None else threshold)
    sides = _as_wanted(how, kind, a, b)
    found = _by_size(how.measure(*sides), method, limit)
    if threshold is not None or not found.drifted:
        return found
    rare = 0.01 / max(1, comparisons)
    if S.least_p(len(a), len(b)) >= rare:
        raise Unavailable("too few rows to tell")
    if how.counts and kind == NUM:
        sure = _times(found.score, S.largest_by_chance(how.measure, *sides, rare))
    else:
        test = METHODS["ks" if kind == NUM else "chi2"]
        p = test.measure(*_as_wanted(test, kind, a, b), comparisons)[1]
        sure = math.log(max(p, 1e-300)) / math.log(rare)
    strength = min(found.strength, sure)
    return replace(found, strength=strength, drifted=strength >= 1)


def _by_size_and_evidence(ref, cur, kind, threshold, comparisons) -> Drift:
    distance, test = {NUM: ("wasserstein", "ks"), CAT: ("js", "chi2")}[kind]
    limit = METHODS[distance].threshold if threshold is None else threshold
    size = measure_drift(ref, cur, kind, distance, limit)
    sure = measure_drift(ref, cur, kind, test, 0.01, comparisons)
    strength = min(size.strength, sure.strength)
    return Drift(size.score, strength >= 1, size.method, size.threshold, sure.p_value, strength)


def _by_function(fn: Callable, a, b, threshold) -> Drift:
    if threshold is None:
        raise ValueError("A custom drift function needs a threshold")
    limit, name = _checked_distance(threshold), getattr(fn, "__name__", "custom")
    score = number_or_none(fn(a, b), f"The drift function {name!r}")
    if score is None or math.isnan(score):
        raise Unavailable(f"{name} gave no number")
    if not math.isfinite(score) or score < 0:
        raise ValueError(f"{name} must return a finite nonnegative distance, got {score}")
    return _by_size(score, name, limit)


class ClassChange(NamedTuple):
    """How much more or less common one class became."""

    name: str
    before: float  # share of the rows
    now: float
    factor: float  # 2 is twice as common, or half as common


def class_change(ref: pd.Series, cur: pd.Series) -> Optional[ClassChange]:
    """The class whose share changed by the largest factor, beyond what chance explains.

    A distance between two distributions hardly moves when a rare class triples. Classes that the
    reference never had are left out, because no factor describes them.
    """
    old, new = categories(ref).value_counts(), categories(cur).value_counts()
    n, m = int(old.sum()), int(new.sum())
    best = None
    for name, a in old.items():
        b = int(new.get(name, 0))
        ratio = (max(b, 0.5) / m) / (a / n)  # half a row, so that a class can disappear
        factor = float(max(ratio, 1 / ratio))
        if best is not None and factor <= best.factor:
            continue
        if sps.fisher_exact([[a, n - a], [b, m - b]])[1] < 0.01 / len(old):
            best = ClassChange(name, a / n, b / m, factor)
    return best and best._replace(name=shown([best.name], {*old.index, *new.index})[0])
