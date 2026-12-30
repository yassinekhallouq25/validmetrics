"""Columns as counts: rows per category or per bin, for a comparison or for a drawing."""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

from .kinds import CAT, NUM
from .values import EXACT, GAP, categories, finite, name_of_gap

OTHER = "(other)"
BINS = 24  # bars at most
MOST = 12  # categories in a chart, before the rest of them


def gaps_in(df: pd.DataFrame) -> pd.DataFrame:
    """Where values are missing. Without sparse columns, because pandas 2 adds those up wrongly."""
    gaps = df.isna()
    if not any(isinstance(kind, pd.SparseDtype) for kind in gaps.dtypes):
        return gaps
    return pd.DataFrame({c: np.asarray(gaps[c], dtype=bool) for c in df}, index=df.index)


def name_of_rest(names: Sequence[str]) -> str:
    """What to call all others together: "(other)", unless one of the names is that already."""
    rest = OTHER
    while rest in names:
        rest = rest[:-1] + "s)"
    return rest


class Counts(NamedTuple):
    """The categories of a column in two datasets, those first that are common on either side."""

    names: list  # as in ``categories``
    gap: str  # what a reader sees in place of ``GAP``
    before: np.ndarray  # rows of each of them, and of all others when there are more
    now: np.ndarray

    def label(self, name: str) -> str:
        return self.gap if name == GAP else name

    @property
    def labels(self) -> list:
        """What a reader sees, for each number of rows."""
        labels = [*map(self.label, self.names)]
        return labels if len(self.now) == len(labels) else [*labels, name_of_rest(labels)]

    def shares(self, alone: bool) -> dict:
        """Ready for the ``dist`` block. ``alone``: both datasets are the same one."""
        before, now = (rows / rows.sum() for rows in (self.before, self.now))
        both = {"current": now, "reference": None if alone else before}
        return {"kind": CAT, "labels": self.labels, **both}


def counts_of(ref: pd.Series, cur: pd.Series, most: Optional[int] = None) -> Counts:
    """``most``: name only so many categories, and count all others as one."""
    a, b = categories(ref).value_counts(), categories(cur).value_counts()
    share = (a / a.sum()).add(b / b.sum(), fill_value=0)
    # Equal ones in the order of their names, which has nothing to do with the rows.
    names = list(share.sort_index().sort_values(ascending=False, kind="stable").index[:most])
    rows = [side.reindex(names, fill_value=0).to_numpy(dtype=float) for side in (a, b)]
    if len(share) > len(names):
        rows = [np.append(k, side.sum() - k.sum()) for k, side in zip(rows, (a, b))]
    return Counts(names, name_of_gap(share.index), *rows)


def rare_share(classes: int) -> float:
    """A class with a smaller share of the rows is a rare one. Of 40 classes, none can have 5%.
    Then that is half of an equal share."""
    return min(0.05, 0.5 / classes)


def binned(ref: np.ndarray, cur: np.ndarray, bins: int = 10):
    """Counts per bin on both sides. Each bin holds about the same number of reference rows."""
    ends = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges = np.unique(ends)
    if len(edges) >= 3 and ends[-2] == ends[-1]:
        edges = np.append(edges, np.inf)  # a common largest value has a bin of its own
    if len(edges) < 3:
        edges = np.linspace(min(ref.min(), cur.min()), max(ref.max(), cur.max()) + 1e-9, bins + 1)
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    return np.histogram(ref, edges)[0].astype(float), np.histogram(cur, edges)[0].astype(float)


def histogram(cur: pd.Series, ref: Optional[pd.Series], kind: str) -> Optional[dict]:
    """Shares per bin or category, ready for the ``dist`` block."""
    if kind != NUM:
        return counts_of(cur if ref is None else ref, cur, MOST).shares(ref is None)
    now, old = finite(cur), None if ref is None else finite(ref)
    both = now if old is None else np.concatenate([now, old])
    if len(both) == 0:
        return None
    edges = _edges(both)

    def share(v):
        return np.histogram(np.clip(v, edges[0], edges[-1]), edges)[0] / max(1, len(v))

    before = None if old is None else share(old)
    return {"kind": NUM, "edges": edges, "current": share(now), "reference": before}


def _edges(v: np.ndarray) -> np.ndarray:
    """Limits of the bars: one bar per value for a few whole numbers, otherwise equal widths."""
    if np.abs(v).max() < EXACT and v.max() - v.min() < BINS and np.all(v == np.round(v)):
        return np.arange(v.min() - 0.5, v.max() + 1)
    # A quarter of each, because two numbers can be further apart than the largest one there is.
    v, end = v / 4, np.finfo(float).max / 4
    lo, hi = np.quantile(v, [0.005, 0.995])
    if lo == hi:
        lo, hi = v.min(), v.max()
    edges = np.linspace(lo, hi, BINS + 1)
    if not (np.diff(edges) > 0).all():  # all the same, or too close together to tell apart
        room = max(0.125, abs(lo) * 1e-6)
        edges = np.linspace(max(-end, lo - room), min(end, hi + room), BINS + 1)
    return 4 * edges
