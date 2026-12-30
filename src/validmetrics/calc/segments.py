"""Search for groups of rows where something is unusually high, such as errors or missing labels."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.tree import DecisionTreeRegressor

from ..wording import fmt_ends
from .encode import Unit, for_trees
from .kinds import NUM
from .values import EXACT, categories, finite, near_one, shown

FEW = 10  # categories at most that have enough rows each to go by their averages


@dataclass
class Segment:
    value: float  # average in the segment, on rows that played no part in finding it
    error: float  # standard error of that average
    rule: str
    columns: list
    rows: int
    share: float
    sure: bool  # the difference from all other rows is larger than chance explains
    inside: np.ndarray  # mask over all rows, also those it was found on
    measured: np.ndarray  # the same, but only the rows that the average rests on
    cuts: dict  # {number column: where the segment starts and ends in it}


@dataclass
class _Candidate:
    value: float  # average and standard error, on the rows it was found on
    error: float
    rule: str
    columns: list
    inside: np.ndarray  # mask over all rows
    cuts: dict


def find_segments(
    frame: pd.DataFrame,
    kinds: dict,
    value: np.ndarray,
    seed: int,
    min_share: float = 0.05,
    max_features: int = 6,
    keep: int = 5,
):
    """Segments with a high average ``value``, confirmed ones first, and the overall average.

    Segments are found and chosen on one half of the rows, then measured on the other half.
    Measuring on the same rows, or picking the worst of many on the second half, makes random slices
    look bad. Then the halves change places. With a single search, it would depend on how the rows
    were dealt out whether a problem is found.
    """
    rows, half = np.arange(len(value)), len(value) // 2
    found = []
    for order in (rows, np.roll(rows, -half)):
        ways = _one_way(frame.iloc[order], kinds, value[order], seed, min_share, max_features, keep)
        for q in ways:
            back = np.empty_like(rows)
            back[order] = rows
            found.append(replace(q, inside=q.inside[back], measured=q.measured[back]))
    sure, others = ([q for q in found if q.sure is it] for it in (True, False))
    found = [*_without_lucky_parts(sure, 1), *others]
    found.sort(key=lambda q: (not q.sure, -q.value))
    return _without_repeats(found, keep), float(value.mean())


def _without_lucky_parts(found: list, errors: float) -> list:
    """Without the segments that lie inside a wider one and are hardly worse than it, which is by
    fewer standard errors. Then what their rule adds is only chance, and the wider one says more."""
    kept: list = []
    for q in sorted(found, key=lambda q: -q.inside.sum()):
        around = (p for p in kept if (p.inside & q.inside).sum() >= 0.9 * q.inside.sum())
        if all(q.value - p.value > errors * q.error for p in around):
            kept.append(q)
    return kept


def _one_way(frame, kinds, value, seed, min_share, max_features, keep) -> list:
    """The segments that the first half of the rows shows, measured on the second half."""
    half = len(value) // 2
    aim = Unit.of(value).put(value)[:half]
    table = _Table(frame.reset_index(drop=True), kinds, aim)
    leaf = max(20, int(min_share * half))
    ranker = DecisionTreeRegressor(max_depth=5, min_samples_leaf=leaf, random_state=seed)
    weights = ranker.fit(table.to_rank(aim), aim).feature_importances_
    top = [int(i) for i in np.argsort(-weights, kind="stable")[:max_features]]
    found = []
    for group in [(i,) for i in top] + list(combinations(top, 2)):
        tree = DecisionTreeRegressor(
            max_depth=len(group) + 1, min_samples_leaf=leaf, random_state=seed
        )
        tree.fit(table.coded[:half][:, group], aim)
        found += _worst_part(tree, table, group, aim)
    found = _without_lucky_parts(found, 2.5)  # each is the best of many limits
    found.sort(key=lambda c: 3 * c.error - c.value)
    chosen = _without_repeats(found, keep)
    return _measure(chosen, value[half:], half)


class _Table:
    """The columns as numbers a tree can split, and what is needed to read its limits back."""

    def __init__(self, frame: pd.DataFrame, kinds: dict, value: np.ndarray):
        self.names = list(frame.columns)
        self.levels: dict = {}  # category column: its categories, in the order of their codes
        self.gaps: dict = {}  # number column with missing values: the limit that separates them
        self.instead: dict = {}  # the same column: what those rows have instead of a number
        self.spread: dict = {}  # number column: how far apart its values are
        self.unit: dict = {}  # number column: how a tree gets its values
        self.whole: set = set()  # number columns without decimals, such as years
        columns = [
            self._number(c, frame[c]) if kinds[c] == NUM else self._category(c, frame[c], value)
            for c in frame.columns
        ]
        self.coded = np.column_stack(columns)

    def to_rank(self, value: np.ndarray) -> np.ndarray:
        """The first rows, to tell which columns matter most.

        In the order of its averages, a column of names or postal codes seems to explain
        everything, because each average is that of a few rows. So there, a row gets the average of
        the other rows with its category, from the half that it is not in.
        """
        out, half = self.coded[: len(value)].copy(), np.arange(len(value)) % 2 == 0
        for i, c in enumerate(self.names):
            if len(self.levels.get(c, ())) <= FEW:
                continue
            code, honest = out[:, i], np.empty(len(value))
            for here, other in ((half, ~half), (~half, half)):
                groups = pd.Series(value[other]).groupby(code[other])
                mean = (groups.sum() + 10 * value[other].mean()) / (groups.size() + 10)
                honest[here] = pd.Series(code[here]).map(mean).fillna(value[other].mean())
            out[:, i] = honest
        return out

    def _number(self, c, s: pd.Series) -> np.ndarray:
        """Missing values get a place below all others, so 'is missing' can be a segment too."""
        v, self.unit[c] = for_trees(s)
        known = v[np.isfinite(v)]
        if not len(known):
            return np.zeros(len(v))
        real = finite(s)
        if (real % 1 == 0).all() and np.abs(real).max() < EXACT:
            self.whole.add(c)
        apart = np.subtract(*np.quantile(known, [0.75, 0.25])) or np.ptp(known)
        self.spread[c] = np.ldexp(apart, -self.unit[c].power)
        floor = known.min() - (np.ptp(known) or 1.0)
        if len(known) < len(v):
            self.gaps[c] = (floor + known.min()) / 2
            odd = "no finite number" if s.notna().to_numpy()[np.isnan(v)].any() else ""
            self.instead[c] = " or ".join(filter(None, ["missing" if s.isna().any() else "", odd]))
        return np.where(np.isnan(v), floor, v)

    def cuts(self, column: int, a: float, b: float) -> list:
        """The limits that are numbers of the column itself, and not the place of its gaps."""
        c = self.names[column]
        if c in self.levels:
            return []
        gaps, back = self.gaps.get(c), self.unit[c].back
        return [back(x) for x in (a, b) if np.isfinite(x) and (gaps is None or x > gaps + 1e-9)]

    def _category(self, c, s: pd.Series, value: np.ndarray) -> np.ndarray:
        """Order categories by their average, pulled towards the overall one when they are rare."""
        t = categories(s)
        groups = pd.Series(value).groupby(t.iloc[: len(value)].to_numpy())
        means = ((groups.sum() + 10 * value.mean()) / (groups.size() + 10)).sort_values()
        code = {name: i for i, name in enumerate(means.index)}
        self.levels[c] = shown(list(means.index), t.unique())
        return t.map(code).fillna(-1).to_numpy(dtype=float)


def _worst_part(tree, table: _Table, group: tuple, value: np.ndarray) -> list:
    """The part of the tree with the clearest problem, or nothing when it is no worse than average.

    A part that the tree has split again counts too. When both halves of it are as bad, the wider
    one has the shorter rule and more rows."""
    parts = tree.decision_path(table.coded[:, group].astype(np.float32)).toarray().astype(bool)
    seen = parts[: len(value)]

    there = [value[rows] for rows in seen.T[1:]]  # the first part is all rows
    each = [(v.mean(), v.std(ddof=1) / np.sqrt(len(v))) for v in there]
    # Prefer a clear problem in many rows over an extreme one in few: small groups rarely hold up
    # on new rows.
    worst = 1 + max(range(len(each)), key=lambda k: each[k][0] - 3 * each[k][1], default=-1)
    if not worst or not each[worst - 1][0] > value.mean():
        return []
    limits = _limits(tree.tree_, worst)
    columns = [table.names[group[i]] for i in limits]
    rule = " and ".join(
        _in_words(table.names[group[i]], a, b, table) for i, (a, b) in limits.items()
    )
    cuts = {table.names[group[i]]: table.cuts(group[i], *ends) for i, ends in limits.items()}
    return [_Candidate(*each[worst - 1], rule, columns, parts[:, worst], cuts)]


def _limits(tree, part: int) -> dict:
    """The path to a part as {feature number: (above, up to)}, in the order of the features."""
    parent = {}
    for n in range(tree.node_count):
        if tree.children_left[n] != -1:
            parent[tree.children_left[n]] = n, "left"
            parent[tree.children_right[n]] = n, "right"
    out: dict = {}
    while part in parent:
        part, side = parent[part]
        feature, cut = int(tree.feature[part]), float(tree.threshold[part])
        a, b = out.get(feature, (-np.inf, np.inf))
        out[feature] = (a, min(b, cut)) if side == "left" else (max(a, cut), b)
    return dict(sorted(out.items()))


def _in_words(c, a: float, b: float, table: _Table) -> str:
    """One limit as text, such as 'age is from 20 to 30' or 'income is missing'."""
    if c in table.levels:
        inside = [v for i, v in enumerate(table.levels[c]) if a < i <= b]
        more = f" or {len(inside) - 3} others" if len(inside) > 3 else ""
        return f"{c} is {', '.join(inside[:3])}{more}"
    gap, end = table.gaps.get(c), ""
    if gap is not None:
        instead = table.instead[c]
        if b <= gap + abs(gap) * 1e-9:
            return f"{c} is {instead}"
        if np.isinf(b) and a <= gap:
            return f"{c} is present" if instead == "missing" else f"{c} is a finite number"
        if np.isinf(a):
            end = f" or {instead}"
        elif a <= gap:
            a = -np.inf
    low, high = np.isfinite((a, b))
    ends = [float(table.unit[c].back(v)) for v in (a, b) if np.isfinite(v)]
    if c in table.whole:  # at most 1977, and not 1977.5
        ends = [float(np.floor(v)) for v in ends]
        ends[0] += low and high  # a range has both of its ends
    ends = fmt_ends(ends, 50.0 if c in table.whole else table.spread[c])
    if low and high and ends[0] == ends[1]:
        return f"{c} is {ends[0]}{end}"
    if low and high:
        return f"{c} is from {ends[0]} to {ends[1]}{end}"
    return f"{c} is {'above' if low else 'at most'} {ends[0]}{end}"


def _without_repeats(found: list, keep: int) -> list:
    """The first ``keep`` candidates that do not cover much the same rows as an earlier one."""
    chosen: list = []
    for c in found:
        overlap = [(c.inside & o.inside).sum() / (c.inside | o.inside).sum() for o in chosen]
        if not any(share > 0.4 for share in overlap):
            chosen.append(c)
        if len(chosen) == keep:
            break
    return chosen


def _measure(chosen: list, value: np.ndarray, half: int) -> list:
    """Average of each candidate on the rows that played no part in finding it."""
    out = []
    # One-sided test for each segment, with the threshold split between them and both halves.
    need = float(sps.norm.isf(0.05 / max(1, 2 * len(chosen))))
    for c in chosen:
        mask = c.inside[half:]
        inside, outside = value[mask], value[~mask]
        if len(inside) < 15 or len(outside) < 15:
            continue
        average = float(inside.mean())
        (near, others), power = near_one(inside, outside)
        gap, error = near.mean() - others.mean(), near.std(ddof=1) / np.sqrt(len(near))
        noise = np.sqrt(error**2 + others.var(ddof=1) / len(others))
        sure = bool(gap > need * noise and gap > 0)
        error, share = float(np.ldexp(error, power)), len(inside) / len(value)
        rows = np.concatenate([np.zeros(half, dtype=bool), mask])
        where = (c.inside, rows, c.cuts)
        out.append(Segment(average, error, c.rule, c.columns, len(inside), share, sure, *where))
    return out
