"""One value per row, to average over groups of rows: right or wrong, an error, or your own cost."""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd
from scipy import stats as sps

from ...calc.counts import name_of_rest
from ...calc.kinds import NUM
from ...calc.values import GAP, as_str, categories, distinct, shown
from ...errors import Unavailable, lacking
from ...wording import fmt_ends

# What stands in a column of numbers instead of a finite one.
ODD = ("-infinity", "infinity", "(no number)", "(missing)")


class Yardstick(NamedTuple):
    """What is averaged: right answers, errors, or your own cost."""

    name: str
    fmt: str
    is_share: bool  # of right answers, so that higher is better. The others are errors


def yardstick(ctx, cost: Optional[Callable]) -> Yardstick:
    if cost is not None:
        return Yardstick("Average cost", "num", False)
    if ctx.task == "classification":
        return Yardstick("Accuracy", "pct", True)
    return Yardstick("Mean absolute error", "num", False)


def each_row(ctx, cost: Optional[Callable], which: str = "current") -> np.ndarray:
    """The value of each row with a label and a prediction.

    A cost is a function of (true, predicted, rows) that returns one number per row: 0 for no harm,
    and more for worse. ``rows`` is your table with all columns, such as the amount at stake.
    """
    s, classify = ctx.predictions.scored(which), ctx.task == "classification"
    if cost is None:
        return (s.y == s.pred).astype(float) if classify else np.abs(s.pred - s.y)
    table = ctx.side(which).given[ctx.predictions.kept(which)]
    true, said = (_as_labelled(ctx, v) if classify else v for v in s.as_given())
    each = np.asarray(cost(true, said, table), dtype=float)
    wanted = "cost must return one number for each row"
    if each.shape != true.shape:
        raise ValueError(f"{wanted}. There are {len(true):,}")
    odd = each[~(np.isfinite(each) & (each >= 0))]
    if len(odd):  # one infinite cost makes the average infinite, and no gap can be told
        found = f"It returned {odd[0]} for {len(odd):,} of {len(each):,}"
        raise ValueError(f"{wanted}, finite and not below 0. {found}")
    return each


def usual_error(ctx, cost: Optional[Callable], errors: np.ndarray) -> np.ndarray:
    """How large the error of each row would be if the model was equally good everywhere, where 1 is
    the average. Large amounts have larger errors than small ones, and that is no weak spot.

    Errors that grow faster than the amounts are one, so they count as usual only up to that.
    """
    same = np.ones(len(errors))
    if ctx.task == "classification" or cost is not None:
        return same
    said = ctx.predictions.scored().as_given()
    true, said = (np.asarray(v, dtype=float) for v in said)
    if len(errors) >= 200 and true.max() <= 0:  # such as costs, written as -120
        true, said = -true, -said
    if len(errors) < 200 or true.min() < 0 or not errors.any():
        return same  # on both sides of zero, nothing tells what a large amount is
    size = np.maximum(np.nan_to_num(said), 0)
    groups = [g for g in np.array_split(np.argsort(size, kind="stable"), 10) if errors[g].any()]
    a, b = (np.array([v[g].mean() for g in groups]) for v in (size, errors))
    if len(groups) < 5 or a[0] <= 0 or a[-1] < 1.5 * a[0]:
        return same
    power = float(np.clip(sps.theilslopes(np.log(b), np.log(a))[0], 0, 1))
    usual = np.maximum(size, a[0]) ** power
    return usual / usual.mean()


def _as_labelled(ctx, values: np.ndarray) -> np.ndarray:
    """Classes as your label column holds them, so that a cost can compare with 1, not '1'."""
    names = dict(zip(ctx.classes, ctx.classes))
    for ds in (ctx.reference, ctx.current):
        if ds is not None and ds.label is not None:
            known = ds.df[ds.label].dropna().unique()
            names.update(zip(as_str(known), known))
    return np.array([names.get(v, v) for v in values], dtype=object)


def named_column(ctx, column) -> tuple:
    """(the values of a column for every row by position, its kind). It need not be a feature."""
    ds = ctx.current
    if column not in ds.df.columns:
        raise lacking("column", f"Column not found: {column!r}")
    # By position, so that repeated index values are safe.
    return ds.df[column].reset_index(drop=True), ctx.kinds.get(column) or ds.kind(column)


def why_not_judged(least: int, rows: int, labels: int, scored: int) -> str:
    """What a part of the data has not enough of to be judged, such as a group or a period. Empty
    when it has, and also for a few rows without any label, which nobody would miss."""
    if not labels and rows < least:
        return ""
    for n, what in ((rows, "rows"), (labels, "labels"), (scored, "predictions")):
        if n < least:
            return f"fewer than {least} {what}" if n else f"no {what}"
    return ""


def levels(s: pd.Series, kind: str, limit: int, cuts=(), by=None) -> pd.Series:
    """Readable groups, each with a name that no other has: categories as they are, and numbers in
    equal-size bins.

    cuts: values where a bin has to end
    by:   True for the rows that decide where bins end, and which categories are the largest. The
          others have a group as well, and one of their own where they lie outside of all bins
    """
    by = np.ones(len(s), dtype=bool) if by is None else by
    if kind == NUM and distinct(s[by]) > limit:
        return _in_bins(s, limit, cuts, by)
    t = categories(s)
    every = t[by].value_counts().index
    every = every.append(t[~by].value_counts().index.difference(every, sort=False))
    top = list(every[:limit])
    if kind == NUM:
        top.sort(key=_by_size)
    names = shown(top, every)
    rest = name_of_rest(names)
    t = t.map(dict(zip(top, names))).fillna(rest)
    return pd.Series(pd.Categorical(t, [*names, rest]), index=s.index)


def _by_size(name: str) -> tuple:
    """To sort numbers by their size, with anything else behind them and the gap at the end."""
    try:
        return 0, float(name)
    except ValueError:
        return 1 + (name == GAP), 0.0


def _in_bins(s: pd.Series, limit: int, cuts, by: np.ndarray) -> pd.Series:
    """A row without a finite number is in no bin. It has a group that says what it holds."""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    fine = np.isfinite(v)
    here = np.sort(v[fine & by])
    if not len(here):
        raise Unavailable(f"There is no number in {s.name} to make groups of")
    edges = np.unique(np.quantile(here, np.linspace(0, 1, limit + 1)))
    if len(cuts):  # instead of the ends that are close to them
        places = [np.searchsorted(here, x) / len(here) for x in (edges, np.sort(cuts))]
        near = np.abs(np.subtract.outer(*places)).min(axis=1) < 0.5 / limit
        near[[0, -1]] = False
        edges = np.unique(np.append(edges[~near], cuts))
    ends = fmt_ends([float(e) for e in edges])
    bins = [f"{a} to {b}" for a, b in zip(ends[:-1], ends[1:])] or ends
    code = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(bins) - 1)
    below, above = f"below {ends[0]}", f"above {ends[-1]}"
    outside = fine & (v < edges[0]), fine & (v > edges[-1])
    names = np.select(
        [*outside, fine, v == -np.inf, v == np.inf, s.notna().to_numpy()],
        [below, above, np.array(bins, dtype=object)[code], *ODD[:3]],
        ODD[3],
    )
    every = [below, *bins, above, *ODD]
    return pd.Series(pd.Categorical(names, every, ordered=True), index=s.index)
