"""One value per row, to average over groups of rows: right or wrong, an error, or your own cost."""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd

from ...calc.counts import name_of_rest
from ...calc.kinds import NUM
from ...calc.values import GAP, as_str, categories, shown
from ...wording import fmt_ends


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
    true, said = (_as_labelled(ctx, v) if classify else v for v in (s.y, s.pred))
    each = np.asarray(cost(true, said, table), dtype=float)
    wanted = "cost must return one number for each row"
    if each.shape != true.shape:
        raise ValueError(f"{wanted}. There are {len(true):,}")
    odd = each[~(np.isfinite(each) & (each >= 0))]
    if len(odd):  # one infinite cost makes the average infinite, and no gap can be told
        found = f"It returned {odd[0]} for {len(odd):,} of {len(each):,}"
        raise ValueError(f"{wanted}, finite and not below 0. {found}")
    return each


def _as_labelled(ctx, values: np.ndarray) -> np.ndarray:
    """Classes as your label column holds them, so that a cost can compare with 1, not '1'."""
    names = dict(zip(ctx.classes, ctx.classes))
    for ds in (ctx.reference, ctx.current):
        if ds is not None and ds.label is not None:
            known = ds.df[ds.label].dropna().unique()
            names.update(zip(as_str(known), known))
    return np.array([names.get(v, v) for v in values], dtype=object)


def levels(s: pd.Series, kind: str, limit: int, cuts=()) -> pd.Series:
    """Readable groups, each with a name that no other has: categories as they are, and numbers in
    equal-size bins.

    ``cuts`` are values where a bin has to end.
    """
    if kind == NUM and s.nunique() > limit:
        v = pd.to_numeric(s, errors="coerce")
        edges = np.unique(np.nanquantile(v, np.linspace(0, 1, limit + 1)))
        if len(cuts):  # instead of the ends that are close to them
            here = np.sort(v.dropna().to_numpy())
            places = [np.searchsorted(here, x) / len(here) for x in (edges, np.sort(cuts))]
            near = np.abs(np.subtract.outer(*places)).min(axis=1) < 0.5 / limit
            near[[0, -1]] = False
            edges = np.unique(np.append(edges[~near], cuts))
        ends = fmt_ends([float(e) for e in edges])
        names = [f"{a} to {b}" for a, b in zip(ends[:-1], ends[1:])]
        code = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(names) - 1)
        t = pd.Series([names[i] for i in code], index=s.index, dtype=object)
        t[v.isna()] = "(missing)"
        return pd.Series(pd.Categorical(t, [*names, "(missing)"], ordered=True), index=s.index)
    t = categories(s)
    every = t.value_counts().index
    top = list(every[:limit])
    if kind == NUM:
        top.sort(key=lambda name: (name == GAP, name if name == GAP else float(name)))
    names = shown(top, every)
    rest = name_of_rest(names)
    t = t.map(dict(zip(top, names))).fillna(rest)
    return pd.Series(pd.Categorical(t, [*names, rest]), index=s.index)
