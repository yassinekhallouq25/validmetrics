"""What the report's feature pages start from: a distribution, its link with the label, and its path
over time."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from ..calc.counts import MOST, Counts, counts_of, histogram
from ..calc.dates import name_of_period, on_one_clock
from ..calc.kinds import CAT, NUM, TEXT
from ..calc.values import as_str, categories, finite, numbers
from ..data import Context


def feature_profiles(ctx: Context, limit: int = 150) -> dict:
    """One profile per feature, by name."""
    sides = {"current": ctx.current}
    if ctx.reference is not None:
        sides["reference"] = ctx.reference
    targets = {k: _target(ctx, ds) for k, ds in sides.items() if ds.label is not None}
    targets = {k: v for k, v in targets.items() if v is not None}
    dated = {k: ds.df[ds.datetime] for k, ds in sides.items() if ds.datetime is not None}
    clocks = {k: when for k, when in on_one_clock(dated).items() if when.notna().any()}
    out = {}
    for c in ctx.current.features[:limit]:
        columns = {k: ds.df[c] for k, ds in sides.items() if c in ds.features}
        try:
            out[str(c)] = _profile(ctx, columns, ctx.kinds[c], targets, clocks)
        except Exception as e:  # a drawing must not cost the results of all checks
            warnings.warn(f"No chart for {c!r} ({type(e).__name__}: {e})", stacklevel=3)
            out[str(c)] = {"kind": ctx.kinds[c], "data": None, "label": None, "time": None}
    return out


def _target(ctx: Context, ds) -> Optional[np.ndarray]:
    """What the feature pages average: the label itself, or 1 for the positive class."""
    y = ds.df[ds.label]
    if ctx.task == "regression":
        return numbers(y)
    if len(ctx.classes) != 2:
        return None
    hit = (as_str(y) == ctx.classes[1]).astype(float)
    return np.where(y.notna().to_numpy(), hit, np.nan)


def _profile(ctx: Context, columns: dict, kind: str, targets: dict, clocks: dict) -> dict:
    page = {"kind": kind, "data": None, "label": None, "time": None}
    if kind == TEXT:  # shown by length
        kind = NUM
        columns = {
            k: s.astype(object).map(lambda t: len(str(t)), na_action="ignore")
            for k, s in columns.items()
        }
    if kind not in (NUM, CAT):
        return page
    now, before = columns["current"], columns.get("reference")
    common = None if kind == NUM else counts_of(now if before is None else before, now, MOST)
    page["data"] = common.shares(before is None) if common else histogram(now, before, NUM)
    if page["data"] is None:
        return page
    if "current" in targets:
        page["label"] = _label_by_value(columns, targets, common)
    if page["label"]:
        if ctx.task == "regression":
            page["label"].update(fmt="num", title=f"Average {ctx.label} by value")
        else:
            page["label"].update(fmt="pct", title=f"Share of {ctx.classes[1]} by value")
    if clocks:
        page["time"] = _over_time(columns, clocks, common)
    return page


def _label_by_value(columns: dict, targets: dict, common: Optional[Counts]) -> Optional[dict]:
    """Average label within ranges or categories of a feature, for each side that has both.

    common: the most common categories, or None for a number
    """
    columns = {k: s for k, s in columns.items() if k in targets}
    if common:
        out = {k: _mean_by_category(s, targets[k], common.names) for k, s in columns.items()}
        some = any(v is not None for v in out.get("current", []))
        return {"kind": CAT, "labels": [*map(common.label, common.names)], **out} if some else None
    both = np.concatenate([finite(s) for s in columns.values()] or [np.array([])])
    if len(np.unique(both)) < 3:
        return None
    # Equal-size groups, so that every point rests on enough rows.
    edges = np.unique(np.quantile(both, np.linspace(0, 1, 13)))
    if len(edges) < 3:
        return None
    out = {k: _mean_by_range(s, targets[k], edges) for k, s in columns.items()}
    return {"kind": NUM, **out} if len(out.get("current", [])) > 1 else None


def _mean_by_category(s: pd.Series, target: np.ndarray, names: list, min_rows: int = 10) -> list:
    groups = pd.Series(target).groupby(categories(s).to_numpy())
    mean, n = groups.mean(), groups.count()
    return [float(mean[v]) if v in mean.index and n[v] >= min_rows else None for v in names]


def _mean_by_range(s: pd.Series, target: np.ndarray, edges, min_rows: int = 10) -> list:
    """Points of (average value, average label), one per range with enough rows."""
    v = numbers(s)
    ok = np.isfinite(v) & np.isfinite(target)
    size = len(edges) - 1
    code = np.clip(np.searchsorted(edges, v[ok], side="right") - 1, 0, size - 1)
    n = np.bincount(code, minlength=size)
    x, y = (np.bincount(code, w[ok], minlength=size) for w in (v, target))
    return [[float(x[i] / n[i]), float(y[i] / n[i])] for i in range(len(n)) if n[i] >= min_rows]


def _over_time(
    columns: dict,
    clocks: dict,
    common: Optional[Counts],
    periods: int = 16,
    min_rows: int = 10,
) -> Optional[dict]:
    """Average of a number, or share of the most common category, per period across both sides."""
    known = [t.dropna() for k, t in clocks.items() if k in columns]
    if not known or min(map(len, known)) == 0:
        return None
    first, last = min(t.min() for t in known), max(t.max() for t in known)
    if first == last:
        return None
    step = (last - first) / periods
    if common:
        base = columns.get("reference", columns["current"])
        top = categories(base).value_counts().index[0]
    out = {}
    for k, s in columns.items():
        if k not in clocks:
            continue
        v = (categories(s) == top).to_numpy(dtype=float) if common else numbers(s)
        ok = np.isfinite(v) & clocks[k].notna().to_numpy()
        place = ((clocks[k][ok] - first) / step).to_numpy(dtype=float).astype(int)
        code = np.minimum(place, periods - 1)
        n = np.bincount(code, minlength=periods)
        total = np.bincount(code, v[ok], minlength=periods)
        out[k] = [[i, float(total[i] / n[i])] for i in range(periods) if n[i] >= min_rows]
    if sum(map(len, out.values())) < 3:
        return None
    days = name_of_period(first, last, periods)
    return {
        "title": f"Share of {common.label(top)} over time" if common else "Average over time",
        "fmt": "pct" if common else "num",
        "x_labels": [(first + step * i).strftime(days) for i in range(periods)],
        **out,
    }
