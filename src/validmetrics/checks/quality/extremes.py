"""Data quality: numbers and dates far outside the usual range of their column."""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import numpy as np

from ...calc.dates import calendar, in_years, stand_ins, written_date
from ...calc.kinds import DATE, NUM
from ...calc.ranges import plausible_range
from ...calc.values import numbers
from ...core import WARN, Condition, Coverage, Measured, Shown, eq, lt
from ...display.examples import Rows
from ...wording import fmt_ends, plural, says
from ..shared.outside import Outside, far_values, outside_charts
from .base import DataCheck, with_role


class _Extreme(NamedTuple):
    values: Outside
    feature: Any  # what the column belongs to: a text has several, one per property
    aspect: str


class Outliers(DataCheck):
    name = "Extreme values"
    aka = "outliers, anomalies"
    question = "Which numeric columns have values far outside their usual range?"
    advice = (
        "Check units, typing errors and sentinel values such as -999 first. Clip or transform only "
        "what is truly extreme."
    )
    finds_rows = True
    labels = {
        "far_values": ("Values far beyond the rest of their column", "int"),
        "max_outlier_share": ("Highest share of extreme values", "pct"),
        "columns_with_outliers": ("Columns with extreme values", "int"),
    }
    MANY = 0.1  # from this share on, extreme values are a problem even when none is absurd
    YEARS = 20  # so far from all that is plausible has a date to be
    FEW = 20  # values don't tell what is usual

    def __init__(self, whisker: float = 3.0):
        super().__init__()
        self.whisker = whisker

    def default_conditions(self, found):
        return [
            Condition("far_values", eq(0), WARN),
            Condition("max_outlier_share", lt(self.MANY), WARN),
        ]

    def measure(self, ctx):
        columns, extreme, odd = [], {}, {}  # odd: the extreme values that are a problem
        away = np.zeros(len(ctx.current))  # how extreme the most extreme value of each row is
        left_out: dict = {}
        looked_at = [*self._numbers(ctx, left_out), *self._dates(ctx, left_out)]
        coverage = Coverage("column of numbers or dates", len(looked_at), left_out)
        for c, v, far, (lo, hi), written in looked_at:
            hit, base = far | (v < lo) | (v > hi), ctx.frames.base(c)
            if not hit.any():
                continue
            r = Outside.of(c, v, hit, far, lo, hi, written)
            columns.append(_Extreme(r, base, ctx.frames.aspect(c)))
            extreme[base] = hit | extreme.get(base, False)
            many = r.share >= self.MANY
            if r.far or many:
                odd[base] = (hit if many else far) | odd.get(base, False)
            away[hit] = np.fmax(away[hit], np.fmax(lo - v[hit], v[hit] - hi) / ((hi - lo) or 1))
        metrics = {
            "far_values": sum(c.values.far for c in columns),
            "max_outlier_share": max((c.values.share for c in columns), default=0.0),
            "columns_with_outliers": len(columns),
        }
        rows = Rows.with_cells(len(away), odd or extreme, order=np.argsort(-away))
        return Measured(metrics, rows if columns else None, coverage, columns=columns)

    def show(self, found):
        if not found.columns:
            return Shown("No extreme values.")
        notes = {}
        for c in found.columns:
            bad = bool(c.values.far) or c.values.share >= self.MANY
            text = f"{c.aspect}{self._note(c.values)}"
            notes.setdefault(str(c.feature), []).append((text, bad))
        ranges = sorted((c.values for c in found.columns), key=lambda r: -r.share)
        many = says(len(ranges), "column", "have")
        summary = f"{many} extreme values. The most affected is {ranges[0].column}."
        if found.metrics["far_values"]:
            summary = far_values(ranges, "beyond the rest")
        blocks = outside_charts("Share of extreme values", ranges, "Usual", self.MANY)
        return Shown(summary, blocks, notes, rows="Rows with an extreme value")

    def _numbers(self, ctx, left_out: dict):
        """(column, its values, True for the absurd ones, the usual range, None) for each number.
        Columns with too few values go to ``left_out``."""
        frame = ctx.frames.of()
        columns = {c: frame[c] for c in ctx.frames.columns(NUM)}
        if ctx.task == "regression":  # a class can be called 999, and that is no amount
            columns.update({c: ctx.current.df[c] for c in with_role(self, ctx.current, "label")})
        for c, values in columns.items():
            v = numbers(values)
            here = v[np.isfinite(v)]
            if len(here) < self.FEW:
                left_out[ctx.frames.base(c)] = f"fewer than {self.FEW} values"
                continue
            # The numbers behind a text, such as its length, can't be typing errors.
            typed = c == ctx.frames.base(c)
            ends = (-np.inf, np.inf)
            if typed:
                ends = plausible_range(here, len(here), groups=True)
            far = (v < ends[0]) | (v > ends[1])
            if typed:
                far |= _wrong_sign(v)
            yield c, v, far, self._usual_range(v[np.isfinite(v) & ~far]), None

    def _dates(self, ctx, left_out: dict):
        """The same for dates, in years, and how to write one. Only absurd ones count, such as the
        year 2204: the dates of a column often come in waves."""
        ds = ctx.current
        dates = [c for c in ds.features if ctx.kinds[c] == DATE]
        for c in [*dates, *with_role(self, ds, "datetime")]:
            days = calendar(ds.df[c])
            v = np.where(stand_ins(days)[0], np.nan, in_years(*days))
            here = v[np.isfinite(v)]
            if len(here) < self.FEW:
                left_out[c] = f"fewer than {self.FEW} values"
                continue
            ends = plausible_range(here, len(here))
            far = (v < ends[0] - self.YEARS) | (v > ends[1] + self.YEARS)
            rest = v[np.isfinite(v) & ~far]
            yield c, v, far, (rest.min(), rest.max()), partial(written_date, v, days)

    def _usual_range(self, v: np.ndarray) -> tuple:
        """(lowest, highest) usual value. That is every value of a column too flat to tell."""
        every = float(v.min()), float(v.max())
        if len(v) < self.FEW or len(np.unique(v)) < 10:
            return every
        q1, mid, q3 = np.quantile(v, [0.25, 0.5, 0.75])
        if q3 == q1:
            return every
        # Skewed columns get a longer limit on their long side, so ordinary long tails are not
        # called extreme.
        reach, box = 1 + 2 * self.whisker, self.whisker * (q3 - q1)
        lo = min(mid - (mid - q1) * reach, q1 - box)
        hi = max(mid + (q3 - mid) * reach, q3 + box)
        return float(max(lo, 0.0) if v.min() >= 0 else lo), float(hi)

    @staticmethod
    def _note(r: Outside) -> str:
        """What the page of the feature says."""
        if r.far:
            such = ":" if r.far == 1 else ", such as"
            return f"{plural(r.far, 'value')} far beyond the rest{such} {r.furthest}"
        span = " to ".join(fmt_ends([r.low, r.high], r.high - r.low))
        return f"{plural(r.values, 'extreme value')} outside {span}"


def _wrong_sign(v: np.ndarray) -> np.ndarray:
    """True for the few negative numbers in a column where all others are above 0 and none is near
    it, such as an age of -34. Money that comes and goes has amounts close to 0."""
    below, above = v[v < 0], v[v > 0]
    if not 0 < len(below) <= 0.05 * len(v) or len(above) < 100 or len(np.unique(above)) <= 10:
        return np.zeros(len(v), dtype=bool)
    low, mid = np.quantile(above, [0.01, 0.5])
    near = ((v > -low) & (v < low) & (v != 0)).mean()
    odd = low > 0.1 * mid and near <= 0.01 and np.median(below) <= -low
    return (v < 0) & bool(odd)
