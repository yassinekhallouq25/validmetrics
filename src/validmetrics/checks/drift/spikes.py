"""Drift of single values: one that suddenly many rows have."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import stats as sps

from ...calc.kinds import NUM
from ...calc.values import numbers
from ...core import WARN, Condition, Coverage, Measured, Shown, eq
from ...display import blocks as B
from ...display.examples import Rows
from ...errors import Unavailable
from ...wording import fmt_own, fmt_value, plural
from .base import SIDES, DriftCheck


class _Spike(NamedTuple):
    column: str
    value: float
    before: float  # share of the rows
    now: float
    rows: int


class ValueSpikes(DriftCheck):
    """In columns of numbers with many different values. In others, ``FeatureDrift`` sees it."""

    name = "Suddenly common values"
    aka = "stuck sensor, default value, imputed values, clipped values"
    question = "Does one number come up far more often than before?"
    advice = (
        "Find out where this value comes from. It is often a default for unknown values, a sensor "
        "that got stuck, or a new limit that cuts off larger values."
    )
    requires = ("reference",)
    finds_rows = True
    labels = {
        "spiked_columns": ("Columns with a suddenly common value", "int"),
        "largest_rise": ("Largest rise in the share of one value", "pct"),
    }
    RISE = 0.02  # of the rows
    TIMES = 3  # as common as before, and as much of a rise as all but a few other values
    MUCH = 0.2  # of the rows are a problem, also when the value was common before
    FEW = 3  # values that can become common together, such as two defaults

    def default_conditions(self, found):
        return [Condition("spiked_columns", eq(0), WARN)]

    def measure(self, ctx):
        names, left_out = ctx.features_of(NUM), {}
        if not names:
            raise Unavailable("Needs a feature with numbers")
        found, cells, rise = [], {}, 0.0
        for c in names:
            both = [numbers(ctx.side(which).df[c]) for which in SIDES]
            old, now = (v[np.isfinite(v)] for v in both)
            if min(len(old), len(now)) < 50:
                left_out[str(c)] = "fewer than 50 values"
                continue
            if len(np.unique(old)) <= 50:
                left_out[str(c)] = "few different values"
                continue
            spikes, most = self._spikes(str(c), old, now, 0.001 / len(names))
            rise = max(rise, most)
            if spikes:
                found += spikes
                cells[c] = np.isin(both[1], [s.value for s in spikes])
        if len(left_out) == len(names):
            raise Unavailable("Needs a column with many different numbers on both sides")
        found.sort(key=lambda s: s.before - s.now)
        return Measured(
            {"spiked_columns": len(cells), "largest_rise": rise},
            Rows.with_cells(len(ctx.current), cells) if found else None,
            Coverage("feature with numbers", len(names) - len(left_out), left_out),
            spikes=found,
        )

    def _spikes(self, column: str, old: np.ndarray, now: np.ndarray, luck: float) -> tuple:
        """(the values that became common, the largest rise of any value)"""
        known, rows = np.unique(now, return_counts=True)
        was = np.searchsorted(np.sort(old), [known, np.nextafter(known, np.inf)])
        was = was[1] - was[0]
        gain, found = rows / len(now) - was / len(old), []
        # When many rows share a measurement, such as the weather of an hour, many values of a batch
        # are more common. A few that stand out from the others are not like that.
        others = np.sort(gain)[: -self.FEW]
        least = max(self.RISE, self.TIMES * others[-1] if len(others) else 0)
        for i in np.argsort(-gain, kind="stable")[: self.FEW]:
            n, m, before, share = rows[i], was[i], was[i] / len(old), rows[i] / len(now)
            if gain[i] < least or share < self.TIMES * before and gain[i] < self.MUCH:
                continue
            table = [[n, len(now) - n], [m, len(old) - m]]
            if sps.fisher_exact(table, "greater")[1] < luck:
                spike = _Spike(column, float(known[i]), float(before), float(share), int(n))
                found.append(spike)
        return found, float(gain.max())

    def show(self, found):
        if not found.spikes:
            return Shown("No value became much more common.")

        def went(s):
            return f"from {fmt_value(s.before, 'pct')} to {fmt_value(s.now, 'pct')} of the rows"

        top = found.spikes[0]
        summary = f"{fmt_own(top.value)} in {top.column} went {went(top)}."
        here = [s for s in found.spikes[1:] if s.column == top.column]
        for s in here:
            summary += f" {fmt_own(s.value)} went {went(s)}."
        more = len({s.column for s in found.spikes}) - 1
        if more:
            summary += f" So did a value in {plural(more, 'other column')}."
        head = [("Column", "feature"), ("Value", "str"), ("Before", "pct"), ("Now", "pct")]
        rows = [[s.column, fmt_own(s.value), s.before, s.now] for s in found.spikes]
        notes: dict = {}
        for s in found.spikes:
            notes.setdefault(s.column, []).append((f"{fmt_own(s.value)} went {went(s)}", True))
        table = B.table("Values that became common", head, rows)
        items = [
            B.item(f"{fmt_own(s.value)} in {s.column}", s.now, ref=s.before) for s in found.spikes
        ]
        chart = B.bars("Share of rows with the value", items[:15], "pct", legend=True)
        return Shown(summary, [chart, table], notes, rows="Rows with such a value")
